import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDRegressor, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, KFold, train_test_split, learning_curve
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

st.set_page_config(page_title="Nonwoven Absorption Predictor", page_icon="🧵", layout="wide")

SEED = 20261110
BUNDLE = "six_models_v2.joblib"
DATA_CSV = "dataset.csv"  # optional: drop your own 11-column CSV here (9 inputs + 2 targets)

# x = columns 1-9, y1 = column 10, y2 = column 11
FEATURES = ['fiber_fineness_dtex', 'fabric_basis_weight_g_m2', 'dry_porosity_under_load_pct',
            'mean_flow_pore_diameter_um', 'through_plane_air_permeability_l_m2_s',
            'apparent_water_contact_angle_deg', 'through_plane_geometric_tortuosity',
            'dry_compressibility_pct', 'fabric_thickness_mm']
TARGETS = ['absorption_capacity_g_g', 'maximum_rate_g_s']
LABELS = {
    'fiber_fineness_dtex': 'Fiber fineness (dtex)',
    'fabric_basis_weight_g_m2': 'Fabric basis weight (g/m²)',
    'dry_porosity_under_load_pct': 'Dry porosity under load (%)',
    'mean_flow_pore_diameter_um': 'Mean flow pore diameter (µm)',
    'through_plane_air_permeability_l_m2_s': 'Air permeability (L/m²/s)',
    'apparent_water_contact_angle_deg': 'Water contact angle (°)',
    'through_plane_geometric_tortuosity': 'Tortuosity',
    'dry_compressibility_pct': 'Dry compressibility (%)',
    'fabric_thickness_mm': 'Fabric thickness (mm)',
    'absorption_capacity_g_g': 'Absorption capacity (g/g)',
    'maximum_rate_g_s': 'Maximum rate (g/s)',
}
# The 3 inputs that change from product to product. The other 6 are fixed per company.
VARIABLE = ['fiber_fineness_dtex', 'fabric_basis_weight_g_m2', 'fabric_thickness_mm']
FIXED = [f for f in FEATURES if f not in VARIABLE]
MODELS = ['Linear (SGD)', 'Polynomial', 'SVR', 'Random Forest', 'XGBoost', 'ANN']


# ---------------------------------------------------------------- data
def clean(df):
    """Accept a CSV with matching column names, or fall back to column position
    (first 9 = inputs, last 2 = targets). Rows with a missing target are dropped."""
    if all(c in df.columns for c in FEATURES + TARGETS):
        df = df[FEATURES + TARGETS].copy()
    else:
        if df.shape[1] < 11:
            raise ValueError(f"Need 11 columns (9 inputs + 2 targets), found {df.shape[1]}.")
        df = df.iloc[:, list(range(9)) + [-2, -1]].copy()
        df.columns = FEATURES + TARGETS
    df = df.apply(pd.to_numeric, errors='coerce')
    return df.dropna(subset=TARGETS).reset_index(drop=True)


def synthetic_dataset():
    rng = np.random.default_rng(SEED)
    n = 150
    f = rng.uniform(1.6, 17, n); gsm = rng.uniform(74, 400, n)
    por = np.clip(96.5 - 0.006 * (gsm - 220) + rng.normal(0, 1, n), 91, 99)
    pore = np.clip(25 + 3 * f + 1.8 * (por - 95) + rng.normal(0, 9, n), 15, 110)
    air = np.clip(160 + 5 * pore + 25 * (por - 95) + rng.normal(0, 40, n), 100, 1100)
    angle = rng.uniform(15, 80, n); tau = rng.uniform(1.2, 3.2, n); comp = rng.uniform(5, 40, n)
    thick = np.clip(gsm / 100 * rng.uniform(0.6, 1.4, n), 0.3, 8)
    X = pd.DataFrame(np.column_stack([f, gsm, por, pore, air, angle, tau, comp, thick]), columns=FEATURES)
    w = np.cos(np.deg2rad(angle)); void = por / (100 - por)
    cap = (0.58 * void * (0.60 + 0.40 * w) * (1 - 0.004 * comp) * (1 + 0.10 * np.sin(pore / 22))
           * (1 + 0.04 * np.log(gsm / 200)) * (1 - 0.04 * (tau - 2)) * (1 + 0.03 * np.log(thick / 2)))
    rate = ((0.15 + 0.85 * w) * np.exp(-((pore - 58) / 45) ** 2) * (air / 500) ** 0.25
            * (2 / tau) ** 0.65 * (1 - 0.004 * comp) * (1 + 0.06 * np.sin(f / 4)) * (gsm / 220) ** 0.12
            * (2 / thick) ** 0.10)
    cap *= np.exp(rng.normal(0, 0.035, n)); rate *= np.exp(rng.normal(0, 0.035, n))
    X[TARGETS[0]] = cap; X[TARGETS[1]] = rate
    return X


def build_dataset(uploaded):
    if uploaded is not None:
        return clean(pd.read_csv(uploaded)), "uploaded file"
    if os.path.exists(DATA_CSV):
        return clean(pd.read_csv(DATA_CSV)), DATA_CSV
    return synthetic_dataset(), "demo data (synthetic)"


# ---------------------------------------------------------------- training
def families():
    return {
        'Linear (SGD)': (SGDRegressor(max_iter=10000, tol=1e-6, random_state=SEED), {'model__alpha': [1e-4, 1e-3, 1e-2, 1e-1]}),
        'Polynomial': (Ridge(), {'model__alpha': [0.01, 0.1, 1, 10]}),
        'SVR': (SVR(kernel='rbf'), {'model__C': [1, 10], 'model__gamma': ['scale', 0.1]}),
        'Random Forest': (RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1),
                          {'model__max_depth': [None, 6], 'model__min_samples_leaf': [1, 3]}),
        'XGBoost': (XGBRegressor(n_estimators=180, objective='reg:squarederror', random_state=SEED, n_jobs=1),
                    {'model__max_depth': [2, 4], 'model__learning_rate': [0.03, 0.1]}),
        'ANN': (MLPRegressor(hidden_layer_sizes=(32,), activation='tanh', solver='lbfgs', max_iter=3000, random_state=SEED),
                {'model__hidden_layer_sizes': [(16,), (32,)], 'model__alpha': [0.01, 0.1]}),
    }


def ann_epoch_curves(best_params, Xtr, ytr, epochs=300):
    """Re-trains the ANN architecture chosen by the grid search epoch by epoch (Adam optimiser)
    so we can record the loss on training rows and on held-out validation rows after every epoch."""
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=SEED)
    pre = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]).fit(Xa)
    ysc = StandardScaler().fit(ya.to_numpy().reshape(-1, 1))
    A, V = pre.transform(Xa), pre.transform(Xv)
    ta = ysc.transform(ya.to_numpy().reshape(-1, 1)).ravel()
    tv = ysc.transform(yv.to_numpy().reshape(-1, 1)).ravel()
    net = MLPRegressor(hidden_layer_sizes=best_params['regressor__model__hidden_layer_sizes'],
                       alpha=best_params['regressor__model__alpha'], activation='tanh', solver='adam',
                       learning_rate_init=0.003, batch_size=16, random_state=SEED)
    tr_loss, va_loss = [], []
    for _ in range(epochs):
        net.partial_fit(A, ta)
        tr_loss.append(mean_squared_error(ta, net.predict(A)))
        va_loss.append(mean_squared_error(tv, net.predict(V)))
    return pd.DataFrame({'Training loss': tr_loss, 'Validation loss': va_loss},
                        index=pd.RangeIndex(1, epochs + 1, name='Epoch'))


def train_all(data, bar, status):
    X, Y = data[FEATURES], data[TARGETS]
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, random_state=SEED)
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    fits, rows, lcurves, ann_curves = {}, [], {}, {}
    total, done = len(TARGETS) * len(MODELS), 0
    for target in TARGETS:                       # first X -> y1, then X -> y2
        for name, (est, grid) in families().items():
            status.write(f"Training {name} for {LABELS[target]} …")
            steps = [('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]
            if name == 'Polynomial':
                steps += [('polynomial', PolynomialFeatures(degree=2, include_bias=False)), ('poly_scale', StandardScaler())]
            pipe = TransformedTargetRegressor(regressor=Pipeline(steps + [('model', est)]), transformer=StandardScaler())
            gs = GridSearchCV(pipe, {'regressor__' + k: v for k, v in grid.items()}, cv=cv,
                              scoring='neg_mean_squared_error', n_jobs=1, refit=True)
            gs.fit(Xtr, Ytr[target])
            pred = gs.predict(Xte)
            rows.append({'Target': LABELS[target], 'Model': name,
                         'Test R²': r2_score(Yte[target], pred),
                         'Test MAE': mean_absolute_error(Yte[target], pred),
                         'Test RMSE': mean_squared_error(Yte[target], pred) ** 0.5,
                         'Train R²': r2_score(Ytr[target], gs.predict(Xtr)),
                         'CV RMSE': (-gs.best_score_) ** 0.5})
            fits[(target, name)] = gs.best_estimator_

            # learning curve: error vs number of training rows (train vs cross-validated)
            sizes, tr_sc, va_sc = learning_curve(
                clone(gs.best_estimator_), Xtr, Ytr[target], cv=cv,
                train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0], scoring='neg_root_mean_squared_error', n_jobs=1)
            lcurves[(target, name)] = pd.DataFrame(
                {'Training error (RMSE)': -tr_sc.mean(axis=1), 'Validation error (RMSE)': -va_sc.mean(axis=1)},
                index=pd.Index(sizes, name='Training rows used'))

            if name == 'ANN':
                ann_curves[target] = ann_epoch_curves(gs.best_params_, Xtr, Ytr[target])
            done += 1
            bar.progress(done / total)
    bundle = {'models': fits, 'metrics': pd.DataFrame(rows), 'n_train': len(Xtr), 'n_test': len(Xte),
              'learning': lcurves, 'ann_curves': ann_curves,
              'sig': int(pd.util.hash_pandas_object(data, index=False).sum())}
    joblib.dump(bundle, BUNDLE)
    return bundle


def get_bundle(data):
    sig = int(pd.util.hash_pandas_object(data, index=False).sum())
    cached = st.session_state.get('bundle')
    if cached is not None and cached.get('sig') == sig:
        return cached
    if os.path.exists(BUNDLE):
        saved = joblib.load(BUNDLE)
        if saved.get('sig') == sig:
            st.session_state.bundle = saved
            return saved
    with st.status("Training 6 models for each output (runs again only when the data changes, about a minute)…",
                   expanded=True) as s:
        bar = st.progress(0.0)
        box = st.empty()
        st.session_state.bundle = train_all(data, bar, box)
        s.update(label="All 12 models trained", state="complete", expanded=False)
    return st.session_state.bundle


# ---------------------------------------------------------------- app
with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Training CSV (9 inputs + 2 targets)", type="csv")
try:
    data, source = build_dataset(up)
except Exception as e:
    st.error(f"Could not read the data: {e}")
    st.stop()

bundle = get_bundle(data)
metrics = bundle['metrics']

st.title("Nonwoven Absorption Predictor")
st.caption("Enter the fabric parameters, run the prediction, and compare what six models estimate for "
           "absorption capacity and maximum absorption rate.")

# Sidebar: company profile (fixed values) + model choice
with st.sidebar:
    st.caption(f"Using {source}: {len(data)} rows.")
    st.divider()
    st.header("Company profile")
    st.caption("These 6 values stay the same for your production line. Set them once.")
    fixed_vals = {}
    for f in FIXED:
        col = data[f]
        fixed_vals[f] = st.number_input(LABELS[f], value=float(round(col.median(), 2)),
                                        min_value=0.0, format="%.2f", key=f"fx_{f}")
    st.divider()
    choice = st.selectbox("Model for the main result", MODELS, index=MODELS.index('ANN'))

tab_pred, tab_cmp, tab_curves, tab_data = st.tabs(["Predict", "Model comparison", "Training curves", "Data"])

with tab_pred:
    st.subheader("Fabric parameters")
    st.caption("These 3 are the ones you change from one product to the next.")
    c1, c2, c3 = st.columns(3)
    var_vals = {
        VARIABLE[0]: c1.slider(LABELS[VARIABLE[0]], 1.0, 20.0, 6.7, 0.1),
        VARIABLE[1]: c2.slider(LABELS[VARIABLE[1]], 50, 450, 150, 1),
        VARIABLE[2]: c3.slider(LABELS[VARIABLE[2]], 0.1, 10.0, 2.0, 0.1),
    }
    run = st.button("Predict absorption", type="primary")

    if run:
        row = pd.DataFrame([{**var_vals, **fixed_vals}])[FEATURES]
        with st.spinner("Running all models…"):
            preds = pd.DataFrame({t: {m: float(bundle['models'][(t, m)].predict(row)[0]) for m in MODELS}
                                  for t in TARGETS})
        st.session_state.last = {'inputs': row, 'preds': preds, 'choice': choice}
        log = st.session_state.setdefault('log', [])
        log.append({**{LABELS[k]: v for k, v in row.iloc[0].items()}, 'Model': choice,
                    LABELS[TARGETS[0]]: preds.loc[choice, TARGETS[0]],
                    LABELS[TARGETS[1]]: preds.loc[choice, TARGETS[1]]})

    last = st.session_state.get('last')
    if last is None:
        st.info("Set the three parameters above and select **Predict absorption**.")
    else:
        preds, used = last['preds'], last['choice']
        st.divider()
        st.subheader(f"Result · {used}")
        m1, m2 = st.columns(2)
        m1.metric(LABELS[TARGETS[0]], f"{preds.loc[used, TARGETS[0]]:.2f}")
        m2.metric(LABELS[TARGETS[1]], f"{preds.loc[used, TARGETS[1]]:.3f}")

        st.subheader("What each model predicts")
        g1, g2 = st.columns(2)
        for col, t in zip((g1, g2), TARGETS):
            col.caption(LABELS[t])
            col.bar_chart(preds[t].rename(LABELS[t]), horizontal=True)
        st.dataframe(preds.rename(columns=LABELS).style.format("{:.3f}"), width="stretch")
        with st.expander("Inputs used for this run"):
            st.dataframe(last['inputs'].rename(columns=LABELS), hide_index=True, width="stretch")

    if st.session_state.get('log'):
        st.subheader("Prediction history")
        hist = pd.DataFrame(st.session_state.log)
        st.dataframe(hist, hide_index=True, width="stretch")
        st.download_button("Download history (CSV)", hist.to_csv(index=False), "predictions.csv", "text/csv")

with tab_cmp:
    st.subheader("How well each model learned the data")
    st.caption(f"Trained on {bundle['n_train']} rows, tested on {bundle['n_test']} unseen rows. "
               "Higher R² and lower error are better.")
    for t in TARGETS:
        view = metrics[metrics.Target == LABELS[t]].set_index('Model').drop(columns='Target').loc[MODELS]
        best = view['Test RMSE'].idxmin()
        st.markdown(f"**{LABELS[t]}** · best model: **{best}**")
        a, b = st.columns([3, 2])
        a.dataframe(view.style.format("{:.4f}").highlight_min(subset=['Test RMSE', 'Test MAE'], color='#d6eddc')
                    .highlight_max(subset=['Test R²'], color='#d6eddc'), width="stretch")
        b.bar_chart(view['Test R²'])

with tab_curves:
    st.subheader("Is the ANN overfitting?")
    st.caption("Overfitting means a model memorises the training rows (very low training error) but does badly on "
               "rows it has never seen (high validation error). The curves below compare the two.")
    with st.expander("What do these terms mean?"):
        st.markdown(
            "- **Loss**: the error the network tries to reduce while learning. Here it is the mean squared error "
            "(average of squared differences between predicted and real values, on standardised values).\n"
            "- **Epoch**: one full pass of the network over all training rows.\n"
            "- **Training loss**: loss on the rows the network learns from.\n"
            "- **Validation loss**: loss on 20% of the training rows that were held back and never used for learning.\n"
            "- **R²**: share of the variation in the real values that the model explains (1.0 is perfect).\n"
            "- **RMSE**: root mean squared error, the typical size of a prediction error in the original units.\n"
            "- **Learning curve**: error as the number of training rows grows; shows whether more data would help.\n"
            "- **Generalisation gap**: Train R² minus Test R². A small gap means the model works on new data too.")

    tgt_label = st.radio("Output", [LABELS[t] for t in TARGETS], horizontal=True)
    tgt = next(t for t in TARGETS if LABELS[t] == tgt_label)

    st.markdown("**1. ANN loss per epoch**")
    ec = bundle['ann_curves'][tgt]
    st.line_chart(ec)
    best_ep = int(ec['Validation loss'].idxmin())
    vmin, vend, tend = ec['Validation loss'].min(), ec['Validation loss'].iloc[-1], ec['Training loss'].iloc[-1]
    k1, k2, k3 = st.columns(3)
    k1.metric("Final training loss", f"{tend:.4f}")
    k2.metric("Final validation loss", f"{vend:.4f}")
    k3.metric("Lowest validation loss at epoch", best_ep)
    if vend <= 1.25 * vmin + 1e-9:
        st.success("Validation loss stays close to its lowest value and does not climb back up while training loss "
                   "keeps falling, so there is no sign of overfitting.")
    else:
        st.warning(f"Validation loss rose from {vmin:.4f} (epoch {best_ep}) to {vend:.4f} while training loss kept "
                   "falling. This is a sign of overfitting; consider a stronger regularisation (alpha) or fewer epochs.")
    st.caption("This curve re-trains the ANN architecture picked by the grid search with the Adam optimiser, so the "
               "loss can be recorded after every epoch. The model used for predictions is trained with the L-BFGS "
               "optimiser, which does not expose per-epoch values.")

    st.markdown("**2. Learning curve (error vs number of training rows)**")
    lm = st.selectbox("Model", MODELS, index=MODELS.index('ANN'), key="lc_model")
    st.line_chart(bundle['learning'][(tgt, lm)])
    st.caption("Validation error is measured with 3-fold cross-validation (the training rows are split into 3 parts; "
               "each part is used once as unseen data). If the two lines come close together, the model is not "
               "overfitting.")

    st.markdown("**3. Train vs test score for all models**")
    gap = metrics[metrics.Target == tgt_label].set_index('Model').loc[MODELS, ['Train R²', 'Test R²']].copy()
    gap['Gap (Train − Test)'] = gap['Train R²'] - gap['Test R²']
    st.dataframe(gap.style.format("{:.4f}"), width="stretch")

with tab_data:
    st.subheader("Training data")
    st.caption("Columns 1–9 are inputs (x). Column 10 is absorption capacity (y1). Column 11 is maximum rate (y2).")
    st.dataframe(data.rename(columns=LABELS), width="stretch", height=380)
    roles = pd.DataFrame({'Parameter': [LABELS[f] for f in FEATURES],
                          'Role': ['Changes per product' if f in VARIABLE else 'Fixed per company' for f in FEATURES]})
    st.dataframe(roles, hide_index=True, width="stretch")
    st.download_button("Download data (CSV)", data.to_csv(index=False), "dataset.csv", "text/csv")
