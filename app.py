import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDRegressor, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

st.set_page_config(page_title="Nonwoven Absorption Predictor", page_icon="🧵", layout="wide")

SEED = 20261110
BUNDLE = "six_models.joblib"
DATA_CSV = "dataset.csv"  # optional: drop your own 10-column CSV here and the app will use it

# x = columns 1-8, y1 = column 9, y2 = column 10
FEATURES = ['fiber_fineness_dtex', 'fabric_basis_weight_g_m2', 'dry_porosity_under_load_pct',
            'mean_flow_pore_diameter_um', 'through_plane_air_permeability_l_m2_s',
            'apparent_water_contact_angle_deg', 'through_plane_geometric_tortuosity',
            'dry_compressibility_pct']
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
    'absorption_capacity_g_g': 'Absorption capacity (g/g)',
    'maximum_rate_g_s': 'Maximum rate (g/s)',
}
# The 3 inputs that change from product to product. The other 5 are fixed per company.
VARIABLE = ['fiber_fineness_dtex', 'fabric_basis_weight_g_m2', 'apparent_water_contact_angle_deg']
FIXED = [f for f in FEATURES if f not in VARIABLE]
MODELS = ['Linear (SGD)', 'Polynomial', 'SVR', 'Random Forest', 'XGBoost', 'ANN']


# ---------------------------------------------------------------- data
def build_dataset():
    if os.path.exists(DATA_CSV):
        return pd.read_csv(DATA_CSV)[FEATURES + TARGETS]
    rng = np.random.default_rng(SEED)
    n = 150
    f = rng.uniform(1.6, 17, n); gsm = rng.uniform(74, 400, n)
    por = np.clip(96.5 - 0.006 * (gsm - 220) + rng.normal(0, 1, n), 91, 99)
    pore = np.clip(25 + 3 * f + 1.8 * (por - 95) + rng.normal(0, 9, n), 15, 110)
    air = np.clip(160 + 5 * pore + 25 * (por - 95) + rng.normal(0, 40, n), 100, 1100)
    angle = rng.uniform(15, 80, n); tau = rng.uniform(1.2, 3.2, n); comp = rng.uniform(5, 40, n)
    X = pd.DataFrame(np.column_stack([f, gsm, por, pore, air, angle, tau, comp]), columns=FEATURES)
    w = np.cos(np.deg2rad(angle)); void = por / (100 - por)
    cap = (0.58 * void * (0.60 + 0.40 * w) * (1 - 0.004 * comp) * (1 + 0.10 * np.sin(pore / 22))
           * (1 + 0.04 * np.log(gsm / 200)) * (1 - 0.04 * (tau - 2)))
    rate = ((0.15 + 0.85 * w) * np.exp(-((pore - 58) / 45) ** 2) * (air / 500) ** 0.25
            * (2 / tau) ** 0.65 * (1 - 0.004 * comp) * (1 + 0.06 * np.sin(f / 4)) * (gsm / 220) ** 0.12)
    cap *= np.exp(rng.normal(0, 0.035, n)); rate *= np.exp(rng.normal(0, 0.035, n))
    X[TARGETS[0]] = cap; X[TARGETS[1]] = rate
    return X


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


def train_all(data, bar, status):
    X, Y = data[FEATURES], data[TARGETS]
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, random_state=SEED)
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    fits, rows, total, done = {}, [], len(TARGETS) * len(MODELS), 0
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
            done += 1
            bar.progress(done / total)
    bundle = {'models': fits, 'metrics': pd.DataFrame(rows), 'n_train': len(Xtr), 'n_test': len(Xte)}
    joblib.dump(bundle, BUNDLE)
    return bundle


def get_bundle(data):
    if 'bundle' in st.session_state:
        return st.session_state.bundle
    if os.path.exists(BUNDLE):
        st.session_state.bundle = joblib.load(BUNDLE)
        return st.session_state.bundle
    with st.status("Training 6 models for each output (first run only, about a minute)…", expanded=True) as s:
        bar = st.progress(0.0)
        box = st.empty()
        st.session_state.bundle = train_all(data, bar, box)
        s.update(label="All 12 models trained", state="complete", expanded=False)
    return st.session_state.bundle


# ---------------------------------------------------------------- app
data = build_dataset()
bundle = get_bundle(data)
metrics = bundle['metrics']

st.title("Nonwoven Absorption Predictor")
st.caption("Enter the fabric parameters, run the prediction, and compare what six models estimate for "
           "absorption capacity and maximum absorption rate.")

# Sidebar: company profile (fixed values) + model choice
with st.sidebar:
    st.header("Company profile")
    st.caption("These 5 values stay the same for your production line. Set them once.")
    fixed_vals = {}
    for f in FIXED:
        col = data[f]
        fixed_vals[f] = st.number_input(LABELS[f], value=float(round(col.median(), 2)),
                                        min_value=0.0, format="%.2f", key=f"fx_{f}")
    st.divider()
    choice = st.selectbox("Model for the main result", MODELS, index=MODELS.index('ANN'))

tab_pred, tab_cmp, tab_data = st.tabs(["Predict", "Model comparison", "Data"])

with tab_pred:
    st.subheader("Fabric parameters")
    st.caption("These 3 are the ones you change from one product to the next.")
    c1, c2, c3 = st.columns(3)
    var_vals = {
        VARIABLE[0]: c1.slider(LABELS[VARIABLE[0]], 1.0, 20.0, 6.7, 0.1),
        VARIABLE[1]: c2.slider(LABELS[VARIABLE[1]], 50, 450, 150, 1),
        VARIABLE[2]: c3.slider(LABELS[VARIABLE[2]], 0, 90, 40, 1),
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

with tab_data:
    st.subheader("Training data")
    st.caption("Columns 1–8 are inputs (x). Column 9 is absorption capacity (y1). Column 10 is maximum rate (y2).")
    st.dataframe(data.rename(columns=LABELS), width="stretch", height=380)
    roles = pd.DataFrame({'Parameter': [LABELS[f] for f in FEATURES],
                          'Role': ['Changes per product' if f in VARIABLE else 'Fixed per company' for f in FEATURES]})
    st.dataframe(roles, hide_index=True, width="stretch")
    st.download_button("Download data (CSV)", data.to_csv(index=False), "dataset.csv", "text/csv")
