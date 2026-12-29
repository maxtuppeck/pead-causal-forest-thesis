"""
Shared sample construction and nuisance models for scripts 35_nested_holdout and 36_orthogonal_windows.

Rebuilds the forest sample of 16_causal_forest exactly: same panel, same control list, same rows
(non-missing outcome, treatment and features), same firm-to-fold mapping, same nuisance
learners (outcome: random forest with 200 trees, max_features "sqrt", min_samples_leaf 5,
random_state 42; treatment: standardized LassoCV). The nuisance models see [V, W] in this
order, as in EconML's CausalForestDML.

Two ways to preprocess:
  - preprocess_full(): as in 16_causal_forest, quantiles and medians from the whole forest sample
    (used by 36_orthogonal_windows, which keeps the main specification);
  - fit_preprocess() / apply_preprocess(): quantiles, medians and the list of non-constant
    columns from a training set only, then applied to training and test rows (used by 35_nested_holdout).

Environment variables:
  MT_TEST=1          small learners for a test run (20 outcome trees)
  MT_ALL_PERMNOS     .npy file with the firms of the full panel that have an outcome; only
                     needed when the panel file is a subsample (test run), so that the
                     firm-to-fold mapping is the one of the full sample
"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lib_inference import PROCESSED, ROOT

PANEL_FILE = "panel_final_v2.parquet"
OUTCOME, TREATMENT = "CAR_2_61", "SUE_BT_decile"
N_FOLDS, RANDOM_STATE = 5, 42
TEST_MODE = os.environ.get("MT_TEST") == "1"
RF_TREES = 20 if TEST_MODE else 200
CONTROLS = ROOT / "scripts" / "kontrollliste_v2.csv"


def control_sets():
    cl = pd.read_csv(CONTROLS, sep=";", encoding="utf-8-sig")
    w_common = cl.loc[(cl.rolle == "Kontrolle") & cl.entscheidung.str.startswith("bleibt"), "variable"].tolist()
    hs_vars = cl.loc[cl.rolle == "H&S-Variable", "variable"].tolist()
    v_feats = cl.loc[cl.rolle == "Merkmal V", "variable"].tolist()
    return w_common, hs_vars, v_feats


def load_sample(extra_cols=()):
    """Forest sample of 16_causal_forest with raw (unprocessed) V and W and the firm folds."""
    w_common, hs_vars, v_feats = control_sets()
    names = pq.read_schema(PROCESSED / PANEL_FILE).names
    cols = ["permno", "rdq", OUTCOME, TREATMENT] + w_common + hs_vars + v_feats + list(extra_cols)
    cols = list(dict.fromkeys(c for c in cols if c in names))
    panel = pd.read_parquet(PROCESSED / PANEL_FILE, columns=cols)
    if os.environ.get("MT_ALL_PERMNOS"):
        all_permnos = np.load(os.environ["MT_ALL_PERMNOS"])
    else:
        all_permnos = panel.loc[panel[OUTCOME].notna(), "permno"].unique()
    panel = panel.dropna(subset=[OUTCOME, TREATMENT] + v_feats).reset_index(drop=True)
    firms = np.sort(np.unique(all_permnos))
    rng = np.random.default_rng(RANDOM_STATE)
    fold_of = dict(zip(firms, rng.permutation(len(firms)) % N_FOLDS))
    fold = np.array([fold_of[p] for p in panel["permno"].to_numpy()])
    w_cols = [c for c in w_common + hs_vars if c in panel.columns]
    return panel, v_feats, w_cols, fold


# preprocessing

def _winsor_bounds(df):
    q = df.quantile([0.01, 0.99])
    return q.loc[0.01], q.loc[0.99]


def fit_preprocess(V_raw, W_raw):
    """Winsorizing bounds for V and W, medians of the winsorized W, non-constant W columns."""
    v_lo, v_hi = _winsor_bounds(V_raw)
    w_lo, w_hi = _winsor_bounds(W_raw)
    Wc = W_raw.clip(w_lo, w_hi, axis=1)
    med = Wc.median()
    Wf = Wc.fillna(med)
    keep = Wf.columns[Wf.std() > 0].tolist()
    return dict(v_lo=v_lo, v_hi=v_hi, w_lo=w_lo, w_hi=w_hi, med=med, keep=keep)


def apply_preprocess(p, V_raw, W_raw):
    V = V_raw.clip(p["v_lo"], p["v_hi"], axis=1)
    W = W_raw.clip(p["w_lo"], p["w_hi"], axis=1).fillna(p["med"])[p["keep"]]
    # a column that is entirely missing in the training rows stays missing: set to 0
    return V.to_numpy(float), np.nan_to_num(W.to_numpy(float), nan=0.0)


def preprocess_full(V_raw, W_raw):
    """16_causal_forest preprocessing on the whole sample (identical to fit + apply on the same rows)."""
    p = fit_preprocess(V_raw, W_raw)
    return apply_preprocess(p, V_raw, W_raw)


def industry_dummies(train_codes, codes):
    """One-hot Fama-French 49 codes; categories from the training rows, missing as own column."""
    cats = np.sort(pd.Series(train_codes).dropna().unique())
    c = pd.Categorical(pd.Series(codes), categories=cats)
    D = pd.get_dummies(c, dummy_na=True).to_numpy(float)
    return D[:, 1:]                       # drop one category


# nuisance learners

def model_y(n_jobs=-1):
    return RandomForestRegressor(n_estimators=RF_TREES, max_features="sqrt", min_samples_leaf=5,
                                 n_jobs=n_jobs, random_state=RANDOM_STATE)


def model_t(groups=None):
    """Standardized LassoCV. With groups, the inner CV of the penalty is grouped by firm."""
    cv = 5 if groups is None else list(GroupKFold(n_splits=5).split(np.zeros(len(groups)), groups=groups))
    return Pipeline([("scaler", StandardScaler()), ("lasso", LassoCV(cv=cv, max_iter=5000, n_jobs=1))])


def r2(y, yhat):
    return 1 - np.mean((y - yhat) ** 2) / np.var(y)
