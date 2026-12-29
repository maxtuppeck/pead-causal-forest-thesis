"""
Shared helpers for the local analysis scripts 18 to 36.

The results folder defaults to results/ and can be redirected with the
environment variable MT_RESULTS (used for the test runs).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("MT_RESULTS", ROOT / "results"))
PROCESSED = ROOT / "data" / "processed"

FEATURES = ["SIZE", "DOLVOL", "VOL", "TURNOVER", "ILLIQ", "BM", "ARBRISK", "BETA"]
LABELS = {"SIZE": "Firm size", "DOLVOL": "Dollar volume", "VOL": "Trading volume",
          "TURNOVER": "Share turnover", "ILLIQ": "Illiquidity", "BM": "Book-to-market",
          "ARBRISK": "Arbitrage risk", "BETA": "Market beta"}
CLUSTERS = ["firm", "quarter", "twoway", "halfyear", "year"]
# In logs in the projection and the VIF (right-skewed in levels)
LOG_FEATURES = ["DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
PP = 100


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def add_clusters(df):
    df = df.copy()
    rdq = pd.to_datetime(df["rdq"])
    df["quarter"] = rdq.dt.to_period("Q").astype(str)
    df["halfyear"] = rdq.dt.year.astype(str) + "H" + np.where(rdq.dt.month <= 6, "1", "2")
    df["year"] = rdq.dt.year.astype(str)
    df["firm_quarter"] = df["permno"].astype(str) + "_" + df["quarter"]
    return df


def ols_all(y, X, df):
    """OLS with the five cluster variants; returns params and a dict of SE vectors."""
    model = sm.OLS(np.asarray(y, float), np.asarray(X, float))
    fits = {}
    for name, col in [("firm", "permno"), ("quarter", "quarter"), ("halfyear", "halfyear"),
                      ("year", "year"), ("_fq", "firm_quarter")]:
        fits[name] = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[col])[0]})
    v_tw = (np.asarray(fits["firm"].cov_params()) + np.asarray(fits["quarter"].cov_params())
            - np.asarray(fits["_fq"].cov_params()))
    # Two-way variance not positive: larger one-way variance
    one_way = np.maximum(np.diag(np.asarray(fits["firm"].cov_params())),
                         np.diag(np.asarray(fits["quarter"].cov_params())))
    diag_tw = np.diag(v_tw).copy()
    bad = diag_tw <= 0
    diag_tw[bad] = one_way[bad]
    v_tw[np.diag_indices_from(v_tw)] = diag_tw
    se = {k: np.asarray(fits[k].bse) for k in ["firm", "quarter", "halfyear", "year"]}
    se["twoway"] = np.sqrt(diag_tw)
    cov = {k: np.asarray(fits[k].cov_params()) for k in ["firm", "quarter", "halfyear", "year"]}
    cov["twoway"] = v_tw
    return np.asarray(fits["firm"].params), se, cov


def table(params, se, names):
    out = pd.DataFrame({"variable": names, "coef": params})
    for k in CLUSTERS:
        out[f"se_{k}"] = se[k]
        out[f"t_{k}"] = params / se[k]
        out[f"p_{k}"] = 2 * stats.norm.sf(np.abs(out[f"t_{k}"]))
    return out


def ate(df, ycol="Y_res", dcol="D_res"):
    """Partialling-out average effect with HC3 and the five cluster variants."""
    d = df[dcol].to_numpy(float)
    y = df[ycol].to_numpy(float)
    d2 = float(d @ d)
    theta = float(d @ y) / d2
    e = y - theta * d
    h = d ** 2 / d2
    se_hc3 = float(np.sqrt(np.sum((d * e / (1 - h)) ** 2)) / d2)
    params, se, _ = ols_all(y, d[:, None], df)
    out = {"n": len(df), "theta": theta, "se_hc3": se_hc3, "t_hc3": theta / se_hc3}
    for k in CLUSTERS:
        out[f"se_{k}"] = float(se[k][0])
        out[f"t_{k}"] = theta / float(se[k][0])
    return out


def scale_features(df, features=FEATURES):
    """Features on the BLP scale: logs for LOG_FEATURES, levels otherwise."""
    Z = df[list(features)].astype(float).copy()
    for f in Z.columns:
        if f in LOG_FEATURES:
            Z[f] = np.log(Z[f])
    return Z


def blp(df, features=FEATURES, ycol="Y_res", dcol="D_res"):
    """Best linear projection of the conditional effect on the standardized features."""
    Z = scale_features(df, features)
    Z = (Z - Z.mean()) / Z.std(ddof=0)
    d = df[dcol].to_numpy(float)
    X = np.column_stack([d] + [d * Z[f].to_numpy() for f in features])
    params, se, _ = ols_all(df[ycol], X, df)
    return table(params, se, ["ATE"] + list(features))


def group_effects(df, groups, ycol="Y_res", dcol="D_res"):
    """Effect within each group from the orthogonal moment; contrast first minus last."""
    g = np.asarray(groups)
    levels = np.sort(np.unique(g[~pd.isna(g)]))
    d = df[dcol].to_numpy(float)
    X = np.column_stack([d * (g == k) for k in levels])
    params, se, cov = ols_all(df[ycol], X, df)
    c = np.zeros(len(levels)); c[0], c[-1] = 1, -1
    contrast = {"diff": float(c @ params)}
    for k in CLUSTERS:
        s = float(np.sqrt(c @ cov[k] @ c))
        contrast[f"se_{k}"], contrast[f"t_{k}"] = s, contrast["diff"] / s
    return levels, params, se, contrast


def quartiles(x):
    return pd.qcut(pd.Series(x).rank(method="first"), 4, labels=False).to_numpy() + 1


def calibration(df, tau, ycol="Y_res", dcol="D_res"):
    """Y_res on D_res and D_res times the demeaned prediction (slope 1 = calibrated)."""
    d = df[dcol].to_numpy(float)
    tc = np.asarray(tau, float) - np.mean(tau)
    params, se, _ = ols_all(df[ycol], np.column_stack([d, d * tc]), df)
    return table(params, se, ["mean", "slope"])


def holm(pvals):
    """Holm-adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def load_estimates(name):
    """Forest estimates with the forest's own residuals and the cluster columns."""
    df = pd.read_parquet(RESULTS / name)
    return add_clusters(df.dropna(subset=["Y_res", "D_res"]).reset_index(drop=True))


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, msg=""):
        print(msg)
        self.lines.append(str(msg))

    def save(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n", encoding="utf-8")
