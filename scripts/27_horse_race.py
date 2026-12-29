"""
Script 27: Out-of-sample horse race between the causal forest and parametric projections

Every model is estimated on the residuals of four firm folds and predicts the conditional
effect for the announcements of the fifth fold (folds as in 14_dml and 16_causal_forest, so no firm is
ever predicted by a model that saw one of its announcements). The parametric models are the
least squares fit of Y_res on D_res x [1, g(V)], i.e. the R-learner with a linear effect
function; the forest predictions come from 26_firm_holdout (2,000 trees per fold).

Input : results/cate_estimates.parquet, results/cate_firm_holdout.parquet (26_firm_holdout)
Output: results/horse_race_v2.txt, results/horse_race_v2.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib_inference import FEATURES, PP, RESULTS, Log, calibration, group_effects, load_estimates, scale_features

BLOCK = ["SIZE", "DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
log = Log()
est = load_estimates("cate_estimates.parquet")
fh = pd.read_parquet(RESULTS / "cate_firm_holdout.parquet")
assert len(fh) == len(est) and (fh["permno"].to_numpy() == est["permno"].to_numpy()).all()
d = est["D_res"].to_numpy(float)
y = est["Y_res"].to_numpy(float)
fold = est["fold"].to_numpy()
Z = scale_features(est, FEATURES)
Z = (Z - Z.mean()) / Z.std(ddof=0)


def design(kind):
    if kind == "SIZE linear + quadratic":
        return np.column_stack([Z["SIZE"], Z["SIZE"] ** 2])
    if kind == "eight features linear":
        return Z.to_numpy()
    if kind == "block component + BM, ARBRISK, BETA":
        B = Z[BLOCK].to_numpy()
        _, vec = np.linalg.eigh(np.corrcoef(B.T))
        return np.column_stack([B @ vec[:, -1], Z[["BM", "ARBRISK", "BETA"]].to_numpy()])
    if kind == "linear + squares + pairwise interactions":
        A = Z.to_numpy()
        cols = [A, A ** 2] + [(A[:, i] * A[:, j])[:, None] for i in range(8) for j in range(i + 1, 8)]
        return np.column_stack(cols)
    if kind == "decile dummies per feature (additive)":
        cols = []
        for f in FEATURES:
            dec = pd.qcut(est[f].rank(method="first"), 10, labels=False).to_numpy()
            cols += [(dec == k).astype(float) for k in range(1, 10)]
        return np.column_stack(cols)
    raise ValueError(kind)


def out_of_sample(G):
    X = np.column_stack([np.ones(len(G)), G])
    pred = np.empty(len(G))
    for k in np.unique(fold):
        tr = fold != k
        b, *_ = np.linalg.lstsq(X[tr] * d[tr, None], y[tr], rcond=None)
        pred[~tr] = X[~tr] @ b
    return pred


const = np.empty(len(est))
for k in np.unique(fold):
    tr = fold != k
    const[~tr] = (d[tr] @ y[tr]) / (d[tr] @ d[tr])


def rloss(tau):
    return (y - tau * d) ** 2


preds = {"causal forest (26_firm_holdout)": fh["cate_firm_holdout"].to_numpy(float)}
for kind in ["SIZE linear + quadratic", "eight features linear", "block component + BM, ARBRISK, BETA",
             "linear + squares + pairwise interactions", "decile dummies per feature (additive)"]:
    preds[kind] = out_of_sample(design(kind))

log("HORSE RACE OUT OF SAMPLE BY FIRM FOLDS (script 27_horse_race)")
log(f"n = {len(est):,} announcements, {est.permno.nunique():,} firms, 5 firm folds; constant effect per fold "
    f"{np.unique(const).round(5).tolist()}")
log("")
log(f"  {'model':<42}{'slope':>7}{'t qtr':>7}{'t 2way':>8}{'G5-G1 pp':>10}{'t qtr':>7}{'R-loss gain':>13}")
rows = []
L0 = rloss(const).mean()
for name, tau in preds.items():
    c = calibration(est, tau).set_index("variable").loc["slope"]
    q = pd.qcut(pd.Series(tau).rank(method="first"), 5, labels=False).to_numpy() + 1
    _, g, _, con = group_effects(est, q)
    gain = (L0 - rloss(tau).mean()) * 1e6
    rows.append(dict(model=name, slope=c["coef"], t_slope_quarter=c["t_quarter"], t_slope_twoway=c["t_twoway"],
                     g5_g1_pp=-con["diff"] * PP, t_g5_g1_quarter=-con["t_quarter"], rloss_gain_1e6=gain))
    log(f"  {name:<42}{c['coef']:>7.2f}{c['t_quarter']:>7.1f}{c['t_twoway']:>8.1f}"
        f"{-con['diff'] * PP:>10.3f}{-con['t_quarter']:>7.1f}{gain:>13.2f}")
pd.DataFrame(rows).to_csv(RESULTS / "horse_race_v2.csv", index=False)

log("")
log("Paired R-loss tests (gain of the first over the second, x 1e6; t clustered by quarter)")
groups = pd.factorize(est["quarter"])[0]
F, LIN = preds["causal forest (26_firm_holdout)"], preds["eight features linear"]
best = max(rows[1:], key=lambda r: r["rloss_gain_1e6"])["model"]
pairs = [("forest", F, "constant", const), ("eight features linear", LIN, "constant", const),
         ("forest", F, "eight features linear", LIN)]
if best != "eight features linear":
    pairs.append(("forest", F, best, preds[best]))
for na, a, nb, b in pairs:
    diff = (rloss(b) - rloss(a)) * 1e6
    r = sm.OLS(diff, np.ones(len(diff))).fit(cov_type="cluster", cov_kwds={"groups": groups})
    log(f"  {na} vs {nb}: {r.params[0]:+.2f} (t {r.tvalues[0]:.1f})")
log.save(RESULTS / "horse_race_v2.txt")
