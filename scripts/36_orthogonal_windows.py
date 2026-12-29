"""
Script 36: Orthogonal estimates for the sub-windows of the drift

Script 32_day_split regressed the raw window returns CAR[2,5] and CAR[6,61] on the treatment
residual of the main forest. Without residualizing the outcome, that moment loses the
protection of the orthogonal score against errors in the treatment model, so it does not
support the same inference as the main specification. Here each window return is itself
residualized with the outcome learner of 16_causal_forest, cross-fitted over the same firm folds, and
the window effect is the same partialling-out moment as in the main analysis:

    theta_w = sum(D_res * Y_res_w) / sum(D_res^2)

D_res is the treatment residual of the main forest (cate_estimates.parquet). It depends on
the treatment model only, so it is the same for every outcome.

Two variants:
  A  exact additive: unwinsorized CAR[2,5] and CAR[6,61]. The total effect is estimated
     with the sum of the two outcome residuals, so theta_2_5 + theta_6_61 = theta_total
     holds exactly and the early-window share is well defined.
  B  winsorized as in 32_day_split (each window at the 1st and 99th percentile of the panel).
     Closer to the main CAR[2,61], but the parts do not add up exactly; shares are
     approximate.
As a check, the panel CAR[2,61] is residualized with the same code on the full forest
sample; with the full panel this reproduces Y_res of 16_causal_forest.

Inference: five cluster variants as in all v2 scripts. The early-window share and its
change against 1974-1989 get delta-method standard errors with clusters by calendar quarter
(periods share no quarter; firms that span two periods are treated as independent).

Run   : python 36_orthogonal_windows.py          (resumes from checkpoints)
Input : data/processed/panel_final_v2.parquet, scripts/kontrollliste_v2.csv,
        results/cate_estimates.parquet, results/car_windows_v2.parquet (32_day_split),
        results/crsp_exchcd_by_year.parquet (28_time_nyse), results/day_split_v2.csv (optional)
Output: results/day_split_orth_v2.txt, results/day_split_orth_v2.csv,
        results/car_windows_res_v2.parquet, checkpoints in results/checkpoints_36/
"""
import time

import numpy as np
import pandas as pd

from lib_inference import CLUSTERS, PP, RESULTS, Log, add_clusters, ate
from lib_sample import N_FOLDS, OUTCOME, RF_TREES, TEST_MODE, load_sample, model_y, preprocess_full

CK = RESULTS / "checkpoints_36"
CK.mkdir(parents=True, exist_ok=True)
log = Log()


def crossfit_y(name, y, X, fold, folds=range(N_FOLDS)):
    """Cross-fitted outcome residual with the 16_causal_forest outcome learner; one checkpoint per fold."""
    yhat = np.full(len(y), np.nan)
    for k in folds:
        p = CK / f"{name}_fold{k}.npy"
        te = fold == k
        if p.exists():
            yhat[te] = np.load(p)
            continue
        t0 = time.time()
        m = model_y().fit(X[~te], y[~te])
        yhat[te] = m.predict(X[te])
        np.save(p, yhat[te])
        print(f"  {name} fold {k}: {time.time() - t0:.0f}s", flush=True)
        del m
    return y - yhat


# Sample of 16_causal_forest
panel, V_FEATS, W_COLS, fold = load_sample()
V, W = preprocess_full(panel[V_FEATS], panel[W_COLS])
X = np.hstack([V, W])
est = pd.read_parquet(RESULTS / "cate_estimates.parquet")
assert len(est) == len(panel), f"rows differ: {len(est)} vs {len(panel)}"
assert (est["permno"].to_numpy() == panel["permno"].to_numpy()).all()
assert (pd.to_datetime(est["rdq"]).to_numpy() == pd.to_datetime(panel["rdq"]).to_numpy()).all()
assert (est["fold"].to_numpy() == fold).all(), "firm folds differ from 16_causal_forest"
v_dev = np.abs(est[V_FEATS].to_numpy(float) - V).max()

log("ORTHOGONAL ESTIMATES FOR THE SUB-WINDOWS OF THE DRIFT (script 36_orthogonal_windows)")
log(f"Forest sample of 16_causal_forest: {len(panel):,} announcements, {panel.permno.nunique():,} firms, "
    f"{N_FOLDS} firm folds (identical to cate_estimates.parquet); V {V.shape[1]}, W {W.shape[1]}")
log(f"Outcome learner: random forest, {RF_TREES} trees, max_features sqrt, min_samples_leaf 5, "
    f"cross-fitted on the firm folds; D_res from 16_causal_forest{'  [TEST MODE]' if TEST_MODE else ''}")
log(f"Max deviation of the rebuilt V from 16_causal_forest: {v_dev:.2e}")

# Check: residualized CAR[2,61] against Y_res of 16_causal_forest, fold 0 only
y_chk = crossfit_y("check_CAR_2_61", panel[OUTCOME].to_numpy(float), X, fold, folds=[0])
m0 = fold == 0
dev = np.abs(y_chk[m0] - est["Y_res"].to_numpy()[m0])
log(f"Check on fold 0, panel CAR[2,61] residualized here vs Y_res of 16_causal_forest: corr "
    f"{np.corrcoef(y_chk[m0], est['Y_res'].to_numpy()[m0])[0, 1]:.6f}, max abs diff {dev.max():.2e}, "
    f"mean abs diff {dev.mean():.2e} (identical code and data give a difference near 0)")

# Window returns
cw = pd.read_parquet(RESULTS / "car_windows_v2.parquet")
cw["rdq"] = pd.to_datetime(cw["rdq"])
q = {c: cw[c].quantile([0.01, 0.99]).to_numpy() for c in ["CAR_2_5", "CAR_6_61"]}   # panel percentiles, as in 32_day_split
df = est[["permno", "rdq", "SIZE", "D_res", "Y_res"]].copy()
df["rdq"] = pd.to_datetime(df["rdq"])
df = df.merge(cw[["permno", "rdq", "CAR_2_5", "CAR_6_61", "CAR_2_61_check"]], on=["permno", "rdq"], how="left")
assert len(df) == len(est)
ok = df[["CAR_2_5", "CAR_6_61"]].notna().all(axis=1).to_numpy()
add = np.abs(df.loc[ok, "CAR_2_5"] + df.loc[ok, "CAR_6_61"] - df.loc[ok, "CAR_2_61_check"])
log(f"Both windows available for {ok.mean():.2%} of the forest sample ({ok.sum():,}); "
    f"CAR[2,5] + CAR[6,61] = recomputed CAR[2,61] for {(add < 1e-9).mean():.4%} of them")
log(f"Winsorizing bounds (variant B, panel 1st/99th percentile): CAR[2,5] [{q['CAR_2_5'][0]:+.4f}; "
    f"{q['CAR_2_5'][1]:+.4f}], CAR[6,61] [{q['CAR_6_61'][0]:+.4f}; {q['CAR_6_61'][1]:+.4f}]")

# Rows with both windows
Xs, fs = X[ok], fold[ok]
res = {}
for name, y in [("A_2_5", df.loc[ok, "CAR_2_5"].to_numpy(float)),
                ("A_6_61", df.loc[ok, "CAR_6_61"].to_numpy(float)),
                ("B_2_5", df.loc[ok, "CAR_2_5"].clip(*q["CAR_2_5"]).to_numpy(float)),
                ("B_6_61", df.loc[ok, "CAR_6_61"].clip(*q["CAR_6_61"]).to_numpy(float)),
                ("B_2_61", panel.loc[ok, OUTCOME].to_numpy(float))]:
    res[name] = crossfit_y(name, y, Xs, fs)
s = df[ok].reset_index(drop=True)
for k, v in res.items():
    s[f"res_{k}"] = v
s["res_A_tot"] = s["res_A_2_5"] + s["res_A_6_61"]
s["res_B_sum"] = s["res_B_2_5"] + s["res_B_6_61"]
s.to_parquet(RESULTS / "car_windows_res_v2.parquet", index=False)

# NYSE size groups
s = add_clusters(s)
s["yr"] = s["rdq"].dt.year
ex = pd.read_parquet(RESULTS / "crsp_exchcd_by_year.parquet")
same = s[["permno", "yr"]].merge(ex, on=["permno", "yr"], how="left")["exchcd"]
prev = s[["permno", "yr"]].assign(yr=s["yr"] - 1).merge(ex, on=["permno", "yr"], how="left")["exchcd"]
s["exchcd"] = same.fillna(prev).to_numpy()
nyse = s[s["exchcd"] == 1].groupby("quarter")["SIZE"].quantile([0.2, 0.5]).unstack()
p20, p50 = s["quarter"].map(nyse[0.2]), s["quarter"].map(nyse[0.5])
s["grp"] = np.where(s["SIZE"] < p20, "micro", np.where(s["SIZE"] < p50, "small", "big"))
last_q = s["quarter"].max()

PERIODS = [("1974-1989", 1974, 1989), ("1990-2004", 1990, 2004), ("2005-2015", 2005, 2015),
           ("2016-2019", 2016, 2019), ("2016-2024", 2016, 2024), ("2020-2024", 2020, 2024),
           ("2020-2024 excl. last quarter", 2020, 2024), ("all years", 1974, 2024)]


def share_stats(d, ya, yt, groups):
    """theta_a / theta_t and its delta-method variance, clusters given by groups."""
    S = d @ d
    ta, tt = (d @ ya) / S, (d @ yt) / S
    pa, pt = d * (ya - ta * d) / S, d * (yt - tt * d) / S
    g = pd.factorize(groups)[0]
    A = np.column_stack([np.bincount(g, pa), np.bincount(g, pt)])
    cov = A.T @ A
    grad = np.array([1 / tt, -ta / tt ** 2])
    return ta / tt, float(grad @ cov @ grad)


def subset(g, a, b, name):
    m = s["yr"].between(a, b)
    if g != "all":
        m &= s["grp"] == g
    if "excl. last" in name:
        m &= s["quarter"] != last_q
    return s[m].reset_index(drop=True)


rows, shares, out_ok = [], {}, {}
for var, cols in [("A exact additive (unwinsorized)", ("res_A_2_5", "res_A_6_61", "res_A_tot")),
                  ("B winsorized per window (approximate shares)", ("res_B_2_5", "res_B_6_61", "res_B_sum"))]:
    log("")
    log(f"VARIANT {var}")
    log("  orthogonal moment, pp per SUE_BT decile; t clustered by quarter (two-way in brackets); "
        "share of days 2-5 with delta-method SE (quarter)")
    log(f"  {'group':<6}{'period':<30}{'n':>8}{'quarters':>9}{'days 2-61':>17}{'days 2-5':>17}"
        f"{'days 6-61':>17}{'share 2-5':>15}" + ("" if var[0] == "A" else f"{'CAR 2-61':>17}"))
    for g in ["micro", "small", "big", "all"]:
        for name, a, b in PERIODS:
            sub = subset(g, a, b, name)
            if len(sub) < 50:
                continue
            r = {c: ate(sub, ycol=c) for c in cols}
            sh, vs = share_stats(sub["D_res"].to_numpy(float), sub[cols[0]].to_numpy(float),
                                 sub[cols[2]].to_numpy(float), sub["quarter"])
            shares[(var[0], g, name)] = (sh, vs)
            out_ok[(var[0], g, name)] = abs(r[cols[2]]["t_quarter"]) >= 1.96
            row = dict(variant=var[0], group=g, period=name, n=len(sub), quarters=sub["quarter"].nunique(),
                       share_2_5=sh, se_share_quarter=np.sqrt(vs))
            for lab, c in zip(["2_5", "6_61", "total"], [cols[0], cols[1], cols[2]]):
                row[f"theta_{lab}_pp"] = r[c]["theta"] * PP
                for cl in CLUSTERS:
                    row[f"t_{lab}_{cl}"] = r[c][f"t_{cl}"]
            line = (f"  {g:<6}{name:<30}{len(sub):>8,}{row['quarters']:>9}"
                    + "".join(f"{r[c]['theta'] * PP:>+8.3f} ({r[c]['t_quarter']:>4.1f}/{r[c]['t_twoway']:>4.1f})"
                              for c in [cols[2], cols[0], cols[1]])
                    + (f"{sh:>8.0%} ({np.sqrt(vs):.2f})" if abs(r[cols[2]]["t_quarter"]) >= 1.96
                       else f"{'n/a':>8} {'':>6}"))
            if var[0] == "B":
                rb = ate(sub, ycol="res_B_2_61")
                row["theta_B_2_61_pp"], row["t_B_2_61_quarter"] = rb["theta"] * PP, rb["t_quarter"]
                line += f"{rb['theta'] * PP:>+8.3f} ({rb['t_quarter']:>4.1f}/{rb['t_twoway']:>4.1f})"
            rows.append(row)
            log(line)
    log("  change of the share of days 2-5 against 1974-1989 (delta method, quarter clusters, periods independent):")
    for g in ["micro", "small", "big", "all"]:
        if (var[0], g, "1974-1989") not in shares:
            continue
        s0, v0 = shares[(var[0], g, "1974-1989")]
        parts = []
        for name in ["2005-2015", "2016-2019", "2020-2024"]:
            ok_tot = out_ok.get((var[0], g, name), False)
            if (var[0], g, name) in shares and ok_tot and out_ok.get((var[0], g, "1974-1989"), False):
                s1, v1 = shares[(var[0], g, name)]
                parts.append(f"{name} {s1 - s0:+.0%} (t {(s1 - s0) / np.sqrt(v0 + v1):.1f})")
        log(f"    {g:<6}" + " | ".join(parts))
    log("  shares are shown only where the total effect is significant at 5 % (t quarter); the csv keeps all")

out = pd.DataFrame(rows)
out.to_csv(RESULTS / "day_split_orth_v2.csv", index=False)

# Comparison with 32_day_split
old_path = RESULTS / "day_split_v2.csv"
if old_path.exists():
    old = pd.read_csv(old_path)
    old = old[old["estimator"] == "moment"].set_index(["group", "period"])
    log("")
    log("COMPARISON WITH 32_day_split (raw window return on D_res, demeaned by quarter), micro caps, pp per decile")
    log(f"  {'period':<12}{'32: 2-5':>9}{'36A: 2-5':>10}{'32: 6-61':>10}{'36A: 6-61':>11}{'32 share':>10}"
        f"{'36A share':>11}{'36B share':>11}")
    for name, _, _ in PERIODS[:6]:
        if ("micro", name) not in old.index:
            continue
        o = old.loc[("micro", name)]
        nA = out[(out.variant == "A") & (out.group == "micro") & (out.period == name)]
        nB = out[(out.variant == "B") & (out.group == "micro") & (out.period == name)]
        if nA.empty or nB.empty:
            continue
        nA, nB = nA.iloc[0], nB.iloc[0]
        log(f"  {name:<12}{o['d2_5_pp']:>+9.3f}{nA['theta_2_5_pp']:>+10.3f}{o['d6_61_pp']:>+10.3f}"
            f"{nA['theta_6_61_pp']:>+11.3f}{o['share_2_5']:>10.0%}{nA['share_2_5']:>11.0%}{nB['share_2_5']:>11.0%}")
log.save(RESULTS / "day_split_orth_v2.txt")
