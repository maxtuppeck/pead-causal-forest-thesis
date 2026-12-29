"""
Script 22: Additional analyses

Input : results/ (cate_estimates, cate_leafsize, dml_residuals of both panels,
        dml_ate_*.csv), data/processed/panel_final_v2(_ALPHA).parquet
Output: results/zusatzrechnungen_v2.txt and csv files
"""
import numpy as np
import pandas as pd

from lib_inference import (scale_features, RESULTS, PROCESSED, FEATURES, PP, Log, add_clusters, ate, blp, calibration,
                          group_effects, holm, load_estimates, quartiles)

log = Log()
est = load_estimates("cate_estimates.parquet")


def quartile_contrast(df, f):
    _, g, se, con = group_effects(df, quartiles(df[f]))
    return con


log("2.1 MULTIPLE TESTING: Q1-Q4 contrasts of the group effects, full sample")
rows = []
for f in FEATURES:
    con = quartile_contrast(est, f)
    rows.append(dict(feature=f, diff_pp=con["diff"] * PP, t_quarter=con["t_quarter"], t_twoway=con["t_twoway"]))
mt = pd.DataFrame(rows)
from scipy import stats
for k in ["quarter", "twoway"]:
    mt[f"p_{k}"] = 2 * stats.norm.sf(np.abs(mt[f"t_{k}"]))
    mt[f"p_holm_{k}"] = holm(mt[f"p_{k}"])
mt["bonferroni_5pct_twoway"] = mt["p_twoway"] < 0.05 / len(FEATURES)
log(mt.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
mt.to_csv(RESULTS / "multiple_testing_q1q4_v2.csv", index=False)

log("\n2.2 COLLINEARITY OF THE FEATURES (CATE sample)")
V = est[FEATURES].astype(float)
corr = V.corr(method="spearman")
log(corr.to_string(float_format=lambda v: f"{v:+.2f}"))
Vs = scale_features(est, FEATURES)  # VIF on the BLP scale (logs for volume, turnover, ILLIQ)
Z = (Vs - Vs.mean()) / Vs.std(ddof=0)
vif = {}
for f in FEATURES:
    others = Z.drop(columns=f).to_numpy()
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(Z)), others]), Z[f].to_numpy(), rcond=None)
    resid = Z[f].to_numpy() - np.column_stack([np.ones(len(Z)), others]) @ beta
    r2 = 1 - resid.var() / Z[f].var(ddof=0)
    vif[f] = 1 / (1 - r2)
log("VIF (BLP scale): " + ", ".join(f"{f} {v:.1f}" for f, v in vif.items()))
corr.to_csv(RESULTS / "feature_correlation_v2.csv")
pd.Series(vif, name="VIF").to_csv(RESULTS / "feature_vif_v2.csv")

log("\n2.3 LINEAR INTERACTIONS SUE x Z (joint, Z standardized), residuals of 14_dml, pp per decile per SD")
HS_Z = ["PASTRET", "REPLAG", "SAMEFIS", "SIZE", "BM"]
rows = []
for panel, rfile, pfile in [("market-model", "marketmodel/dml_residuals.parquet", "panel_final_v2_ALPHA.parquet"),
                            ("market-adjusted", "dml_residuals.parquet", "panel_final_v2.parquet")]:
    if not (RESULTS / rfile).exists():
        log(f"  {panel}: {rfile} not found, skipped"); continue
    res = pd.read_parquet(RESULTS / rfile)
    zvals = pd.read_parquet(PROCESSED / pfile, columns=["permno", "rdq"] + HS_Z)
    res = add_clusters(res.merge(zvals, on=["permno", "rdq"], how="left"))
    for spec, ycol, dcol in [("Lasso", "Y_res_lasso", "D_res_SUE_BT_decile_lasso"),
                             ("RF", "Y_res_rf", "D_res_SUE_BT_decile_rf")]:
        df = res.dropna(subset=[ycol, dcol] + HS_Z).reset_index(drop=True)
        t = blp(df, HS_Z, ycol, dcol)
        for _, r in t.iterrows():
            rows.append(dict(panel=panel, spec=spec, n=len(df), variable=r["variable"], coef_pp=r["coef"] * PP,
                             t_firm=r["t_firm"], t_twoway=r["t_twoway"]))
        log(f"  {panel:<16}{spec:<6} n {len(df):,}: " + " | ".join(
            f"{r['variable']} {r['coef'] * PP:+.3f} (t {r['t_twoway']:.1f})" for _, r in t.iterrows()))
pd.DataFrame(rows).to_csv(RESULTS / "hs_interactions_v2.csv", index=False)

log("\n2.4 HETEROGENEITY UNDER OTHER LEARNERS AND SURPRISE MEASURES (market-adjusted, CATE sample)")
rows = []
sets = [("forest (16_causal_forest)", est, "Y_res", "D_res")]
if (RESULTS / "dml_residuals.parquet").exists():
    res = pd.read_parquet(RESULTS / "dml_residuals.parquet")
    base = est[["permno", "rdq"] + FEATURES]
    for t in ["SUE_BT_decile", "SUE_decile", "EAR_decile"]:
        for spec, ycol in [("lasso", "Y_res_lasso"), ("rf", "Y_res_rf")]:
            dcol = f"D_res_{t}_{spec}"
            if dcol in res.columns:
                df = add_clusters(base.merge(res[["permno", "rdq", ycol, dcol]], on=["permno", "rdq"])
                                  .dropna().reset_index(drop=True))
                sets.append((f"{t}, {spec} (14_dml)", df, ycol, dcol))
for name, df, ycol, dcol in sets:
    t = blp(df, FEATURES, ycol, dcol).set_index("variable")
    row = dict(residuals=name, n=len(df), ate_pp=t.loc["ATE", "coef"] * PP, size_coef_pp=t.loc["SIZE", "coef"] * PP,
               size_t_firm=t.loc["SIZE", "t_firm"], size_t_twoway=t.loc["SIZE", "t_twoway"])
    for f in ["SIZE", "DOLVOL", "TURNOVER", "ILLIQ", "BM"]:
        _, _, _, con = group_effects(df, quartiles(df[f]), ycol, dcol)
        row[f"{f}_q1q4_pp"], row[f"{f}_q1q4_t_qtr"] = con["diff"] * PP, con["t_quarter"]
    rows.append(row)
    log(f"  {name:<26} n {len(df):>8,} ATE {row['ate_pp']:+.3f} pp | SIZE BLP {row['size_coef_pp']:+.3f} "
        f"(t firm {row['size_t_firm']:.2f}) | Q1-Q4 SIZE {row['SIZE_q1q4_pp']:+.3f} (t {row['SIZE_q1q4_t_qtr']:.1f}), "
        f"DOLVOL {row['DOLVOL_q1q4_pp']:+.3f} (t {row['DOLVOL_q1q4_t_qtr']:.1f}), "
        f"ILLIQ {row['ILLIQ_q1q4_pp']:+.3f} (t {row['ILLIQ_q1q4_t_qtr']:.1f})")
pd.DataFrame(rows).to_csv(RESULTS / "heterogeneity_robustness_v2.csv", index=False)

log("\n2.5 LEAF SIZE (final forest refitted on the same residuals)")
if (RESULTS / "cate_leafsize.parquet").exists():
    leaf = est.merge(pd.read_parquet(RESULTS / "cate_leafsize.parquet"), on=["permno", "rdq"])
    rows = []
    for L in [10, 25, 50, 100]:
        c = calibration(leaf, leaf[f"oob_leaf{L}"]).iloc[1]
        q = quartiles(leaf["SIZE"])
        m = leaf.groupby(q)[f"cate_leaf{L}"].mean() * PP
        rows.append(dict(min_samples_leaf=L, mean_pp=leaf[f"cate_leaf{L}"].mean() * PP,
                         sd_pp=leaf[f"cate_leaf{L}"].std() * PP, oob_slope=c["coef"], oob_slope_t_qtr=c["t_quarter"],
                         size_q1_pp=m.iloc[0], size_q4_pp=m.iloc[-1]))
        r = rows[-1]
        log(f"  leaf {L:>3}: mean {r['mean_pp']:+.3f} pp, sd {r['sd_pp']:.3f}, OOB slope {r['oob_slope']:.2f} "
            f"(t qtr {r['oob_slope_t_qtr']:.1f}), SIZE Q1 {r['size_q1_pp']:+.3f} -> Q4 {r['size_q4_pp']:+.3f}")
    pd.DataFrame(rows).to_csv(RESULTS / "leafsize_v2.csv", index=False)

log("\n2.7 PARTIALLY LINEAR COEFFICIENT VERSUS FOREST MEAN")
d2 = est["D_res"].to_numpy() ** 2
plm = ate(est)["theta"]
log(f"  moment on the forest residuals (variance-weighted): {plm * PP:+.4f} pp")
log(f"  mean of tau (equal weights):                        {est['cate'].mean() * PP:+.4f} pp")
log(f"  tau weighted by D_res^2:                            {np.sum(d2 * est['cate']) / d2.sum() * PP:+.4f} pp")
for f in ["dml_ate_lasso.csv", "dml_ate_rf.csv"]:
    if (RESULTS / f).exists():
        a = pd.read_csv(RESULTS / f).set_index("treatment").loc["SUE_BT_decile"]
        log(f"  14_dml {a['spec']:<5} (n {int(a['n']):,}): {a['theta'] * PP:+.4f} pp, R²(D) {a['r2_d']:.3f}")

log("\n2.8 ECONOMIC MAGNITUDE (gross, before trading costs): implied CAR[2,61] spread D10 - D1 = 9 x theta")
log(f"  forest mean: {9 * est['cate'].mean() * PP:+.2f} pp | forest-residual moment: {9 * plm * PP:+.2f} pp")
_, g, se, _ = group_effects(est, quartiles(est["SIZE"]))
log(f"  smallest size quartile: {9 * g[0] * PP:+.2f} pp | largest: {9 * g[-1] * PP:+.2f} pp")

log.save(RESULTS / "zusatzrechnungen_v2.txt")
print(f"\n-> {RESULTS / 'zusatzrechnungen_v2.txt'}")
