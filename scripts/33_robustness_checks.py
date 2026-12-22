"""
Script 33: Further robustness checks

Input : results/ (dml_residuals of both panels, cate_estimates, cate_estimates_post,
        cate_firm_holdout), data/processed/panel_final_v2(_ALPHA).parquet, scripts/kontrollliste_v2.csv
Output: results/robustness_checks_v2.txt
"""
import numpy as np
import pandas as pd

from lib_inference import (PP, PROCESSED, RESULTS, ROOT, Log, add_clusters, blp, calibration, group_effects,
                          load_estimates, ols_all, scale_features)

log = Log()

log("1  JOINT SUE x Z PROJECTION ON THE RESIDUALS OF 14_dml (pp per decile per SD, t two-way)")
base = ["PASTRET", "REPLAG", "SAMEFIS", "SIZE", "BM"]
block = ["DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
extra = ["ARBRISK", "BETA"]
for panel, rfile, pfile in [("market-adjusted", "dml_residuals.parquet", "panel_final_v2.parquet"),
                            ("market-model", "marketmodel/dml_residuals.parquet", "panel_final_v2_ALPHA.parquet")]:
    res = pd.read_parquet(RESULTS / rfile)
    z = pd.read_parquet(PROCESSED / pfile, columns=["permno", "rdq"] + base + block + extra)
    res = add_clusters(res.merge(z, on=["permno", "rdq"], how="left"))
    for spec, y, d in [("Lasso", "Y_res_lasso", "D_res_SUE_BT_decile_lasso"), ("RF", "Y_res_rf", "D_res_SUE_BT_decile_rf")]:
        df = res.dropna(subset=[y, d] + base + block + extra).reset_index(drop=True)
        for name, Z in [("five H&S moderators", base), ("+ liquidity block", base + block),
                        ("+ block, ARBRISK, BETA", base + block + extra)]:
            t = blp(df, Z, y, d)
            log(f"  {panel:<16}{spec:<6}{name:<24} n {len(df):,}: " + " | ".join(
                f"{r['variable']} {r['coef'] * PP:+.3f} ({r['t_twoway']:.1f})" for _, r in t.iterrows()))
        if panel == "market-adjusted" and spec == "Lasso":
            n_tab52 = len(res.dropna(subset=[y, d] + base))

est = load_estimates("cate_estimates.parquet")
log("\n2  EFFECT BY SIZE DECILE (forest residuals) AGAINST THE LINEAR PROJECTION ON SIZE, pp (SE quarter)")
t = blp(est, ["SIZE"]).set_index("variable")
zs = (est["SIZE"] - est["SIZE"].mean()) / est["SIZE"].std(ddof=0)
dec = pd.qcut(est["SIZE"].rank(method="first"), 10, labels=False).to_numpy() + 1
_, g, se, _ = group_effects(est, dec)
for k in range(10):
    lin = (t.loc["ATE", "coef"] + t.loc["SIZE", "coef"] * zs[dec == k + 1].mean()) * PP
    log(f"  D{k + 1:<3} realized {g[k] * PP:+.3f} ({se['quarter'][k] * PP:.3f})  linear {lin:+.3f}  "
        f"difference / SE {(g[k] * PP - lin) / (se['quarter'][k] * PP):+.1f}")

log("\n3  WITHIN SIZE TERCILES, TERCILES FORMED WITHIN EACH CALENDAR QUARTER: average T3 - T1 (t quarter)")


def qwithin(x, groups, n):
    return x.groupby(groups).transform(lambda s: pd.qcut(s.rank(method="first"), n, labels=False)).to_numpy() + 1


st = qwithin(est["SIZE"], est["quarter"], 3)
est["st"] = st
d = est["D_res"].to_numpy(float)
for f in ["DOLVOL", "VOL", "TURNOVER", "ILLIQ", "BM", "ARBRISK", "BETA"]:
    ft = qwithin(est[f], [est["quarter"], est["st"]], 3)
    cell = (st - 1) * 3 + ft
    p, _, cov = ols_all(est["Y_res"], np.column_stack([d * (cell == k) for k in range(1, 10)]), est)
    cs = []
    for s in range(3):
        c = np.zeros(9)
        c[s * 3 + 2], c[s * 3] = 1, -1
        cs.append(c)
    ca, cd = sum(cs) / 3, cs[0] - cs[2]
    log(f"  {f:<9} average {ca @ p * PP:+.2f} (t {(ca @ p) / np.sqrt(ca @ cov['quarter'] @ ca):.1f}) | "
        f"small - large {cd @ p * PP:+.2f} (t {(cd @ p) / np.sqrt(cd @ cov['quarter'] @ cd):.1f})")

log("\n4  CALIBRATION REGRESSION: beta_1 (mean prediction) and beta_2 (differential prediction), t quarter")
fh = pd.read_parquet(RESULTS / "cate_firm_holdout.parquet")
post = load_estimates("cate_estimates_post.parquet")
for name, df, tau in [("OOB, full sample", est, est["cate_oob"]), ("firm held-out", est, fh["cate_firm_holdout"]),
                      ("OOB, post-March 2020 forest", post, post["cate_oob"])]:
    c = calibration(df, tau.to_numpy()).set_index("variable")
    log(f"  {name:<28} beta_1 {c.loc['mean', 'coef']:.3f} (t {c.loc['mean', 't_quarter']:.1f}) | "
        f"beta_2 {c.loc['slope', 'coef']:.3f} (t {c.loc['slope', 't_quarter']:.1f}; against 1: "
        f"{(c.loc['slope', 'coef'] - 1) / c.loc['slope', 'se_quarter']:.1f})")

log("\n5  COUNTS")
log(f"  Table 5.2 sample (SUE_BT residual and PASTRET, REPLAG, SAMEFIS, SIZE, BM available): {n_tab52:,}")
q = pd.to_datetime(post["rdq"])
log(f"  post-March 2020 forest: {len(post):,} announcements, {post['quarter'].nunique()} calendar quarters, "
    f"first {q.min().date()}, last {q.max().date()}; announcements in the last quarter "
    f"{(post['quarter'] == post['quarter'].max()).sum():,}")
cl = pd.read_csv(ROOT / "scripts" / "kontrollliste_v2.csv", sep=";", encoding="utf-8-sig")
kt = cl[cl["rolle"] == "Kontrolle"]
log("  control list, decisions: " + ", ".join(f"{k} {v}" for k, v in kt["entscheidung"].value_counts().items()))
lag = kt[kt["entscheidung"] == "bleibt (verzögert)"]
log("  lagged controls by source: " + ", ".join(f"{k.split(' (')[0]} {v}" for k, v in lag["quelle"].value_counts().items()))
pan = pd.read_parquet(PROCESSED / "panel_final_v2.parquet", columns=["VOL", "TURNOVER", "DOLVOL"])
log(f"  VOL in the panel: median {pan['VOL'].median():,.1f}, mean {pan['VOL'].mean():,.1f}; "
    f"TURNOVER median {pan['TURNOVER'].median():.4f}; DOLVOL median {pan['DOLVOL'].median():,.1f}")
log.save(RESULTS / "robustness_checks_v2.txt")
