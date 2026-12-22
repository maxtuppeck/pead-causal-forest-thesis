"""Script 34: calibration ratios, Table 6.1 on within-quarter quartiles, unit of VOL.

Reads results/cate_estimates.parquet, cate_firm_holdout.parquet, cate_estimates_post.parquet and
data/processed/panel_final_v2.parquet. Writes results/calibration_size_v2.txt.
Call: python 34_calibration_size_table.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_inference import PP, PROCESSED, RESULTS, Log, add_clusters, ols_all

log = Log()
log("CALIBRATION RATIOS, TABLE 6.1 ON WITHIN-QUARTER QUARTILES, VOL UNIT (script 34_calibration_size_table)")

est = pd.read_parquet(RESULTS / "cate_estimates.parquet")
est = add_clusters(est.dropna(subset=["Y_res", "D_res"]).reset_index(drop=True))
fh = pd.read_parquet(RESULTS / "cate_firm_holdout.parquet")
est = est.merge(fh[["permno", "rdq", "cate_firm_holdout"]], on=["permno", "rdq"], how="left")
post = pd.read_parquet(RESULTS / "cate_estimates_post.parquet")
post = add_clusters(post.dropna(subset=["Y_res", "D_res"]).reset_index(drop=True))


def calib(df, tau):
    d = df["D_res"].to_numpy(float)
    tau = np.asarray(tau, float)
    tbar = tau.mean()
    p, se, _ = ols_all(df["Y_res"], np.column_stack([tbar * d, d * (tau - tbar)]), df)
    out = {}
    for k, name in enumerate(["beta_1", "beta_2"]):
        out[name] = (p[k], p[k] / se["quarter"][k], (p[k] - 1) / se["quarter"][k],
                     (p[k] - 1) / se["twoway"][k])
    return tbar, out


log("\n1  CALIBRATION: Y_res on mean(tau) x D_res and (tau - mean) x D_res; 1 = calibrated")
for name, df, col in [("OOB, full sample", est, "cate_oob"),
                      ("firm held-out", est, "cate_firm_holdout"),
                      ("OOB, post-March 2020 forest", post, "cate_oob")]:
    tbar, c = calib(df, df[col])
    b1, b2 = c["beta_1"], c["beta_2"]
    log(f"  {name:<28} mean prediction {tbar * PP:.3f} pp | beta_1 {b1[0]:.3f} (t {b1[1]:.1f}; "
        f"against 1: t quarter {b1[2]:.2f}, two-way {b1[3]:.2f}) | beta_2 {b2[0]:.3f} (t {b2[1]:.1f}; "
        f"against 1: {b2[2]:.2f})")

log("\n2  TABLE 6.1 ON SIZE QUARTILES FORMED WITHIN EACH CALENDAR QUARTER")
pan = pd.read_parquet(PROCESSED / "panel_final_v2.parquet",
                      columns=["permno", "rdq", "SIZE", "DOLVOL", "VOL", "TURNOVER", "cshoq"])
pan["rdq"] = pd.to_datetime(pan["rdq"])
est["rdq"] = pd.to_datetime(est["rdq"])
t = est[["permno", "rdq", "quarter", "cate"]].merge(
    pan.rename(columns={"SIZE": "SIZE_raw", "DOLVOL": "DOLVOL_raw"}), on=["permno", "rdq"], how="left")
t["q"] = t.groupby("quarter")["SIZE_raw"].transform(
    lambda x: pd.qcut(x.rank(method="first"), 4, labels=False)) + 1
t["me"] = np.exp(t["SIZE_raw"])          # market equity in USD million
t["year"] = t["rdq"].dt.year
sh = t.groupby(["quarter", "q"])[["me", "cate"]].sum().groupby(level=0).transform(lambda x: x / x.sum())
mes, taus = sh["me"].groupby(level=1).mean(), sh["cate"].groupby(level=1).mean()
recent = t[t["year"] >= 2015]
log("  quartile | median ME USD m (all / 2015-24) | median DOLVOL USD/day (all / 2015-24) | mean tau pp | "
    "mean MV share | mean share of summed tau | n")
for k in range(1, 5):
    a, r = t[t["q"] == k], recent[recent["q"] == k]
    log(f"  Q{k} | {a['me'].median():,.0f} / {r['me'].median():,.0f} | {a['DOLVOL_raw'].median():,.0f} / "
        f"{r['DOLVOL_raw'].median():,.0f} | {a['cate'].mean() * PP:.3f} | {mes.loc[k]:.2%} | {taus.loc[k]:.1%} | {len(a):,}")
log(f"  smaller half: {taus.loc[[1, 2]].sum():.1%} of the summed estimate at {mes.loc[[1, 2]].sum():.2%} of market value")
w = t["me"] / t.groupby("quarter")["me"].transform("sum")
log(f"  mean tau weighted by market value within quarter, averaged over quarters: "
    f"{(t.assign(w=w, wt=w * t['cate']).groupby('quarter')[['wt', 'w']].sum().pipe(lambda g: g['wt'] / g['w']).mean()) * PP:.3f} pp")

log("\n3  VOL UNIT CHECK (panel, all announcements with the inputs)")
c = pan.dropna(subset=["VOL", "TURNOVER", "cshoq"])
c = c[(c["cshoq"] > 0) & (c["TURNOVER"] > 0)]
ratio = c["VOL"] / (c["cshoq"] * 1e6) / c["TURNOVER"]
log(f"  n {len(c):,} | median VOL {c['VOL'].median():,.0f} | median cshoq (m) {c['cshoq'].median():.2f} | "
    f"median TURNOVER {c['TURNOVER'].median():.4f}")
log(f"  median of VOL / (cshoq x 1e6) / TURNOVER: {ratio.median():,.1f} "
    f"(about 21 if VOL is monthly volume in shares and TURNOVER a daily ratio)")

log.save(RESULTS / "calibration_size_v2.txt")
