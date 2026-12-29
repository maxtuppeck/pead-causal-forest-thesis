"""
Script 24: three follow-up checks.
"""
import numpy as np, pandas as pd
from lib_inference import RESULTS, PP, Log, ols_all, group_effects, quartiles, load_estimates, scale_features
log = Log()
full = load_estimates("cate_estimates.parquet")


def ntile(x, k):
    return pd.qcut(pd.Series(x).rank(method="first"), k, labels=False).to_numpy() + 1


log("1  LIQUIDITY AND BETA WITHIN SIZE QUINTILES (feature terciles within each size quintile), pp, t qtr")
sq = ntile(full["SIZE"], 5)
for f in ["DOLVOL", "ILLIQ", "TURNOVER", "BETA", "BM", "ARBRISK"]:
    ft = np.zeros(len(full), int)
    for s in range(1, 6):
        m = sq == s; ft[m] = ntile(full.loc[m, f], 3)
    cell = sq * 10 + ft; lv = np.array(sorted(np.unique(cell))); ix = {c: i for i, c in enumerate(lv)}
    d = full["D_res"].to_numpy(float)
    p, se, cov = ols_all(full["Y_res"], np.column_stack([d * (cell == c) for c in lv]), full)
    parts = []; cs = []
    for s in range(1, 6):
        c = np.zeros(len(lv)); c[ix[s * 10 + 3]], c[ix[s * 10 + 1]] = 1, -1; cs.append(c)
        parts.append(f"S{s} {c @ p * PP:+.2f}({c @ p / np.sqrt(c @ cov['quarter'] @ c):+.1f})")
    ca = sum(cs[:3]) / 3
    log(f"  {f:<9} T3-T1 by size quintile: " + " ".join(parts) +
        f" | avg over S1-S3 {ca @ p * PP:+.2f} (t {ca @ p / np.sqrt(ca @ cov['quarter'] @ ca):+.2f})")
    # does the feature tercile still move size?
    ls = full["SIZE"]
    log(f"            mean SIZE in T1/T3 within S1: {ls[(sq == 1) & (ft == 1)].mean():.2f}/{ls[(sq == 1) & (ft == 3)].mean():.2f}, "
        f"within S2: {ls[(sq == 2) & (ft == 1)].mean():.2f}/{ls[(sq == 2) & (ft == 3)].mean():.2f}")

log("\n2  BLP WITHIN THE SMALLER HALF (SIZE below median), log scale, pp per SD, t qtr")
small = full[full["SIZE"] <= full["SIZE"].median()].reset_index(drop=True)
for feats in (["SIZE", "DOLVOL"], ["SIZE", "ILLIQ"], ["SIZE", "TURNOVER"], ["SIZE", "BETA"], ["SIZE", "DOLVOL", "BETA"]):
    Z = scale_features(small, feats); Z = (Z - Z.mean()) / Z.std(ddof=0)
    d = small["D_res"].to_numpy(float)
    p, se, cov = ols_all(small["Y_res"], np.column_stack([d] + [d * Z[c].to_numpy() for c in feats]), small)
    log("  " + ", ".join(f"{n} {p[i] * PP:+.3f}({p[i] / se['quarter'][i]:+.1f})" for i, n in enumerate(["ATE"] + feats)))
log(f"  corr(log SIZE, log DOLVOL) in the smaller half {np.corrcoef(small.SIZE, np.log(small.DOLVOL))[0, 1]:.2f}")

log("\n3  DECADES BY SIZE QUARTILE (quartiles within decade), orthogonal moment, pp (SE qtr)")
yr = pd.to_datetime(full["rdq"]).dt.year
for a, b in [(1974, 1989), (1990, 2004), (2005, 2019), (2020, 2024)]:
    df = full[(yr >= a) & (yr <= b)].reset_index(drop=True)
    lv, p, se, con = group_effects(df, quartiles(df["SIZE"]))
    log(f"  {a}-{b}: " + ", ".join(f"Q{int(l)} {x * PP:+.3f}({s * PP:.3f})" for l, x, s in zip(lv, p, se["quarter"])))

log("\n4  VALUE WEIGHTING")
me = np.exp(full["SIZE"])
log(f"  mean tau equal-weighted {full.cate.mean() * PP:.3f} pp | value-weighted {np.average(full.cate, weights=me) * PP:.3f} pp")
w = me.to_numpy(); d = full["D_res"].to_numpy(); y = full["Y_res"].to_numpy()
log(f"  value-weighted orthogonal moment {np.sum(w * d * y) / np.sum(w * d * d) * PP:.3f} pp")
log.save(RESULTS / "pruefung_v2b.txt")

log("\n5  BETA AND THIN TRADING (smaller half)")
pan = pd.read_parquet(PROCESSED_ := RESULTS.parent / "data" / "processed" / "panel_final_v2.parquet",
                      columns=["permno", "rdq", "ZEROTRADE", "zero_trades_126d"])
pan["rdq"] = pd.to_datetime(pan["rdq"]); small["rdq"] = pd.to_datetime(small["rdq"])
sm_ = small.merge(pan, on=["permno", "rdq"], how="left")
for c in ["ZEROTRADE", "zero_trades_126d"]:
    log(f"  Spearman(BETA, {c}) {sm_[['BETA', c]].corr(method='spearman').iloc[0, 1]:+.2f} (non-missing {sm_[c].notna().mean():.2f})")
log(f"  Spearman(BETA, ILLIQ) {sm_[['BETA', 'ILLIQ']].corr(method='spearman').iloc[0, 1]:+.2f}, (BETA, DOLVOL) {sm_[['BETA', 'DOLVOL']].corr(method='spearman').iloc[0, 1]:+.2f}")
sub = sm_.dropna(subset=["zero_trades_126d"]).reset_index(drop=True)
feats = ["SIZE", "DOLVOL", "ILLIQ", "TURNOVER", "BETA"]
Z = scale_features(sub, feats); Z["ZT"] = sub["zero_trades_126d"]; Z = (Z - Z.mean()) / Z.std(ddof=0)
d = sub["D_res"].to_numpy(float)
for cols in (feats, feats + ["ZT"]):
    p, se, cov = ols_all(sub["Y_res"], np.column_stack([d] + [d * Z[c].to_numpy() for c in cols]), sub)
    log("  " + ", ".join(f"{n} {p[i] * PP:+.3f}({p[i] / se['quarter'][i]:+.1f})" for i, n in enumerate(["ATE"] + cols)))
log.save(RESULTS / "pruefung_v2b.txt")
