"""
Script 18: Best linear projection of the conditional effect

Input : results/cate_estimates.parquet, cate_estimates_pre.parquet,
        cate_estimates_post.parquet, marketmodel_cf/cate_estimates.parquet
Output: results/cate_blp_v2.csv, results/cate_blp_v2.txt
"""
import numpy as np
import pandas as pd

from lib_inference import (RESULTS, FEATURES, CLUSTERS, Log, blp, holm, load_estimates, stars)

SAMPLES = {"full": "cate_estimates.parquet",
           "pre": "cate_estimates_pre.parquet",
           "post": "cate_estimates_post.parquet",
           "market_model": "marketmodel_cf/cate_estimates.parquet"}

log = Log()
tables = []
for name, file in SAMPLES.items():
    if not (RESULTS / file).exists():
        log(f"{name}: {file} not found, skipped")
        continue
    df = load_estimates(file)
    t = blp(df)
    feat = t["variable"].isin(FEATURES)
    for k in CLUSTERS:
        t.loc[feat, f"p_holm_{k}"] = holm(t.loc[feat, f"p_{k}"])
    t.insert(0, "sample", name)
    t["n"], t["firms"], t["quarters"] = len(df), df["permno"].nunique(), df["quarter"].nunique()
    tables.append(t)

    log(f"\n{name}: n = {len(df):,} | firms = {df['permno'].nunique():,} | quarters = {df['quarter'].nunique()}")
    log(f"{'variable':<9}{'coef (pp)':>11}{'t firm':>8}{'t qtr':>8}{'t 2way':>8}{'t half':>8}{'t year':>8}"
        f"{'Holm p (2way)':>15}")
    for _, r in t.iterrows():
        hp = r.get("p_holm_twoway", np.nan)
        log(f"{r['variable']:<9}{r['coef'] * 100:>+11.4f}{r['t_firm']:>8.2f}{r['t_quarter']:>8.2f}"
            f"{r['t_twoway']:>8.2f}{stars(r['p_twoway']):<3}{r['t_halfyear']:>5.2f}{r['t_year']:>8.2f}"
            f"{'' if np.isnan(hp) else f'{hp:15.4f}'}")

pd.concat(tables, ignore_index=True).to_csv(RESULTS / "cate_blp_v2.csv", index=False)
log.save(RESULTS / "cate_blp_v2.txt")
print(f"\n-> {RESULTS / 'cate_blp_v2.csv'}")
