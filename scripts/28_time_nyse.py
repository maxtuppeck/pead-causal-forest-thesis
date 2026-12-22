"""
Script 28: The drift over time by NYSE size groups

Input : results/cate_estimates.parquet, data/raw/crsp_daily.parquet (one pass, cached)
Output: results/time_nyse_v2.txt, results/time_nyse_v2.csv; cache files
        results/crsp_exchcd_by_year.parquet and results/crsp_last_date.parquet
        (the last CRSP date per firm is used by 29_diagnostics for the delisting proxy)
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lib_inference import PP, RESULTS, ROOT, Log, group_effects, load_estimates, ols_all

CRSP = ROOT / "data" / "raw" / "crsp_daily.parquet"
EXCH = RESULTS / "crsp_exchcd_by_year.parquet"
LAST = RESULTS / "crsp_last_date.parquet"
PERIODS = [(1974, 1989), (1990, 2004), (2005, 2019), (2020, 2024)]
GROUPS = {1: "micro", 2: "small", 3: "big"}


def crsp_pass():
    """Last exchange code per firm and calendar year, and the last CRSP date per firm."""
    f = pq.ParquetFile(CRSP)
    ex, last = [], []
    for i in range(f.metadata.num_row_groups):
        dd = f.read_row_group(i, columns=["permno", "date", "exchcd"]).to_pandas()
        dd["date"] = pd.to_datetime(dd["date"])
        dd["yr"] = dd["date"].dt.year
        ex.append(dd.dropna(subset=["exchcd"]).sort_values("date").groupby(["permno", "yr"]).tail(1))
        last.append(dd.groupby("permno")["date"].max())
    ex = pd.concat(ex).sort_values("date").groupby(["permno", "yr"]).tail(1)
    ex[["permno", "yr", "exchcd"]].reset_index(drop=True).to_parquet(EXCH, index=False)
    pd.concat(last).groupby(level=0).max().rename("last_date").reset_index().to_parquet(LAST, index=False)


if not (EXCH.exists() and LAST.exists()):
    crsp_pass()

log = Log()
est = load_estimates("cate_estimates.parquet")
est["yr"] = pd.to_datetime(est["rdq"]).dt.year
ex = pd.read_parquet(EXCH)
same = est[["permno", "yr"]].merge(ex, on=["permno", "yr"], how="left")["exchcd"]
prev = est[["permno", "yr"]].assign(yr=est["yr"] - 1).merge(ex, on=["permno", "yr"], how="left")["exchcd"]
est["exchcd"] = same.fillna(prev).to_numpy()

nyse = est[est["exchcd"] == 1].groupby("quarter")["SIZE"].quantile([0.2, 0.5]).unstack()
p20, p50 = est["quarter"].map(nyse[0.2]), est["quarter"].map(nyse[0.5])
grp = np.where(est["SIZE"] < p20, 1, np.where(est["SIZE"] < p50, 2, 3))
per = np.select([est["yr"].between(a, b) for a, b in PERIODS], [f"{a}-{b}" for a, b in PERIODS], "other")

log("DRIFT BY NYSE SIZE GROUP AND PERIOD (script 28_time_nyse)")
log(f"n = {len(est):,}; exchange code found for {est['exchcd'].notna().mean():.1%} of the announcements, "
    f"NYSE {np.mean(est['exchcd'] == 1):.1%}; quarters without NYSE breakpoints: {nyse.isna().any(axis=1).sum()}")
log("Groups per calendar quarter: micro < NYSE p20 <= small < NYSE p50 <= big")
log("Effect in pp per SUE_BT decile (SE quarter / SE two-way); micro - big with t (quarter, two-way)")
log("")
rows = []
for name, mask in [("all years", np.ones(len(est), bool))] + [(f"{a}-{b}", per == f"{a}-{b}") for a, b in PERIODS]:
    sub = est[mask].reset_index(drop=True)
    g_sub = grp[mask]
    levels, g, se, con = group_effects(sub, g_sub)
    shares = pd.Series(g_sub).value_counts(normalize=True).sort_index()
    parts = []
    for i, lev in enumerate(levels):
        rows.append(dict(period=name, group=GROUPS[lev], n=int((g_sub == lev).sum()), share=shares[lev],
                         effect_pp=g[i] * PP, se_quarter_pp=se["quarter"][i] * PP, se_twoway_pp=se["twoway"][i] * PP))
        parts.append(f"{GROUPS[lev]} {g[i] * PP:.2f} ({se['quarter'][i] * PP:.2f}/{se['twoway'][i] * PP:.2f})")
    rows.append(dict(period=name, group="micro - big", n=len(sub), share=np.nan, effect_pp=con["diff"] * PP,
                     se_quarter_pp=con["se_quarter"] * PP, se_twoway_pp=con["se_twoway"] * PP))
    log(f"  {name:<10} " + " | ".join(parts) +
        f" | micro - big {con['diff'] * PP:+.2f} (t {con['t_quarter']:.1f} / {con['t_twoway']:.1f})"
        f" | shares {', '.join(f'{s:.0%}' for s in shares)}")
pd.DataFrame(rows).to_csv(RESULTS / "time_nyse_v2.csv", index=False)

log("")
log("Changes between periods (one regression with group x period effects), pp (t quarter / firm / two-way)")
keep = per != "other"
sub = est[keep].reset_index(drop=True)
pk, gk = per[keep], grp[keep]
cells = [(f"{a}-{b}", lev) for a, b in PERIODS for lev in GROUPS]
d = sub["D_res"].to_numpy(float)
X = np.column_stack([d * ((pk == p) & (gk == lev)) for p, lev in cells])
params, _, cov = ols_all(sub["Y_res"], X, sub)
idx = {c: i for i, c in enumerate(cells)}


def contrast(weights, label):
    c = np.zeros(len(cells))
    for cell, w in weights.items():
        c[idx[cell]] += w
    est_ = c @ params
    ts = [est_ / np.sqrt(c @ cov[k] @ c) for k in ("quarter", "firm", "twoway")]
    log(f"  {label:<44} {est_ * PP:+.3f} (t {ts[0]:.1f} / {ts[1]:.1f} / {ts[2]:.1f})")


first, third = "1974-1989", "2005-2019"
for lev, name in GROUPS.items():
    contrast({(third, lev): 1, (first, lev): -1}, f"{name}: {third} minus {first}")
contrast({(third, 1): 1, (third, 3): -1, (first, 1): -1, (first, 3): 1}, f"micro - big: {third} minus {first}")
contrast({("2020-2024", 1): 1, ("2020-2024", 3): -1, (third, 1): -1, (third, 3): 1},
         f"micro - big: 2020-2024 minus {third}")
log.save(RESULTS / "time_nyse_v2.txt")
