"""
Script 32: Where in the sixty-day window does the drift occur? 

Input : data/raw/crsp_daily.parquet, data/processed/panel_final_v2.parquet,
        results/cate_estimates.parquet, results/crsp_exchcd_by_year.parquet (28_time_nyse)
Output: results/day_split_v2.txt, results/day_split_v2.csv,
        results/car_windows_v2.parquet (event-level window returns)
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

from lib_inference import PP, PROCESSED, RESULTS, ROOT, Log, add_clusters, load_estimates, ols_all

RAW = ROOT / "data" / "raw"
WINDOWS = {"CAR_2_5": (2, 5), "CAR_6_61": (6, 61), "CAR_2_61_check": (2, 61)}
CACHE = RESULTS / "car_windows_v2.parquet"
log = Log()


def window_returns():
    """Event-level window sums from CRSP daily data, processed by row group (file sorted by permno)."""
    pan = pd.read_parquet(PROCESSED / "panel_final_v2.parquet", columns=["permno", "rdq", "CAR_2_61"])
    pan["rdq"] = pd.to_datetime(pan["rdq"])
    pan = pan.drop_duplicates(["permno", "rdq"]).reset_index(drop=True)
    ev_perm = pan["permno"].to_numpy("int64")
    ev_day = pan["rdq"].to_numpy("datetime64[ns]")
    out = {k: np.full(len(pan), np.nan) for k in WINDOWS}
    f = pq.ParquetFile(RAW / "crsp_daily.parquet")
    carry = None
    for i in range(f.metadata.num_row_groups + 1):
        if i < f.metadata.num_row_groups:
            t = f.read_row_group(i, columns=["permno", "date", "ret", "mktret"]).to_pandas()
            if carry is not None:
                t = pd.concat([carry, t], ignore_index=True)
            last = t["permno"].iloc[-1]
            carry = t[t["permno"] == last]
            t = t[t["permno"] != last]
        else:
            t = carry
        if t is None or len(t) == 0:
            continue
        perm = t["permno"].to_numpy("int64")
        dates = pd.to_datetime(t["date"]).to_numpy("datetime64[ns]")
        ar = (t["ret"] - t["mktret"]).to_numpy(float)
        ok = ~np.isnan(ar)
        cs = np.concatenate([[0.0], np.cumsum(np.where(ok, ar, 0.0))])
        cn = np.concatenate([[0], np.cumsum(ok)])
        starts = np.flatnonzero(np.r_[True, perm[1:] != perm[:-1]])
        ends = np.r_[starts[1:], len(perm)]
        block = dict(zip(perm[starts], zip(starts, ends)))
        sel = np.flatnonzero(np.isin(ev_perm, perm[starts]))
        for j in sel:
            s0, e0 = block[ev_perm[j]]
            pos = s0 + np.searchsorted(dates[s0:e0], ev_day[j], side="right") - 1
            if pos < s0:
                continue
            for k, (a, b) in WINDOWS.items():
                s, e = max(pos + a, s0), min(pos + b + 1, e0)
                if e > s and cn[e] - cn[s] > 0:
                    out[k][j] = cs[e] - cs[s]
    for k in WINDOWS:
        pan[k] = out[k]
    pan.to_parquet(CACHE, index=False)
    return pan


cw = pd.read_parquet(CACHE) if CACHE.exists() else window_returns()

# Check against the panel: where the panel value is not clipped, the recomputed sum must match
lo, hi = cw["CAR_2_61"].min(), cw["CAR_2_61"].max()
inner = cw["CAR_2_61"].between(lo, hi, inclusive="neither") & cw["CAR_2_61_check"].notna()
match = np.isclose(cw.loc[inner, "CAR_2_61_check"], cw.loc[inner, "CAR_2_61"], atol=1e-9)
log("WHERE IN THE WINDOW DOES THE DRIFT OCCUR? (script 32_day_split)")
log(f"Recomputed CAR[2,61] equals the panel value for {match.mean():.4%} of {inner.sum():,} unclipped announcements")
for k in ["CAR_2_5", "CAR_6_61"]:
    q1, q99 = cw[k].quantile([0.01, 0.99])
    cw[k] = cw[k].clip(q1, q99)
    log(f"  {k}: winsorized at [{q1:+.4f}; {q99:+.4f}], mean {cw[k].mean() * 100:+.3f} percent")

est = load_estimates("cate_estimates.parquet")
est["rdq"] = pd.to_datetime(est["rdq"])
est = est.merge(cw[["permno", "rdq", "CAR_2_5", "CAR_6_61", "CAR_2_61"]], on=["permno", "rdq"], how="left")
est["yr"] = est["rdq"].dt.year
ex = pd.read_parquet(RESULTS / "crsp_exchcd_by_year.parquet")
same = est[["permno", "yr"]].merge(ex, on=["permno", "yr"], how="left")["exchcd"]
prev = est[["permno", "yr"]].assign(yr=est["yr"] - 1).merge(ex, on=["permno", "yr"], how="left")["exchcd"]
est["exchcd"] = same.fillna(prev).to_numpy()
nyse = est[est["exchcd"] == 1].groupby("quarter")["SIZE"].quantile([0.2, 0.5]).unstack()
p20, p50 = est["quarter"].map(nyse[0.2]), est["quarter"].map(nyse[0.5])
est["grp"] = np.where(est["SIZE"] < p20, "micro", np.where(est["SIZE"] < p50, "small", "big"))
log(f"Forest sample {len(est):,} announcements; window returns available for "
    f"{est[['CAR_2_5', 'CAR_6_61']].notna().all(axis=1).mean():.2%}")

PERIODS = [("1974-1989", 1974, 1989), ("1990-2004", 1990, 2004), ("2005-2015", 2005, 2015),
           ("2016-2019", 2016, 2019), ("2016-2024", 2016, 2024), ("2020-2024", 2020, 2024),
           ("all years", 1974, 2024)]


def moment(df, col):
    """Window return demeaned within calendar quarter on D_res with an intercept; t clustered by quarter."""
    y = df[col] - df.groupby("quarter")[col].transform("mean")
    p, se, _ = ols_all(y, np.column_stack([np.ones(len(df)), df["D_res"].to_numpy(float)]), df)
    return p[1], p[1] / se["quarter"][1]


rows = []
log("\n1  MOMENT REGRESSION on the forest treatment residuals, pp per SUE_BT decile (t quarter)")
log(f"  {'group':<6}{'period':<11}{'n':>9}{'orthogonal 2-61':>18}{'raw 2-61':>14}{'days 2-5':>14}{'days 6-61':>14}"
    f"{'share 2-5':>11}")
for g in ["micro", "small", "big", "all"]:
    for name, a, b in PERIODS:
        m = est["yr"].between(a, b) & est[["CAR_2_5", "CAR_6_61"]].notna().all(axis=1)
        if g != "all":
            m &= est["grp"] == g
        df = est[m].reset_index(drop=True)
        th_o = (df["D_res"] @ df["Y_res"]) / (df["D_res"] @ df["D_res"])
        r = {c: moment(df, c) for c in ["CAR_2_61", "CAR_2_5", "CAR_6_61"]}
        share = r["CAR_2_5"][0] / (r["CAR_2_5"][0] + r["CAR_6_61"][0])
        rows.append(dict(estimator="moment", group=g, period=name, n=len(df), orthogonal_2_61_pp=th_o * PP,
                         raw_2_61_pp=r["CAR_2_61"][0] * PP, t_raw_2_61=r["CAR_2_61"][1],
                         d2_5_pp=r["CAR_2_5"][0] * PP, t_2_5=r["CAR_2_5"][1],
                         d6_61_pp=r["CAR_6_61"][0] * PP, t_6_61=r["CAR_6_61"][1], share_2_5=share))
        log(f"  {g:<6}{name:<11}{len(df):>9,}{th_o * PP:>+11.3f}       "
            f"{r['CAR_2_61'][0] * PP:>+7.3f} ({r['CAR_2_61'][1]:>4.1f})"
            f"{r['CAR_2_5'][0] * PP:>+7.3f} ({r['CAR_2_5'][1]:>4.1f})"
            f"{r['CAR_6_61'][0] * PP:>+7.3f} ({r['CAR_6_61'][1]:>4.1f}){share:>10.0%}")


def spread(g, col):
    hi, lo = g.loc[g["SUE_BT_decile"] == 10, col], g.loc[g["SUE_BT_decile"] == 1, col]
    return hi.mean() - lo.mean() if len(hi) and len(lo) else np.nan


log("\n2  PORTFOLIO VIEW: quarterly mean of D10 minus D1 (raw SUE_BT deciles), percent over the window,")
log("   mean over quarters with Newey-West t (2 lags)")
for g in ["micro", "small", "big"]:
    for name, a, b in PERIODS:
        m = est["yr"].between(a, b) & (est["grp"] == g) & est[["CAR_2_5", "CAR_6_61"]].notna().all(axis=1)
        df = est[m]
        parts = []
        for col in ["CAR_2_5", "CAR_6_61", "CAR_2_61"]:
            sp = df.groupby("quarter").apply(lambda x: spread(x, col)).dropna()
            rr = sm.OLS(sp.to_numpy(), np.ones(len(sp))).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
            parts.append((col, rr.params[0] * 100, rr.tvalues[0], len(sp)))
            rows.append(dict(estimator="portfolio", group=g, period=name, window=col, spread_pct=rr.params[0] * 100,
                             t_nw=rr.tvalues[0], quarters=len(sp)))
        log(f"  {g:<6}{name:<11}" + " | ".join(f"{c.replace('CAR_', 'days ').replace('_', '-')} {v:+.2f} ({t:.1f})"
                                              for c, v, t, _ in parts) + f" | {parts[0][3]} quarters")
pd.DataFrame(rows).to_csv(RESULTS / "day_split_v2.csv", index=False)
log.save(RESULTS / "day_split_v2.txt")
