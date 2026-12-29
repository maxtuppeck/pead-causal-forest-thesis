"""
Script 11: EAR, the earnings announcement return of Brandt, Kishore, Santa-Clara
           & Venkatachalam (2008), as a market-based robustness treatment

Input : data/raw/crsp_daily.parquet
        data/raw/contrib_gf.parquet
        data/processed/panel_final_neu.parquet
Output: data/processed/panel_final_neu.parquet
"""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

N_SIZE_BKT = 5
N_BM_BKT   = 5
EAR_WIN    = (-1, 1)   # trading days relative to rdq

print("1) Building monthly size x BM buckets ...")
gf = pd.read_parquet(RAW / "contrib_gf.parquet", columns=["permno", "eom", "SIZE", "BM"])
gf["eom"] = pd.to_datetime(gf["eom"])
gf = gf.dropna(subset=["permno", "eom", "SIZE", "BM"])

# NYSE breakpoints
crsp_meta = pd.read_parquet(RAW / "crsp_daily.parquet", columns=["permno", "date", "exchcd"])
crsp_meta["date"] = pd.to_datetime(crsp_meta["date"])
crsp_meta["eom"]  = crsp_meta["date"] + pd.offsets.MonthEnd(0)
exch = (crsp_meta.sort_values("date")
                 .groupby(["permno", "eom"])["exchcd"].last().reset_index())
gf = gf.merge(exch, on=["permno", "eom"], how="left")

def assign_buckets(g):
    nyse = g[g["exchcd"] == 1]
    src_size = nyse["SIZE"] if len(nyse) >= 10 else g["SIZE"]
    src_bm   = nyse["BM"]   if len(nyse) >= 10 else g["BM"]
    s_bp = np.quantile(src_size, np.linspace(0, 1, N_SIZE_BKT + 1)[1:-1])
    b_bp = np.quantile(src_bm,   np.linspace(0, 1, N_BM_BKT   + 1)[1:-1])
    g = g.copy()
    g["size_bkt"] = np.digitize(g["SIZE"], s_bp)
    g["bm_bkt"]   = np.digitize(g["BM"],   b_bp)
    return g

gf = gf.groupby("eom", group_keys=False).apply(assign_buckets)
gf["bucket"] = gf["size_bkt"].astype(int) * 10 + gf["bm_bkt"].astype(int)
# Bucket of the previous month (no look-ahead)
gf["eom_apply"] = gf["eom"] + pd.offsets.MonthEnd(1)
bucket_map = gf[["permno", "eom_apply", "bucket"]].rename(columns={"eom_apply": "eom"})
print(f"   {len(bucket_map):,} firm-month bucket assignments")

print("2) Loading crsp_daily and computing daily VW bucket returns ...")
crsp = pd.read_parquet(RAW / "crsp_daily.parquet",
                       columns=["permno", "date", "ret", "prc", "shrout"])
crsp["date"] = pd.to_datetime(crsp["date"])
crsp = crsp.dropna(subset=["ret"])
crsp["eom"]    = crsp["date"] + pd.offsets.MonthEnd(0)
crsp["mktcap"] = (crsp["prc"].abs() * crsp["shrout"]).replace(0, np.nan)
crsp = crsp.merge(bucket_map, on=["permno", "eom"], how="left")

# Value-weighted with same-day market cap (proxy for the previous day)
bk = crsp.dropna(subset=["bucket", "mktcap"]).copy()
bk["w_ret"] = bk["ret"] * bk["mktcap"]
grp = bk.groupby(["date", "bucket"])
bucket_ret = (grp["w_ret"].sum() / grp["mktcap"].sum()).rename("bret").reset_index()
print(f"   {len(bucket_ret):,} daily bucket returns")

print("3) Characteristic-adjusted daily returns ...")
crsp = crsp.merge(bucket_ret, on=["date", "bucket"], how="left")
crsp["abn"] = crsp["ret"] - crsp["bret"]
crsp = crsp.dropna(subset=["abn"]).sort_values(["permno", "date"]).reset_index(drop=True)
crsp["tindex"] = crsp.groupby("permno").cumcount()

print("4) Computing EAR per announcement (rdq) ...")
panel = pd.read_parquet(PROCESSED / "panel_final_neu.parquet")
panel["rdq"]    = pd.to_datetime(panel["rdq"])
panel["permno"] = panel["permno"].astype("int64")
ev = panel[["permno", "rdq"]].drop_duplicates().copy()

crsp["permno"] = crsp["permno"].astype("int64")
lookup = crsp[["permno", "date", "tindex", "abn"]]
# Day 0: first trading day on or after rdq
ev = ev.sort_values("rdq")
day0 = pd.merge_asof(ev, lookup[["permno", "date", "tindex"]].sort_values("date"),
                     by="permno", left_on="rdq", right_on="date",
                     direction="forward")
day0 = day0.rename(columns={"tindex": "t0"}).dropna(subset=["t0"])
day0["t0"] = day0["t0"].astype(int)

parts = []
for k in range(EAR_WIN[0], EAR_WIN[1] + 1):
    tmp = day0[["permno", "rdq", "t0"]].copy()
    tmp["tindex"] = tmp["t0"] + k
    parts.append(tmp)
win = pd.concat(parts).merge(lookup[["permno", "tindex", "abn"]],
                             on=["permno", "tindex"], how="left")
ear = (win.groupby(["permno", "rdq"])["abn"]
          .agg(lambda s: s.sum(min_count=1)).rename("EAR").reset_index())
print(f"   EAR computed for {ear['EAR'].notna().sum():,} events")

panel = panel.merge(ear, on=["permno", "rdq"], how="left")

def safe_qcut(x):
    r = x.rank(method="first")
    if r.notna().sum() < 10:
        return pd.Series(np.nan, index=x.index)
    try:
        return pd.qcut(r, 10, labels=False, duplicates="drop").astype(float) + 1
    except ValueError:
        return pd.Series(np.nan, index=x.index)

panel["quarter"] = panel["rdq"].dt.to_period("Q")
panel["EAR_decile"] = panel.groupby("quarter")["EAR"].transform(safe_qcut)
panel = panel.drop(columns=["quarter"])

out = PROCESSED / "panel_final_neu.parquet"
panel.to_parquet(out, index=False)
print(f"\n   -> EAR + EAR_decile added to {out}")
print(f"      EAR valid: {panel['EAR'].notna().sum():,} / {len(panel):,}")
chk = panel.dropna(subset=["EAR", "SUE_decile"])
print("   Mean EAR by SUE decile (should increase):")
print(chk.groupby("SUE_decile")["EAR"].mean().round(4).to_string())
