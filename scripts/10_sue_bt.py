"""
Script 10: Bernard & Thomas (1989, 1990) standardised SUE as the primary treatment

Input : data/processed/events_compustat.parquet
        data/processed/panel_final.parquet
        data/processed/panel_final_ALPHA_backup.parquet
Output: data/processed/panel_final_neu.parquet
        data/processed/panel_final_neu_ALPHA.parquet
"""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

ROLL_WIN  = 8     # quarters for d_bar and sigma_d
MIN_OBS   = 4     # minimum number of valid preceding seasonal differences

print("Loading events_compustat.parquet (pre-filter quarterly series) ...")
ec = pd.read_parquet(PROCESSED / "events_compustat.parquet",
                     columns=["permno", "datadate", "rdq", "surprise"])
ec["datadate"] = pd.to_datetime(ec["datadate"])
ec["rdq"]      = pd.to_datetime(ec["rdq"])
ec = ec.dropna(subset=["permno", "datadate"]).sort_values(["permno", "datadate"])
ec = ec.reset_index(drop=True)
print(f"  {len(ec):,} quarterly observations, {ec['permno'].nunique():,} firms")

# Preceding 8 quarters, current quarter excluded
prior = ec.groupby("permno")["surprise"].shift(1)
dbar  = prior.groupby(ec["permno"]).rolling(ROLL_WIN, min_periods=MIN_OBS).mean() \
             .reset_index(level=0, drop=True)
sig   = prior.groupby(ec["permno"]).rolling(ROLL_WIN, min_periods=MIN_OBS).std() \
             .reset_index(level=0, drop=True)

ec["SUE_BT"] = np.where(sig > 1e-6, (ec["surprise"] - dbar) / sig, np.nan)
print(f"  SUE_BT valid for {ec['SUE_BT'].notna().sum():,} observations")

def safe_qcut(x: pd.Series) -> pd.Series:
    ranked = x.rank(method="first")
    if ranked.notna().sum() < 10:
        return pd.Series(np.nan, index=x.index)
    try:
        return pd.qcut(ranked, 10, labels=False, duplicates="drop").astype(float) + 1
    except ValueError:
        return pd.Series(np.nan, index=x.index)

merge_keys = ["permno", "rdq"]
sue_bt_map = ec[["permno", "rdq", "SUE_BT"]].drop_duplicates(merge_keys)

def build(in_name: str, out_name: str) -> "pd.DataFrame":
    src = PROCESSED / in_name
    if not src.exists():
        print(f"  ! {in_name} not found, skipped")
        return None
    print(f"\nProcessing {in_name} ...")
    p = pd.read_parquet(src)
    p["rdq"] = pd.to_datetime(p["rdq"])
    n0 = len(p)
    p = p.merge(sue_bt_map, on=merge_keys, how="left")
    assert len(p) == n0, "Merge changed the number of rows!"
    p["quarter"] = p["rdq"].dt.to_period("Q")
    p["SUE_BT_decile"] = p.groupby("quarter")["SUE_BT"].transform(safe_qcut)
    p = p.drop(columns=["quarter"])
    out = PROCESSED / out_name
    p.to_parquet(out, index=False)
    print(f"  SUE_BT valid {p['SUE_BT'].notna().sum():,}/{n0:,} "
          f"({p['SUE_BT'].notna().mean()*100:.1f}%)  -> {out_name}")
    return p

panel       = build("panel_final.parquet",              "panel_final_neu.parquet")
panel_alpha = build("panel_final_ALPHA_backup.parquet", "panel_final_neu_ALPHA.parquet")

# Diagnostics
sub = panel.dropna(subset=["SUE", "SUE_BT"])
ra, rb = sub["SUE"].rank(), sub["SUE_BT"].rank()
print(f"\nDiagnostics:")
print(f"   - Spearman(SUE_price, SUE_BT) = {np.corrcoef(ra, rb)[0,1]:.3f}")
both = panel.dropna(subset=["SUE_decile", "SUE_BT_decile"])
print(f"   - same decile price vs B&T: {(both['SUE_decile']==both['SUE_BT_decile']).mean()*100:.1f}%"
      f"  (n={len(both):,})")
print(f"   - N primary (SUE_BT_decile): {panel['SUE_BT_decile'].notna().sum():,}")
print(f"   - N robust  (SUE_decile)   : {panel['SUE_decile'].notna().sum():,}")
