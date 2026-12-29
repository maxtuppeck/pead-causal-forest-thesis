"""
Script 09: Recompute CAR as market-adjusted returns (alpha fix)

Result: panel_final.parquet is overwritten with the market-adjusted CAR, and
the original is kept as panel_final_ALPHA_backup.parquet.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT       = Path(__file__).resolve().parents[1]
RAW        = ROOT / "data" / "raw"
PROCESSED  = ROOT / "data" / "processed"

PANEL_PATH  = PROCESSED / "panel_final.parquet"
BACKUP_PATH = PROCESSED / "panel_final_ALPHA_backup.parquet"
EVENTLVL    = PROCESSED / "car_market_adjusted_eventlevel.parquet"

# Same as in scripts 04 / 05
CAR_WINDOWS = [10, 30, 61, 90]
WINSOR_PCT  = 0.01


def main():
    print(f"ROOT: {ROOT}")
    assert PANEL_PATH.exists(), f"Panel not found: {PANEL_PATH} (adjust ROOT)"

    print("Loading CRSP daily (permno, date, ret, mktret) ...")
    crsp = pd.read_parquet(RAW / "crsp_daily.parquet",
                           columns=["permno", "date", "ret", "mktret"])
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp = crsp.sort_values(["permno", "date"]).reset_index(drop=True)
    print(f"  CRSP: {len(crsp):,} rows, {crsp['permno'].nunique():,} permnos")

    if BACKUP_PATH.exists():
        print(f"  Base = backup (original) {BACKUP_PATH.name}")
        panel = pd.read_parquet(BACKUP_PATH)
    else:
        panel = pd.read_parquet(PANEL_PATH)
        panel.to_parquet(BACKUP_PATH, index=False)
        print(f"  Backup saved as {BACKUP_PATH.name}")
    panel = panel.drop(columns=[c for c in panel.columns if c.endswith("_mm")], errors="ignore")
    events = panel[["permno", "rdq"]].copy()
    events["rdq"] = pd.to_datetime(events["rdq"])
    print(f"  Events: {len(events):,}")

    perm_data = {}
    for permno, grp in crsp.groupby("permno"):
        perm_data[permno] = {
            "dates": grp["date"].values.astype("datetime64[ns]"),
            "ret":   grp["ret"].values.astype(float),
            "mkt":   grp["mktret"].values.astype(float),
        }
    del crsp
    print("  Index built")

    print("Computing market-adjusted CAR[2,H], EARET, RUNUP ...")
    out = []
    n = len(events)
    t0 = time.time()
    for i, (_, ev) in enumerate(events.iterrows()):
        if i % 50000 == 0:
            print(f"  Event {i:>7,}/{n:,}  ({time.time()-t0:.0f}s)")
        permno = int(ev["permno"]); tau = ev["rdq"]
        tau_np = np.datetime64(pd.Timestamp(tau), "ns")
        row = {"permno": permno, "rdq": tau}
        d = perm_data.get(permno)
        if d is None:
            out.append(row); continue
        dates = d["dates"]
        tau_pos = np.searchsorted(dates, tau_np, side="right") - 1
        if tau_pos < 0:
            out.append(row); continue
        r = d["ret"]; m = d["mkt"]; L = len(dates)

        def sl(a, b):
            s = max(tau_pos + a, 0); e = min(tau_pos + b + 1, L)
            return slice(s, e)

        def car(a, b):  # ar = r - m, no alpha or beta
            ar = r[sl(a, b)] - m[sl(a, b)]
            ar = ar[~np.isnan(ar)]
            return float(ar.sum()) if ar.size else np.nan

        for H in CAR_WINDOWS:
            row[f"CAR_2_{H}"] = car(2, H)
        row["EARET"] = car(-1, 0)
        row["RUNUP"] = car(-30, -1)
        out.append(row)

    car_df = pd.DataFrame(out)
    car_df.to_parquet(EVENTLVL, index=False)
    print(f"  Event-level data saved as {EVENTLVL.name}")

    NEW_COLS = [f"CAR_2_{H}" for H in CAR_WINDOWS] + ["EARET", "RUNUP"]
    for c in NEW_COLS:
        lo, hi = car_df[c].quantile([WINSOR_PCT, 1 - WINSOR_PCT])
        car_df[c] = car_df[c].clip(lo, hi)
    print("  Winsorised:", NEW_COLS)

    # Raw PEAD by SUE decile
    chk = car_df.merge(panel[["permno", "rdq", "SUE_decile"]],
                       on=["permno", "rdq"], how="left")
    g = chk.groupby("SUE_decile")["CAR_2_61"].mean() * 100
    print("\nRaw mean CAR[2,61] (%) by SUE decile, market-adjusted:")
    print(g.round(3).to_string())
    spread = g.iloc[-1] - g.iloc[0]
    corr = chk[["SUE_decile", "CAR_2_61"]].corr().iloc[0, 1]
    print(f"\n  D10 - D1 spread: {spread:+.3f} pp   (positive under PEAD)")
    print(f"  corr(SUE_decile, CAR_2_61): {corr:+.4f}")
    print("  PEAD sign plausible" if spread > 0 else "  Sign still negative, please check!")

    patched = panel.copy()
    merge_new = car_df[["permno", "rdq"] + NEW_COLS].rename(
        columns={c: f"{c}_MKTADJ" for c in NEW_COLS})
    patched = patched.merge(merge_new, on=["permno", "rdq"], how="left")
    for c in NEW_COLS:
        patched[c] = patched[f"{c}_MKTADJ"]
        patched = patched.drop(columns=[f"{c}_MKTADJ"])

    before = len(patched)
    patched = patched.dropna(subset=["CAR_2_61"]).reset_index(drop=True)
    print(f"  Rows: {before:,} -> {len(patched):,} (NaN CAR removed)")
    print(f"  Columns: {patched.shape[1]} (original schema, no _mm)")

    patched.to_parquet(PANEL_PATH, index=False)
    print(f"  panel_final.parquet overwritten (market-adjusted CAR).")
    print(f"  Original (market-model CAR) can be restored from {BACKUP_PATH.name} at any time.")
    print("\nDONE. Next steps:")
    print("  1) delete results/checkpoints/")
    print("  2) re-run scripts 10 to 13 and notebooks 14 to 17")


if __name__ == "__main__":
    main()
