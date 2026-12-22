"""
Script 08: Fix three remaining variables

Issues fixed:
  1. DIVI / DIVO  - All-zero in panel_final (merge failure in Script 05).
                    Correct values exist in green_remaining.parquet.
                    Fix: direct patch from green_remaining.

  2. STDACC        - Standard deviation of *raw* WC accruals (in $ millions).
                    Paper definition: std dev of (WC_accruals / avg_total_assets)
                    over 16 quarters (Sloan 1996 / Green et al. 2017).
                    Fix: recompute from compustat_quarterly, scaled by avg_AT.

  3. BM_IA         - Values ~1,000x too small due to spurious *1e3 in mkt_eq
                    denominator in Script 04 (compute_compustat_vars).
                    Industry-adjustment preserves relative ordering, but
                    absolute scale is wrong.
                    Fix: multiply BM_IA by 1,000.

"""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def fix_divi_divo(panel: pd.DataFrame) -> pd.DataFrame:
    """Take DIVI and DIVO from green_remaining."""
    print("[1/3] DIVI / DIVO: patching from green_remaining ...")

    green = pd.read_parquet(
        PROCESSED / "green_remaining.parquet",
        columns=["permno", "rdq", "DIVI", "DIVO"]
    )
    green["permno"] = green["permno"].astype("int64")
    green["rdq"]    = pd.to_datetime(green["rdq"])
    panel["permno"] = panel["permno"].astype("int64")

    n_before = len(green)
    green = green.sort_values(["permno", "rdq"]).drop_duplicates(
        subset=["permno", "rdq"], keep="last"
    )
    if len(green) < n_before:
        print(f"  Deduplicated green_remaining: {n_before:,} -> {len(green):,} rows")

    panel = panel.drop(columns=["DIVI", "DIVO"], errors="ignore")

    before = len(panel)
    panel = panel.merge(green, on=["permno", "rdq"], how="left")
    assert len(panel) == before, \
        f"Row count changed: {before} -> {len(panel)}. Check for remaining duplicates."

    divi_pct = panel["DIVI"].notna().mean() * 100
    divi_1   = panel["DIVI"].fillna(0).sum()
    divo_1   = panel["DIVO"].fillna(0).sum()
    print(f"  DIVI coverage: {divi_pct:.1f}% | #1s: {divi_1:.0f}  "
          f"(expected ~6k initiation events)")
    print(f"  DIVO coverage: {divi_pct:.1f}% | #1s: {divo_1:.0f}  "
          f"(expected ~3k omission events)")
    return panel


def fix_stdacc(panel: pd.DataFrame) -> pd.DataFrame:
    """Standard deviation of working-capital accruals over average assets, 16 quarters."""
    print("[2/3] STDACC: recomputing as std(WC_accruals / avg_AT) over 16 Qs ...")

    comp = pd.read_parquet(
        RAW / "compustat_quarterly.parquet",
        columns=["gvkey", "datadate", "actq", "lctq", "cheq",
                 "dlcq", "dpq", "atq"]
    )
    lnk  = pd.read_parquet(RAW / "link_table.parquet")

    comp["datadate"] = pd.to_datetime(comp["datadate"])
    lnk["linkdt"]    = pd.to_datetime(lnk["linkdt"])
    lnk["linkenddt"] = pd.to_datetime(lnk["linkenddt"])

    comp = comp.merge(lnk[["gvkey", "permno", "linkdt", "linkenddt"]],
                      on="gvkey", how="inner")
    comp = comp[
        (comp["datadate"] >= comp["linkdt"]) &
        (comp["datadate"] <= comp["linkenddt"])
    ].drop(columns=["linkdt", "linkenddt"])

    comp = comp.sort_values(["permno", "datadate"]).reset_index(drop=True)

    g = comp.groupby("permno")

    def lag1(s):
        return g[s].transform(lambda x: x.shift(1))

    comp["dact"] = comp["actq"].fillna(0) - lag1("actq").fillna(0)
    comp["dche"] = comp["cheq"].fillna(0) - lag1("cheq").fillna(0)
    comp["dlct"] = comp["lctq"].fillna(0) - lag1("lctq").fillna(0)
    comp["ddlc"] = comp["dlcq"].fillna(0) - lag1("dlcq").fillna(0)

    comp["wc_acc"] = (
        (comp["dact"] - comp["dche"])
        - (comp["dlct"] - comp["ddlc"])
        - comp["dpq"].fillna(0)
    )

    comp["atq_lag1"]  = lag1("atq")
    comp["avg_at"]    = (comp["atq"].fillna(0) + comp["atq_lag1"].fillna(0)) / 2
    comp["wc_scaled"] = np.where(
        comp["avg_at"].abs() > 0.1,
        comp["wc_acc"] / comp["avg_at"],
        np.nan
    )

    comp["STDACC_new"] = (
        comp.groupby("permno")["wc_scaled"]
        .transform(lambda x: x.rolling(16, min_periods=8).std())
    )

    # Match each rdq to the latest preceding datadate (max. 180 days)
    panel_ev = panel[["permno", "rdq"]].copy()
    panel_ev["permno"] = panel_ev["permno"].astype("int64")

    comp_for_merge = (
        comp[["permno", "datadate", "STDACC_new"]]
        .dropna(subset=["STDACC_new"])
        .drop_duplicates(subset=["permno", "datadate"], keep="last")
        .sort_values("datadate")
        .reset_index(drop=True)
    )
    panel_ev = panel_ev.sort_values("rdq").reset_index(drop=True)

    merged = pd.merge_asof(
        panel_ev,
        comp_for_merge,
        left_on="rdq",
        right_on="datadate",
        by="permno",
        direction="backward",
        allow_exact_matches=True,
        tolerance=pd.Timedelta(days=180)
    )

    s = merged["STDACC_new"].dropna()
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    merged["STDACC_new"] = merged["STDACC_new"].clip(lo, hi)

    panel = panel.drop(columns=["STDACC"], errors="ignore")
    panel = panel.merge(
        merged[["permno", "rdq", "STDACC_new"]].rename(columns={"STDACC_new": "STDACC"}),
        on=["permno", "rdq"],
        how="left"
    )

    cov = panel["STDACC"].notna().mean() * 100
    print(f"  Coverage: {cov:.1f}%")
    print(f"  Mean={panel['STDACC'].mean():.6f}, "
          f"Std={panel['STDACC'].std():.6f}, "
          f"P99={panel['STDACC'].quantile(0.99):.6f}")
    print(f"  (Previously: mean~103.76 raw $M, now scaled by avg_AT -> ~0.01 range)")
    return panel


def fix_bm_ia(panel: pd.DataFrame) -> pd.DataFrame:
    """Correct the scale of BM_IA (factor 1,000)."""
    print("[3/3] BM_IA: correcting 1,000x scaling error ...")

    before_mean = panel["BM_IA"].mean()
    before_std  = panel["BM_IA"].std()

    panel["BM_IA"] = panel["BM_IA"] * 1000

    lo = panel["BM_IA"].quantile(0.01)
    hi = panel["BM_IA"].quantile(0.99)
    panel["BM_IA"] = panel["BM_IA"].clip(lo, hi)

    after_mean = panel["BM_IA"].mean()
    after_std  = panel["BM_IA"].std()
    cov = panel["BM_IA"].notna().mean() * 100

    print(f"  Before: mean={before_mean:.6f}, std={before_std:.6f}")
    print(f"  After:  mean={after_mean:.4f},  std={after_std:.4f} "
          f"  (expect ~0 mean, std ~ BM std ~ 0.6 after ind. adj.)")
    print(f"  Coverage: {cov:.1f}%")
    return panel


def main():
    print("Script 08: Final QA fixes (DIVI/DIVO, STDACC, BM_IA)")

    print("\nLoading panel_final.parquet ...")
    panel = pd.read_parquet(PROCESSED / "panel_final.parquet")
    panel["rdq"] = pd.to_datetime(panel["rdq"])
    print(f"  Shape: {panel.shape}")

    panel = fix_divi_divo(panel)
    panel = fix_stdacc(panel)
    panel = fix_bm_ia(panel)

    print("\nSaving updated panel_final.parquet ...")
    panel.to_parquet(PROCESSED / "panel_final.parquet", index=False)

    csv_path = PROCESSED / "panel_final.csv"
    if csv_path.exists():
        panel.to_csv(csv_path, index=False)

    print(f"  Done. Shape: {panel.shape}")

    print("\nSummary")
    checks = {
        "DIVI"  : (panel["DIVI"].fillna(0).sum(),    "initiation events (expected ~4k)"),
        "DIVO"  : (panel["DIVO"].fillna(0).sum(),    "omission events (expected ~2k)"),
        "STDACC": (panel["STDACC"].mean(),            "mean (expected ~0.02, scaled)"),
        "BM_IA" : (panel["BM_IA"].mean(),             "mean (expected ~0, ind-adj)"),
    }
    for var, (val, desc) in checks.items():
        print(f"  {var:<8} {val:>12.4f}  <- {desc}")


if __name__ == "__main__":
    main()
