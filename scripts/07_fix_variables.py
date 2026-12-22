"""
Script 07: Fix variable definitions in panel_final.parquet

Variables fixed:
1.  ABSACC   - take absolute value  (was signed total accruals / AT)
2.  ACC      - Sloan (1996) balance-sheet accruals / avg_AT
               (was identical to PCTACC; both used oaccruals_ni)
3.  PCTACC   - Hafzalla et al. (2011) total accruals / |NI|
               (was identical to ACC)
4.  RD       - indicator 1 if XRD > 0  (was 1 if XRD increased yoy)
5.  CASHPR   - (ME + DLTT - AT) / CHE  (was (ME - BVE) / CHE)
6.  IDIOVOL  - ivol_ff3_21d (FF3 residuals)  (was CAPM residuals)
7.  GRCAPX   - 2-year TTM-CAPX growth  (was 1-year from OAP capx_gr1)
8.  DEPR     - dpq / ppentq  (was dpq / atq due to missing ppentq)
9.  BETASQ   - BETA^2 using corrected BETA from Script 06

Inputs:
  data/raw/compustat_quarterly.parquet
  data/raw/link_table.parquet
  data/processed/panel_final.parquet

Output:
  data/processed/panel_final.parquet   (updated in-place)
  data/processed/variables_fixed_summary.csv   (before/after stats)
"""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def sdiv(num, denom, floor: float = 1e-6) -> np.ndarray:
    """Division with NaN where |denom| < floor."""
    num   = np.asarray(num,   dtype=float)
    denom = np.asarray(denom, dtype=float)
    return np.where(np.abs(denom) > floor, num / denom, np.nan)


def describe(s: pd.Series, label: str) -> dict:
    """Summary statistics for the before/after comparison."""
    s = s.dropna()
    return {
        "variable": label,
        "n":        len(s),
        "mean":     s.mean(),
        "std":      s.std(),
        "p1":       s.quantile(0.01),
        "p25":      s.quantile(0.25),
        "p50":      s.median(),
        "p75":      s.quantile(0.75),
        "p99":      s.quantile(0.99),
        "n_neg":    (s < 0).sum(),
    }


def build_compustat_fixes(comp_path: Path, lnk_path: Path) -> pd.DataFrame:
    """Recompute ACC, PCTACC, RD, CASHPR, GRCAPX and DEPR from Compustat."""
    print("Loading Compustat quarterly ...")
    comp = pd.read_parquet(comp_path)
    comp["datadate"] = pd.to_datetime(comp["datadate"])
    comp["rdq"]      = pd.to_datetime(comp["rdq"])

    lnk = pd.read_parquet(lnk_path)
    lnk["linkdt"]    = pd.to_datetime(lnk["linkdt"])
    lnk["linkenddt"] = pd.to_datetime(lnk["linkenddt"])

    for col in comp.select_dtypes(include=["Int8","Int16","Int32","Int64",
                                            "Float32","Float64"]).columns:
        comp[col] = comp[col].astype("float64")

    comp = comp.merge(lnk[["gvkey","permno","linkdt","linkenddt"]],
                      on="gvkey", how="inner")
    comp = comp[
        (comp["datadate"] >= comp["linkdt"]) &
        (comp["datadate"] <= comp["linkenddt"])
    ].drop(columns=["linkdt","linkenddt"])

    comp = comp.sort_values(["permno","datadate"]).reset_index(drop=True)
    print(f"  {len(comp):,} obs, {comp['permno'].nunique():,} permnos")

    g = comp.groupby("permno")

    print("  Computing ACC (Sloan 1996) ...")
    for col in ["actq","cheq","lctq","dlcq","txpq","atq","dpq"]:
        comp[f"{col}_lag1"] = g[col].shift(1)

    comp["d_act"]  = comp["actq"]  - comp["actq_lag1"]
    comp["d_che"]  = comp["cheq"]  - comp["cheq_lag1"]
    comp["d_lct"]  = comp["lctq"]  - comp["lctq_lag1"]
    comp["d_dlc"]  = comp["dlcq"]  - comp["dlcq_lag1"]
    comp["d_txp"]  = comp["txpq"].fillna(0)  - comp["txpq_lag1"].fillna(0)

    comp["acc_num"] = (
        (comp["d_act"].fillna(0) - comp["d_che"].fillna(0))
        - (comp["d_lct"].fillna(0) - comp["d_dlc"].fillna(0) - comp["d_txp"])
        - comp["dpq"].fillna(0)
    )
    required = ["actq","actq_lag1","lctq","lctq_lag1","dpq","atq","atq_lag1"]
    mask_acc  = comp[required].notna().all(axis=1)

    comp["avg_atq"] = (comp["atq"] + comp["atq_lag1"]) / 2
    comp["ACC_new"] = np.where(
        mask_acc & (comp["avg_atq"].abs() > 0.01),
        comp["acc_num"] / comp["avg_atq"],
        np.nan
    )

    print("  Computing PCTACC (Hafzalla 2011) ...")
    comp["PCTACC_new"] = np.where(
        mask_acc & (comp["ibq"].abs() > 0.001),
        comp["acc_num"] / comp["ibq"].abs(),
        np.nan
    )

    print("  Computing RD (R&D indicator) ...")
    comp["RD_new"] = np.where(
        comp["xrdq"].notna(),
        (comp["xrdq"].fillna(0) > 0).astype(float),
        np.nan
    )

    print("  Computing CASHPR (Desai & Jain 1997) ...")
    comp["me_q"]      = comp["prccq"].abs() * comp["cshoq"]
    comp["CASHPR_new"] = np.where(
        (comp["cheq"].fillna(0) > 0.01) & comp["atq"].notna(),
        (comp["me_q"].fillna(0) + comp["dlttq"].fillna(0) - comp["atq"]) /
        comp["cheq"],
        np.nan
    )

    print("  Computing GRCAPX (2-year TTM CAPEX growth) ...")
    comp["ttm_capx"]      = g["capsq"].transform(
        lambda x: x.rolling(4, min_periods=2).sum()
    )
    comp["ttm_capx_lag8"] = g["ttm_capx"].shift(8)
    comp["GRCAPX_new"] = np.where(
        (comp["ttm_capx_lag8"].abs() > 0.001) & comp["ttm_capx"].notna(),
        comp["ttm_capx"] / comp["ttm_capx_lag8"] - 1,
        np.nan
    )

    if "ppentq" in comp.columns:
        print("  Computing DEPR = dpq / ppentq ...")
        comp["DEPR_new"] = np.where(
            comp["ppentq"].fillna(0) > 0.001,
            comp["dpq"].fillna(0) / comp["ppentq"],
            np.nan
        )
        depr_available = True
    else:
        print("  ppentq not in Compustat data - DEPR unchanged.")
        print("  Re-run Script 02 (ppentq added to wanted list) to fix.")
        comp["DEPR_new"] = np.nan
        depr_available = False

    fix_cols = ["permno","rdq","ACC_new","PCTACC_new","RD_new",
                "CASHPR_new","GRCAPX_new","DEPR_new"]
    out = comp[fix_cols].dropna(subset=["rdq"]).drop_duplicates(
        subset=["permno","rdq"]
    ).reset_index(drop=True)

    print(f"  Fix table: {len(out):,} rows  |  ppentq available: {depr_available}")
    return out, depr_available


def main():
    print("Script 07: Fixing variable definitions in panel_final")

    print("\nLoading panel_final.parquet ...")
    panel = pd.read_parquet(PROCESSED / "panel_final.parquet")
    panel["rdq"] = pd.to_datetime(panel["rdq"])
    n_rows = len(panel)
    print(f"  {n_rows:,} rows x {panel.shape[1]} columns")

    summary_rows = []

    print("\n[1/9] ABSACC: taking absolute value ...")
    summary_rows.append(describe(panel["ABSACC"], "ABSACC_before"))
    panel["ABSACC"] = panel["ABSACC"].abs()
    summary_rows.append(describe(panel["ABSACC"], "ABSACC_after"))
    pct_neg = (panel["ABSACC"] < 0).sum()
    print(f"  Negative values remaining: {pct_neg}  (should be 0)")

    print("\n[6/9] IDIOVOL: replacing with ivol_ff3_21d (FF3 residuals) ...")
    if "ivol_ff3_21d" in panel.columns:
        summary_rows.append(describe(panel["IDIOVOL"], "IDIOVOL_before"))
        panel["IDIOVOL"] = panel["ivol_ff3_21d"]
        summary_rows.append(describe(panel["IDIOVOL"], "IDIOVOL_after"))
        print(f"  Done. Non-null: {panel['IDIOVOL'].notna().sum():,}")
    else:
        print("  ivol_ff3_21d not in panel - IDIOVOL unchanged.")

    print("\n[9/9] BETASQ: recomputing as BETA^2 ...")
    summary_rows.append(describe(panel["BETASQ"], "BETASQ_before"))
    panel["BETASQ"] = panel["BETA"] ** 2
    summary_rows.append(describe(panel["BETASQ"], "BETASQ_after"))
    print(f"  Done. Non-null: {panel['BETASQ'].notna().sum():,}")

    print("\nComputing Compustat-based fixes (ACC, PCTACC, RD, CASHPR, GRCAPX, DEPR) ...")
    fix_df, depr_available = build_compustat_fixes(
        RAW / "compustat_quarterly.parquet",
        RAW / "link_table.parquet"
    )

    panel = panel.merge(fix_df, on=["permno","rdq"], how="left")
    print(f"  After merge: {len(panel):,} rows (should equal {n_rows:,})")
    assert len(panel) == n_rows, "Row count changed after merge - check for duplicates!"

    print("\n[2/9] ACC: Sloan (1996) balance-sheet accruals / avg_AT ...")
    summary_rows.append(describe(panel["ACC"],     "ACC_before"))
    panel["ACC"] = panel["ACC_new"]
    summary_rows.append(describe(panel["ACC"],     "ACC_after"))
    cov = panel["ACC"].notna().mean() * 100
    print(f"  Coverage: {cov:.1f}%")

    print("\n[3/9] PCTACC: Hafzalla et al. (2011) total accruals / |NI| ...")
    summary_rows.append(describe(panel["PCTACC"], "PCTACC_before"))
    panel["PCTACC"] = panel["PCTACC_new"]
    summary_rows.append(describe(panel["PCTACC"], "PCTACC_after"))
    still_same = (panel["ACC"] == panel["PCTACC"]).sum()
    cov = panel["PCTACC"].notna().mean() * 100
    print(f"  Coverage: {cov:.1f}%  |  Rows where ACC == PCTACC: {still_same:,}")

    print("\n[4/9] RD: indicator 1 if XRD > 0  (Chan et al. 2001) ...")
    summary_rows.append(describe(panel["RD"], "RD_before"))
    panel["RD"] = panel["RD_new"]
    summary_rows.append(describe(panel["RD"], "RD_after"))
    pct_rd = (panel["RD"] == 1).mean() * 100
    print(f"  Share RD=1: {pct_rd:.1f}%  (expected ~35-45%)")

    print("\n[5/9] CASHPR: (ME + DLTT - AT) / CHE  (Desai & Jain 1997) ...")
    summary_rows.append(describe(panel["CASHPR"], "CASHPR_before"))
    panel["CASHPR"] = panel["CASHPR_new"]
    summary_rows.append(describe(panel["CASHPR"], "CASHPR_after"))
    cov = panel["CASHPR"].notna().mean() * 100
    print(f"  Coverage: {cov:.1f}%")

    print("\n[7/9] GRCAPX: 2-year TTM CAPEX growth ...")
    summary_rows.append(describe(panel["GRCAPX"], "GRCAPX_before"))
    panel["GRCAPX"] = panel["GRCAPX_new"]
    summary_rows.append(describe(panel["GRCAPX"], "GRCAPX_after"))
    cov = panel["GRCAPX"].notna().mean() * 100
    print(f"  Coverage: {cov:.1f}%")

    print("\n[8/9] DEPR: dpq / ppentq ...")
    summary_rows.append(describe(panel["DEPR"], "DEPR_before"))
    if depr_available:
        panel["DEPR"] = panel["DEPR_new"]
        summary_rows.append(describe(panel["DEPR"], "DEPR_after"))
        cov = panel["DEPR"].notna().mean() * 100
        print(f"  Fixed. Coverage: {cov:.1f}%")
    else:
        summary_rows.append(describe(panel["DEPR"], "DEPR_after (unchanged)"))
        print("  Skipped (ppentq missing). Re-run Script 02 then re-run this script.")

    drop_cols = ["ACC_new","PCTACC_new","RD_new","CASHPR_new",
                 "GRCAPX_new","DEPR_new"]
    panel = panel.drop(columns=[c for c in drop_cols if c in panel.columns])

    print("\nRe-winsorizing fixed variables at 1%/99% ...")
    rewins = ["ACC","PCTACC","CASHPR","GRCAPX","DEPR"]
    for col in rewins:
        if col in panel.columns and panel[col].notna().sum() > 100:
            lo = panel[col].quantile(0.01)
            hi = panel[col].quantile(0.99)
            panel[col] = panel[col].clip(lower=lo, upper=hi)
            print(f"  {col}: [{lo:.4f}, {hi:.4f}]")

    print("\nSaving updated panel_final.parquet ...")
    panel.to_parquet(PROCESSED / "panel_final.parquet", index=False)
    print(f"  Saved: {len(panel):,} rows x {panel.shape[1]} columns")

    summary = pd.DataFrame(summary_rows)
    summary_path = PROCESSED / "variables_fixed_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"  Before/after stats: {summary_path}")

    print("\nBEFORE / AFTER COMPARISON")
    fixed_vars = ["ABSACC","ACC","PCTACC","RD","CASHPR","IDIOVOL",
                  "GRCAPX","DEPR","BETASQ"]
    fmt = "{:<22} {:>9} {:>9} {:>9} {:>9} {:>9}"
    print(fmt.format("Variable", "mean_bef", "mean_aft", "std_bef",
                     "std_aft", "cov_aft%"))
    print("-" * 65)
    for var in fixed_vars:
        bef = next((r for r in summary_rows if r["variable"] == f"{var}_before"), None)
        aft = next((r for r in summary_rows
                    if r["variable"].startswith(f"{var}_after")), None)
        if bef and aft:
            cov = panel[var].notna().mean() * 100 if var in panel.columns else float("nan")
            print(fmt.format(
                var,
                f"{bef['mean']:+.4f}",
                f"{aft['mean']:+.4f}",
                f"{bef['std']:.4f}",
                f"{aft['std']:.4f}",
                f"{cov:.1f}%"
            ))

    print("\nScript 07 complete.")
    if not depr_available:
        print("\nACTION REQUIRED for DEPR:")
        print("   ppentq has been added to Script 02's download list.")
        print("   Re-run: python scripts/02_download_crsp_compustat.py")
        print("   Then re-run: python scripts/07_fix_variables.py")


if __name__ == "__main__":
    main()
