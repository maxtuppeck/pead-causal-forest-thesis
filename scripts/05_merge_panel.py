"""
Script 05: Merge all data sources into the final panel dataset

Inputs:
  data/raw/contrib_gf.parquet
  data/processed/events_crsp.parquet
  data/processed/events_compustat.parquet
  data/processed/green_remaining.parquet

Output:
  data/processed/panel_final.parquet   - one row per (permno, rdq)
  data/processed/panel_final.csv       - CSV version for inspection

"""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[1]
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PANEL_START = "1974-01-01"
PANEL_END   = "2025-12-31"

ID_COLS = ["permno", "gvkey", "rdq", "datadate", "datafqtr", "fyearq", "fqtr"]

OUTCOME_COLS = ["CAR_2_10", "CAR_2_30", "CAR_2_61", "CAR_2_90"]

TREATMENT_COLS = ["SUE", "SUE_SD", "PASTRET", "REPLAG", "SAMEFIS"]

# Heterogeneity features V
HETERO_COLS = [
    "SIZE", "BETA", "BM", "ILLIQ", "ARBRISK", "EXPRISK",
    "DOLVOL", "VOL", "TURNOVER"
]

# Core controls
CORE_CTRL_COLS = [
    "RUNUP", "EARET", "LEV", "LOSS", "DECR", "NRANK", "PRICE"
]


GREEN_CONTRIB_COLS = [
    "ABSACC", "ACC", "AGE", "AGR", "BASPREAD", "CASH", "CFP",
    "CHCSHO", "CHINV", "CHTX", "CINVEST", "CURRAT", "DY", "EGR",
    "EP", "GMA", "GRCAPX", "GRLTNOA", "HIRE", "IDIOVOL", "INVEST",
    "LGR", "MAXRET", "MOM12M", "MOM1M", "MOM36M", "MS", "NINCR",
    "OPERPROF", "PCHGM_PCHSALE", "PCHSALE_PPCHINVT", "PCHSALE_PCHRECT",
    "PCHSALE_PCHXSGA", "PCTACC", "QUICK", "RD_MVE", "RD_SALE",
    "RETVOL", "ROAQ", "ROEQ", "RSUP", "SGR", "SP",
    "STD_DOLVOL", "STD_TURN", "STDCF", "TANG", "TB", "ZEROTRADE",
    "CHMOM", "BETASQ",
]


GREEN_COMPUTED_COLS = [
    "CASHDEBT", "CASHPR", "DEPR", "DIVI", "DIVO", "HERF", "ORGCAP",
    "PCHDEPR", "PCHSALEINV", "ROAVOL", "ROIC", "SALECASH", "SALEINV",
    "SALEREC", "SIN", "STDACC", "AEAVOL",
    "BM_IA", "MVE_IA", "CHATOIA", "CHPMIA", "CFP_IA", "PCHCAPX_IA",
    "PCHCURRAT", "PCHQUICK", "CHEMPIA", "CONVIND", "INDMOM",
    "PRICEDELAY", "RD", "REALESTATE", "SECURED", "SECUREDIND",
]

ALL_COLS = (ID_COLS + OUTCOME_COLS + TREATMENT_COLS +
            HETERO_COLS + CORE_CTRL_COLS +
            GREEN_CONTRIB_COLS + GREEN_COMPUTED_COLS)


def match_contrib_to_event(events: pd.DataFrame,
                           contrib: pd.DataFrame) -> pd.DataFrame:
    """Last month-end observation of the Global Factor Data before the announcement."""
    print("  Matching contrib_global_factor to announcement dates ...")

    contrib["eom"] = pd.to_datetime(contrib["eom"])
    contrib["date"] = pd.to_datetime(contrib["date"])

    # merge_asof needs identical dtypes for the `by` key
    n_before = len(contrib)
    contrib = contrib.dropna(subset=["permno"]).copy()
    n_dropped = n_before - len(contrib)
    if n_dropped:
        print(f"    Dropped {n_dropped:,} contrib rows with missing permno")
    contrib["permno"] = contrib["permno"].astype("int64")
    events["permno"]  = events["permno"].astype("int64")

    contrib_sorted = contrib.sort_values("eom").reset_index(drop=True)
    events_sorted  = events.sort_values("rdq").reset_index(drop=True)

    matched = pd.merge_asof(
        events_sorted,
        contrib_sorted,
        left_on="rdq",
        right_on="eom",
        by="permno",
        direction="backward",
        allow_exact_matches=False
    )

    print(f"    Matched {matched['eom'].notna().sum():,} / "
          f"{len(matched):,} events to contrib data")
    return matched


def compute_aeavol(panel: pd.DataFrame,
                   crsp: pd.DataFrame) -> pd.Series:
    """Log average dollar volume on days [t-1, t] minus days [t-30, t-2]."""
    print("  Computing AEAVOL (abnormal announcement volume) ...")

    crsp_vol = crsp[["permno", "date", "dolvol_daily"]].copy()
    crsp_vol["date"] = pd.to_datetime(crsp_vol["date"])

    crsp_gb  = crsp_vol.groupby("permno")
    perm_data = {}
    for permno, grp in crsp_gb:
        grp = grp.sort_values("date")
        perm_data[permno] = {
            "dates" : grp["date"].values,
            "dvol"  : grp["dolvol_daily"].values.astype(float),
        }

    aeavol_vals = []
    for _, row in panel.iterrows():
        permno = int(row["permno"])
        tau    = pd.Timestamp(row["rdq"])

        if permno not in perm_data:
            aeavol_vals.append(np.nan)
            continue

        dates = perm_data[permno]["dates"]
        dvol  = perm_data[permno]["dvol"]
        tau_pos = np.searchsorted(dates, np.datetime64(tau), side="right") - 1

        if tau_pos < 2:
            aeavol_vals.append(np.nan)
            continue

        def sl(s, e):
            a = max(tau_pos + s, 0)
            b = min(tau_pos + e + 1, len(dates))
            return slice(a, b)

        ann_dvol  = np.nanmean(dvol[sl(-1, 0)])
        base_dvol = np.nanmean(dvol[sl(-30, -2)])

        if ann_dvol > 0 and base_dvol > 0:
            aeavol_vals.append(np.log(ann_dvol) - np.log(base_dvol))
        else:
            aeavol_vals.append(np.nan)

    return pd.Series(aeavol_vals, index=panel.index)


def winsorize(df: pd.DataFrame, cols: list, pct: float = 0.01) -> pd.DataFrame:
    """Winsorize columns at pct and 1 - pct."""
    for col in cols:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            lo = df[col].quantile(pct)
            hi = df[col].quantile(1 - pct)
            df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def add_sue_deciles(df: pd.DataFrame) -> pd.DataFrame:
    """SUE deciles within each calendar quarter."""
    df["quarter"] = df["rdq"].dt.to_period("Q")

    def safe_qcut(x: pd.Series) -> pd.Series:
        ranked = x.rank(method="first")
        n_valid = ranked.notna().sum()
        if n_valid < 10:
            return pd.Series(np.nan, index=x.index)
        try:
            return pd.qcut(ranked, 10, labels=False, duplicates="drop").astype(float) + 1
        except ValueError:
            return pd.Series(np.nan, index=x.index)

    df["SUE_decile"] = df.groupby("quarter")["SUE"].transform(safe_qcut)
    df = df.drop(columns=["quarter"])
    return df


def apply_sample_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Sample filters following Hansen and Siggaard (2024)."""
    n0 = len(df)
    print(f"\n  Sample filters (start: {n0:,} obs):")

    df = df.dropna(subset=["CAR_2_61"])
    print(f"    After requiring CAR[2,61]:   {len(df):>9,} ({len(df)/n0:.1%})")

    df = df.dropna(subset=["SUE"])
    print(f"    After requiring SUE:          {len(df):>9,} ({len(df)/n0:.1%})")

    # SIZE_raw = market equity in USD millions (contrib `me`)
    if "SIZE_raw" in df.columns:
        df = df[df["SIZE_raw"] >= 5]
        print(f"    After ME > $5M filter:        {len(df):>9,} ({len(df)/n0:.1%})")

    df = df[df["REPLAG"].between(1, 180)]
    print(f"    After REPLAG filter (1-180d): {len(df):>9,} ({len(df)/n0:.1%})")

    df = df[df["rdq"].between(PANEL_START, PANEL_END)]
    print(f"    After date filter:            {len(df):>9,} ({len(df)/n0:.1%})")

    df = df.drop_duplicates(subset=["permno", "rdq"], keep="last")
    print(f"    After dedup:                  {len(df):>9,} ({len(df)/n0:.1%})")

    return df.reset_index(drop=True)


def main():
    print("Loading all processed data ...")

    contrib  = pd.read_parquet(RAW       / "contrib_gf.parquet")
    crsp_ev  = pd.read_parquet(PROCESSED / "events_crsp.parquet")
    comp_ev  = pd.read_parquet(PROCESSED / "events_compustat.parquet")
    green    = pd.read_parquet(PROCESSED / "green_remaining.parquet")
    crsp_raw = pd.read_parquet(RAW       / "crsp_daily.parquet")

    for df in [contrib, crsp_ev, comp_ev, green]:
        for col in ["rdq", "datadate", "eom", "date", "linkdt", "linkenddt"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])

    print("\nStep 1: Merging Compustat + CRSP event variables ...")
    base = comp_ev.merge(
        crsp_ev[["permno", "rdq"] +
                [c for c in crsp_ev.columns if c not in comp_ev.columns]],
        on=["permno", "rdq"],
        how="inner"
    )
    print(f"  Base events: {len(base):,}")

    print("\nStep 2: Merging contrib_global_factor (month-end prior to rdq) ...")
    events_for_merge = base[["permno", "rdq"]].drop_duplicates()
    contrib_matched  = match_contrib_to_event(events_for_merge, contrib)

    drop_cols = [c for c in ["permno", "rdq", "date"] if c in contrib_matched.columns]
    contrib_matched = contrib_matched.drop(columns=["date"], errors="ignore")

    base = base.merge(contrib_matched, on=["permno", "rdq"], how="left")
    print(f"  After contrib merge: {len(base):,} obs")

    print("\nStep 3: Merging Green et al. remaining variables ...")
    green_merge_cols = (
        ["permno", "rdq"] +
        [c for c in green.columns
         if c not in base.columns and c not in ["gvkey", "datadate"]]
    )
    green_sub = green[[c for c in green_merge_cols if c in green.columns]]
    base = base.merge(green_sub, on=["permno", "rdq"], how="left")
    print(f"  After green merge: {len(base):,} obs, {base.shape[1]} columns")

    print("\nStep 4: Computing AEAVOL ...")
    base["AEAVOL"] = compute_aeavol(base, crsp_raw)

    if "ACC" in base.columns  and "PCTACC" not in base.columns:
        base["PCTACC"] = base["ACC"]
    if "MS"  in base.columns  and "PS"     not in base.columns:
        base["PS"]     = base["MS"]

    print("\nStep 5: Computing derived variables ...")

    if "SIZE_raw" in base.columns:
        base["SIZE"] = np.log(base["SIZE_raw"].clip(lower=1e-6))

    if "PRICE" not in base.columns and "PRICE_raw" in base.columns:
        base["year_rdq"] = base["rdq"].dt.year
        base["PRICE"] = base.groupby("year_rdq")["PRICE_raw"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 5,
                              labels=[1, 2, 3, 4, 5]).astype(float)
        )
        base = base.drop(columns=["year_rdq"])

    base = add_sue_deciles(base)

    print("\nStep 6: Applying sample filters ...")
    panel = apply_sample_filters(base)

    print("\nStep 7: Winsorizing at 1%/99% ...")
    winsorize_cols = (
        OUTCOME_COLS + TREATMENT_COLS[:2] +
        HETERO_COLS + CORE_CTRL_COLS +
        [c for c in GREEN_CONTRIB_COLS + GREEN_COMPUTED_COLS
         if c in panel.columns]
    )
    panel = winsorize(panel, winsorize_cols, pct=0.01)
    print(f"  Winsorized {len(winsorize_cols)} variables")

    print("\nStep 8: Finalizing column order ...")
    available = [c for c in ALL_COLS if c in panel.columns]
    extra     = [c for c in panel.columns if c not in ALL_COLS and
                 c not in ["SIZE_raw", "PRICE_raw", "ppentq"]]
    final_cols = available + extra
    panel = panel[final_cols]

    out_parquet = PROCESSED / "panel_final.parquet"
    out_csv     = PROCESSED / "panel_final.csv"

    panel.to_parquet(out_parquet, index=False)
    panel.to_csv(out_csv, index=False)

    print(f"\nFinal panel saved:")
    print(f"  Parquet: {out_parquet}  ({out_parquet.stat().st_size / 1e6:.0f} MB)")
    print(f"  CSV:     {out_csv}")

    print(f"\n  FINAL PANEL SUMMARY")
    print(f"  Observations:      {len(panel):>10,}")
    print(f"  Unique firms:      {panel['permno'].nunique():>10,}")
    print(f"  Columns:           {panel.shape[1]:>10,}")
    if "rdq" in panel.columns:
        print(f"  Date range:        {panel['rdq'].min().date()} - "
              f"{panel['rdq'].max().date()}")

    print(f"\n  Variable coverage (non-null %):")
    key_check = (["CAR_2_61", "SUE", "SUE_SD"] +
                 HETERO_COLS + ["RUNUP", "LEV", "REPLAG"])
    for v in key_check:
        if v in panel.columns:
            pct = panel[v].notna().mean() * 100
            flag = "! " if pct < 50 else "  "
            print(f"  {flag}{v:<22} {pct:5.1f}%")

    print(f"\n  Green et al. variables with >50% coverage:")
    green_cov = {v: panel[v].notna().mean() * 100
                 for v in GREEN_CONTRIB_COLS + GREEN_COMPUTED_COLS
                 if v in panel.columns}
    n_above = sum(1 for p in green_cov.values() if p > 50)
    print(f"    {n_above} / {len(green_cov)} variables above 50% non-null")

    missing_entirely = [v for v in ALL_COLS if v not in panel.columns]
    if missing_entirely:
        print(f"\n  Variables not present in final panel ({len(missing_entirely)}):")
        for v in missing_entirely:
            print(f"    - {v}")

    print("\nScript 05 complete.")


if __name__ == "__main__":
    main()
