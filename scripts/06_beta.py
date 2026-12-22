"""
Script 06: Recompute BETA as in Hansen & Siggaard (2024)

Replaces beta_60m of the panel (60 monthly returns, value-weighted index).

Inputs:
  data/raw/crsp_daily.parquet    - Daily stock returns (permno, date, ret)
  data/processed/panel_final.parquet

Output:
  data/processed/panel_final.parquet  - BETA column replaced in-place
  data/processed/beta_weekly.parquet  - Intermediate: weekly betas per event
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT      = Path(__file__).resolve().parents[1]
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

BETA_YEARS    = 3
BETA_WEEKS    = 156
BETA_MIN_OBS  = 52
LAG_WEEKS     = 4


# Step 1: Weekly returns from CRSP daily

def daily_to_weekly(crsp: pd.DataFrame) -> pd.DataFrame:
    """Compound daily returns to ISO weeks."""
    print("  Aggregating daily -> weekly returns ...")
    crsp = crsp.copy()
    crsp["year_week"] = crsp["date"].dt.isocalendar().year * 100 + \
                        crsp["date"].dt.isocalendar().week

    def compound(s: pd.Series) -> float:
        valid = s.dropna()
        if len(valid) == 0:
            return np.nan
        return (1 + valid).prod() - 1

    weekly = (
        crsp.groupby(["permno", "year_week"])
        .agg(
            ret_weekly=("ret", compound),
            week_start=("date", "min"),
        )
        .reset_index()
    )
    print(f"  Weekly obs: {len(weekly):,}  |  permnos: {weekly['permno'].nunique():,}")
    return weekly


def compute_ew_market_return(weekly: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted weekly market return."""
    print("  Computing equal-weighted weekly market returns ...")
    ew = (
        weekly.groupby("year_week")["ret_weekly"]
        .mean()
        .rename("ew_mktret")
        .reset_index()
    )
    print(f"  Market weeks: {len(ew):,}")
    return ew


# Step 2: Beta per event

def compute_betas(events: pd.DataFrame,
                  weekly: pd.DataFrame,
                  ew_mkt: pd.DataFrame) -> pd.Series:
    """OLS beta per announcement on weekly returns."""
    print(f"\nComputing event-level betas for {len(events):,} events ...")

    weekly = weekly.merge(ew_mkt, on="year_week", how="left")

    print("  Building per-permno weekly lookup ...")
    perm_lookup = {}
    for permno, grp in weekly.groupby("permno"):
        grp = grp.sort_values("year_week")
        perm_lookup[permno] = {
            "year_week" : grp["year_week"].values,
            "ret"       : grp["ret_weekly"].values.astype(float),
            "mkt"       : grp["ew_mktret"].values.astype(float),
        }

    def rdq_to_yw(ts: pd.Timestamp) -> int:
        iso = ts.isocalendar()
        return int(iso.year) * 100 + int(iso.week)

    betas = np.full(len(events), np.nan)

    for i, (idx, ev) in enumerate(events.iterrows()):
        if i % 20000 == 0:
            print(f"  Event {i:>7,} / {len(events):,} ...")

        permno = int(ev["permno"])
        rdq    = pd.Timestamp(ev["rdq"])

        if permno not in perm_lookup:
            continue

        d = perm_lookup[permno]
        yw_arr = d["year_week"]

        rdq_yw  = rdq_to_yw(rdq)
        end_yw  = rdq_to_yw(rdq - pd.Timedelta(weeks=LAG_WEEKS))
        start_yw = rdq_to_yw(rdq - pd.Timedelta(weeks=LAG_WEEKS + BETA_WEEKS))

        i_end   = np.searchsorted(yw_arr, end_yw,   side="right")
        i_start = np.searchsorted(yw_arr, start_yw, side="left")

        if i_end <= i_start:
            continue

        ret_w = d["ret"][i_start:i_end]
        mkt_w = d["mkt"][i_start:i_end]

        mask = ~(np.isnan(ret_w) | np.isnan(mkt_w))
        n    = mask.sum()

        if n < BETA_MIN_OBS:
            continue

        slope, *_ = stats.linregress(mkt_w[mask], ret_w[mask])
        betas[i]  = slope

    result = pd.Series(betas, index=events.index, name="BETA_weekly")
    valid  = result.notna().sum()
    print(f"  Done. Valid betas: {valid:,} / {len(events):,} "
          f"({valid/len(events)*100:.1f}%)")
    return result


def load_crsp_weekly_from_chunks(chunks_dir: Path) -> pd.DataFrame:
    """Weekly returns from the annual CRSP chunks (needs less memory)."""
    chunk_files = sorted(chunks_dir.glob("crsp_*.parquet"))
    if not chunk_files:
        return None

    print(f"  Found {len(chunk_files)} annual CRSP chunks - loading year by year ...")
    weekly_parts = []

    for path in chunk_files:
        chunk = pd.read_parquet(path, columns=["permno", "date", "ret"])
        chunk["date"] = pd.to_datetime(chunk["date"])
        chunk["ret"]  = pd.to_numeric(chunk["ret"], errors="coerce")
        chunk["ret"]  = chunk["ret"].where(chunk["ret"] > -1, np.nan)

        iso = chunk["date"].dt.isocalendar()
        chunk["year_week"] = iso.year.astype(int) * 100 + iso.week.astype(int)

        def compound(s):
            v = s.dropna()
            return (1 + v).prod() - 1 if len(v) > 0 else np.nan

        wk = chunk.groupby(["permno", "year_week"]).agg(
            ret_weekly=("ret", compound)
        ).reset_index()
        weekly_parts.append(wk)
        del chunk

    weekly = pd.concat(weekly_parts, ignore_index=True)

    # Weeks spanning a year boundary appear in two chunks and are averaged here
    weekly = (
        weekly.groupby(["permno", "year_week"])["ret_weekly"]
        .mean()
        .reset_index()
    )
    print(f"  Weekly obs: {len(weekly):,} | permnos: {weekly['permno'].nunique():,}")
    return weekly


def main():
    print("Script 06: Recomputing BETA (weekly, EW, 3yr)")

    chunks_dir = RAW / "crsp_chunks"
    if chunks_dir.exists() and any(chunks_dir.glob("crsp_*.parquet")):
        print("\nLoading CRSP via annual chunks (memory-efficient) ...")
        weekly = load_crsp_weekly_from_chunks(chunks_dir)
    else:
        print("\nLoading CRSP daily combined file ...")
        crsp = pd.read_parquet(
            RAW / "crsp_daily.parquet",
            columns=["permno", "date", "ret"]
        )
        crsp["date"] = pd.to_datetime(crsp["date"])
        crsp["ret"]  = pd.to_numeric(crsp["ret"], errors="coerce")
        crsp["ret"]  = crsp["ret"].where(crsp["ret"] > -1, np.nan)
        print(f"  CRSP daily: {len(crsp):,} obs | {crsp['permno'].nunique():,} permnos")

        weekly = daily_to_weekly(crsp)
        del crsp

    print("\nStep 2: Equal-weighted weekly market return ...")
    ew_mkt = compute_ew_market_return(weekly)

    print("\nStep 3: Loading panel_final ...")
    panel = pd.read_parquet(PROCESSED / "panel_final.parquet")
    panel["rdq"] = pd.to_datetime(panel["rdq"])
    events = panel[["permno", "rdq"]].copy()
    print(f"  Events: {len(events):,}")

    print("\nStep 4: Computing per-event betas ...")

    beta_path = PROCESSED / "beta_weekly.parquet"
    if beta_path.exists():
        print(f"  [checkpoint] Loading pre-computed betas from {beta_path} ...")
        beta_df   = pd.read_parquet(beta_path)
        beta_vals = beta_df["BETA_weekly"]
    else:
        beta_vals = compute_betas(events, weekly, ew_mkt)
        pd.DataFrame({"BETA_weekly": beta_vals}).to_parquet(beta_path, index=False)
        print(f"  [checkpoint] Saved betas -> {beta_path}")

    print("\nStep 5: Comparison OLD (beta_60m) vs. NEW (weekly EW 3yr) ...")
    old_beta = panel["BETA"].dropna()
    new_beta = beta_vals.dropna()

    print(f"  OLD beta_60m:   N={len(old_beta):,}, "
          f"mean={old_beta.mean():.3f}, std={old_beta.std():.3f}, "
          f"p5={old_beta.quantile(0.05):.3f}, p95={old_beta.quantile(0.95):.3f}")
    print(f"  NEW beta_weekly: N={len(new_beta):,}, "
          f"mean={new_beta.mean():.3f}, std={new_beta.std():.3f}, "
          f"p5={new_beta.quantile(0.05):.3f}, p95={new_beta.quantile(0.95):.3f}")

    both = pd.DataFrame({"old": panel["BETA"].values,
                         "new": beta_vals.values}).dropna()
    if len(both) > 100:
        corr = both["old"].corr(both["new"])
        print(f"  Pearson correlation (old vs. new): {corr:.4f}")

    old_miss = panel["BETA"].isna().mean() * 100
    new_miss = beta_vals.isna().mean() * 100
    print(f"  OLD missing: {old_miss:.1f}%  ->  NEW missing: {new_miss:.1f}%")

    print("\nStep 6: Updating panel_final.parquet ...")
    panel["BETA"] = beta_vals.values
    panel.to_parquet(PROCESSED / "panel_final.parquet", index=False)

    csv_path = PROCESSED / "panel_final.csv"
    if csv_path.exists():
        print("  Also updating panel_final.csv ...")
        panel.to_csv(csv_path, index=False)

    print(f"\nDone. BETA updated in panel_final.parquet")
    print(f"  Definition: OLS on weekly returns, EW market index, "
          f"3-year window ({BETA_WEEKS} weeks), min {BETA_MIN_OBS} weeks, "
          f"ending {LAG_WEEKS} weeks before announcement")


if __name__ == "__main__":
    main()
