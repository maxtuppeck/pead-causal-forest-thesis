"""
Script 13: Event panels for the estimations

Builds the panels for the v2 estimations from the existing panels, without
re-running scripts 04 to 11. The CRSP-based variables (CAR, EARET, RUNUP,
PASTRET, ARBRISK, EXPRISK) and EAR do not change.

Changes against panel_final_neu(_ALPHA).parquet
  1. Seasonal lag by fiscal quarter instead of by row position: EPS of the same
     fiscal quarter one year earlier and the share price at the end of the
     preceding fiscal quarter are matched on (fiscal year, fiscal quarter).
     The old row shift picked a different quarter for about 3 percent of the
     announcements.
  2. surprise, SUE, SUE_SD and SUE_BT are recomputed on that basis. SUE_BT and
     SUE_SD use the surprises of the eight preceding fiscal quarters (at least
     four), strictly lagged. SUE_SD previously included the current quarter.
  3. Every control marked "bleibt (verzögert)" in kontrollliste_v2.csv, and
     LEV, is set to the firm's value of the preceding fiscal quarter, because
     it was computed from the quarter being announced.
  4. Announcements whose CAR[2,61] window runs past the end of the CRSP file
     (31 Dec 2024) are dropped.
  5. Within-quarter deciles of SUE, SUE_BT and EAR are recomputed on the final
     sample; SUE and SUE_SD are winsorized at 1/99 percent as in script 05.
  6. The ALPHA panel receives EAR and EAR_decile, so that the market-model run
     can use the same robustness treatments.

Input : data/processed/panel_final_neu.parquet, panel_final_neu_ALPHA.parquet,
        events_compustat.parquet, data/raw/crsp_daily.parquet (dates only),
        scripts/kontrollliste_v2.csv
Output: data/processed/panel_final_v2.parquet, panel_final_v2_ALPHA.parquet,
        results/panel_v2_diagnose.txt
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT      = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW       = ROOT / "data" / "raw"
RESULTS   = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
CONTROL_LIST = Path(__file__).resolve().parent / "kontrollliste_v2.csv"

CAR_DAYS = 61                    # last day of the CAR[2,61] window
SUE_WINDOW, SUE_MIN = 8, 4       # preceding fiscal quarters for SUE_BT and SUE_SD

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def safe_qcut(x):
    ranked = x.rank(method="first")
    if ranked.notna().sum() < 10:
        return pd.Series(np.nan, index=x.index)
    try:
        return pd.qcut(ranked, 10, labels=False, duplicates="drop").astype(float) + 1
    except ValueError:
        return pd.Series(np.nan, index=x.index)


def winsorize(s, pct=0.01):
    lo, hi = s.quantile(pct), s.quantile(1 - pct)
    return s.clip(lo, hi)


def qindex(df):
    return df["fyearq"].astype("float64") * 4 + df["fqtr"].astype("float64")


def surprise_measures():
    """Seasonal surprise, SUE, SUE_SD and SUE_BT on the full quarterly series."""
    ec = pd.read_parquet(PROCESSED / "events_compustat.parquet",
                         columns=["permno", "datadate", "rdq", "fyearq", "fqtr",
                                  "epsfxq", "prccq"])
    ec = ec.dropna(subset=["permno", "datadate", "fyearq", "fqtr"])
    ec["datadate"] = pd.to_datetime(ec["datadate"])
    ec["q"] = qindex(ec)
    ec = (ec.sort_values(["permno", "q", "datadate"])
            .drop_duplicates(["permno", "q"], keep="last"))
    base = ec[["permno", "q", "epsfxq", "prccq"]].astype({"epsfxq": float, "prccq": float})

    def at_lag(col, k, name):
        s = base[["permno", "q", col]].copy()
        s["q"] = s["q"] + k
        return s.rename(columns={col: name})

    ec = ec.merge(at_lag("epsfxq", 4, "eps_lag4"), on=["permno", "q"], how="left")
    ec = ec.merge(at_lag("prccq", 1, "price_lag1"), on=["permno", "q"], how="left")
    ec["surprise"] = ec["epsfxq"].astype(float) - ec["eps_lag4"]
    p = ec["price_lag1"].abs()
    ec["SUE"] = np.where(p > 0.01, ec["surprise"] / p, np.nan)

    hist = ec[["permno", "q", "surprise"]]
    lags = []
    for k in range(1, SUE_WINDOW + 1):
        h = hist.copy()
        h["q"] = h["q"] + k
        lags.append(ec[["permno", "q"]].merge(h, on=["permno", "q"], how="left")["surprise"]
                    .to_numpy())
    L = np.column_stack(lags)
    n_valid = np.sum(~np.isnan(L), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dbar = np.where(n_valid >= SUE_MIN, np.nansum(L, axis=1) / np.maximum(n_valid, 1), np.nan)
        dev = np.where(np.isnan(L), 0.0, (L - dbar[:, None]) ** 2)
        sig = np.where(n_valid >= SUE_MIN, np.sqrt(dev.sum(axis=1) / np.maximum(n_valid - 1, 1)), np.nan)
    ec["surprise_std"] = sig
    ok = sig > 1e-6
    ec["SUE_BT"] = np.where(ok, (ec["surprise"] - dbar) / sig, np.nan)
    ec["SUE_SD"] = np.where(ok, ec["surprise"] / sig, np.nan)
    keep = ["permno", "datadate", "eps_lag4", "price_lag1", "surprise",
            "surprise_std", "SUE", "SUE_SD", "SUE_BT"]
    # a datadate can carry two fiscal labels after a change of fiscal year end
    return ec[keep].drop_duplicates(["permno", "datadate"], keep="last")


def car_cutoff():
    """First announcement date whose CAR[2,61] window is not complete."""
    d = pd.read_parquet(RAW / "crsp_daily.parquet", columns=["date"])
    days = np.sort(pd.to_datetime(d["date"]).unique())
    last = len(days) - 1
    for i in range(len(days)):
        if i + CAR_DAYS > last:
            return pd.Timestamp(days[i])
    return None


def lag_controls(p, cols):
    p = p.copy()
    p["q"] = qindex(p)
    src = (p.sort_values(["permno", "q", "datadate"])
             .drop_duplicates(["permno", "q"], keep="last")[["permno", "q"] + cols].copy())
    src["q"] = src["q"] + 1
    lagged = p[["permno", "q"]].merge(src, on=["permno", "q"], how="left")
    for c in cols:
        p[c] = lagged[c].to_numpy()
    return p.drop(columns=["q"])


def build(in_name, out_name, sue, lag_cols, cutoff, ear=None):
    """Recompute the changed columns and swap them into the Arrow table."""
    tab = pq.read_table(PROCESSED / in_name)
    n0 = tab.num_rows
    key = ["permno", "rdq", "datadate", "fyearq", "fqtr"]
    small_cols = key + ["SUE_BT", "SUE_BT_decile", "SUE_decile"] + lag_cols
    if "EAR" in tab.column_names:
        small_cols += ["EAR"]
    p = tab.select(small_cols).to_pandas()
    p["rdq"] = pd.to_datetime(p["rdq"])
    p["datadate"] = pd.to_datetime(p["datadate"])
    old = p[["permno", "rdq", "SUE_BT", "SUE_BT_decile", "SUE_decile"] + lag_cols].copy()

    p = p.drop(columns=["SUE_BT", "SUE_BT_decile", "SUE_decile"])
    p = p.merge(sue, on=["permno", "datadate"], how="left")
    assert len(p) == n0, "merge changed the number of rows"
    p = lag_controls(p, lag_cols)

    keep = (p["rdq"] < cutoff).to_numpy()
    n_trunc = int((~keep).sum())
    p = p[keep].reset_index(drop=True)
    tab = tab.filter(pa.array(keep))

    if ear is not None:
        p = p.merge(ear[["permno", "rdq", "EAR"]], on=["permno", "rdq"], how="left")
        assert len(p) == tab.num_rows

    quarter = p["rdq"].dt.to_period("Q")
    p["SUE_decile"] = p.groupby(quarter)["SUE"].transform(safe_qcut)
    p["SUE_BT_decile"] = p.groupby(quarter)["SUE_BT"].transform(safe_qcut)
    if "EAR" in p.columns:
        p["EAR_decile"] = p.groupby(quarter)["EAR"].transform(safe_qcut)
    p["SUE"] = winsorize(p["SUE"])
    p["SUE_SD"] = winsorize(p["SUE_SD"])

    new_cols = (["eps_lag4", "price_lag1", "surprise", "surprise_std", "SUE", "SUE_SD",
                 "SUE_BT", "SUE_decile", "SUE_BT_decile"] + lag_cols
                + (["EAR", "EAR_decile"] if "EAR" in p.columns else []))
    for c in new_cols:
        arr = pa.array(p[c].to_numpy(dtype="float64"), type=pa.float64())
        if c in tab.column_names:
            tab = tab.set_column(tab.column_names.index(c), c, arr)
        else:
            tab = tab.append_column(c, arr)
    pq.write_table(tab, PROCESSED / out_name)
    return p, old, n_trunc, n0


def main():
    cl = pd.read_csv(CONTROL_LIST, sep=";", encoding="utf-8-sig")
    lag_cols = cl.loc[cl["entscheidung"] == "bleibt (verzögert)", "variable"].tolist() + ["LEV"]

    log("Script 13: event panels")
    sue = surprise_measures()
    cutoff = car_cutoff()
    log(f"Last complete CAR[2,{CAR_DAYS}] window: announcements before {cutoff.date()}")

    p, old, n_trunc, n0 = build("panel_final_neu.parquet", "panel_final_v2.parquet",
                                sue, lag_cols, cutoff)
    ear = p[["permno", "rdq", "EAR"]].drop_duplicates(["permno", "rdq"])

    log(f"\nMarket-adjusted panel: {n0:,} -> {len(p):,} announcements "
        f"({n_trunc:,} with truncated window removed), {p['permno'].nunique():,} firms, "
        f"{p['rdq'].min().date()} to {p['rdq'].max().date()}")
    for c in ["SUE", "SUE_SD", "SUE_BT", "SUE_decile", "SUE_BT_decile", "EAR_decile"]:
        log(f"  {c:<14} valid {p[c].notna().sum():>9,}")

    m = p[["permno", "rdq", "SUE_BT", "SUE_BT_decile", "SUE_decile"] + lag_cols].merge(
        old, on=["permno", "rdq"], suffixes=("", "_old"))
    both = m.dropna(subset=["SUE_BT", "SUE_BT_old"])
    log(f"\nSUE_BT old vs. new: Spearman {both['SUE_BT'].corr(both['SUE_BT_old'], method='spearman'):.3f}, "
        f"same decile {np.mean(both['SUE_BT_decile'] == both['SUE_BT_decile_old']):.1%}, "
        f"n = {len(both):,}")
    only_new = m["SUE_BT"].notna() & m["SUE_BT_old"].isna()
    only_old = m["SUE_BT"].isna() & m["SUE_BT_old"].notna()
    log(f"  valid only new: {only_new.sum():,} | valid only old: {only_old.sum():,}")
    sd = m.dropna(subset=["SUE_decile", "SUE_decile_old"])
    log(f"SUE decile old vs. new: same decile {np.mean(sd['SUE_decile'] == sd['SUE_decile_old']):.1%}")

    log("\nLagged controls: share missing before -> after, Spearman with SUE_BT before -> after")
    for c in lag_cols:
        rb = m[c + "_old"].corr(m["SUE_BT"], method="spearman")
        ra = m[c].corr(m["SUE_BT"], method="spearman")
        log(f"  {c:<12} {m[c + '_old'].isna().mean():6.1%} -> {m[c].isna().mean():6.1%}   "
            f"{rb:+.3f} -> {ra:+.3f}")
    del p, old, m

    pa, _, n_trunc_a, n0_a = build("panel_final_neu_ALPHA.parquet", "panel_final_v2_ALPHA.parquet",
                                   sue, lag_cols, cutoff, ear=ear)
    log(f"\nMarket-model (ALPHA) panel: {n0_a:,} -> {len(pa):,} announcements "
        f"({n_trunc_a:,} removed); EAR added")

    (RESULTS / "panel_v2_diagnose.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print(f"\n-> {RESULTS / 'panel_v2_diagnose.txt'}")


if __name__ == "__main__":
    main()
