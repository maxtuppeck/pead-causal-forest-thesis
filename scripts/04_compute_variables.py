"""
Script 04: Compute all event-level variables

Inputs:
  data/raw/crsp_daily.parquet
  data/raw/compustat_quarterly.parquet
  data/raw/compustat_annual.parquet
  data/raw/link_table.parquet

Outputs:
  data/processed/events_crsp.parquet      - CRSP variables per announcement
  data/processed/events_compustat.parquet - Compustat variables per announcement
  data/processed/green_remaining.parquet  - remaining Green et al. (2017) variables
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT      = Path(__file__).resolve().parents[1]
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

CAR_WINDOWS  = [10, 30, 61, 90]
EST_WINDOW   = (-231, -31)
MIN_OBS      = 140
ARBRISK_DAYS = 200
ARBRISK_END  = -30
SUE_ROLL_WIN = 8
MIN_SUE_OBS  = 4

# SIC codes for sin stocks
SIN_SIC = list(range(2100, 2200)) + list(range(2080, 2086)) + \
          list(range(7990, 8000)) + [5812, 5813, 5999]

# Fama-French 48 industry mapping
FF48_BOUNDARIES = [
    (100,  199,  1), (200,  299,  2), (700,  799,  2), (900,  999,  2),
    (1000, 1499,  3), (1500, 1799,  4), (1800, 1999,  5),
    (2000, 2099,  6), (2100, 2199,  7), (2200, 2299,  8),
    (2300, 2399,  9), (2400, 2499, 10), (2500, 2599, 11),
    (2600, 2699, 12), (2700, 2799, 13), (2800, 2829, 14),
    (2830, 2839, 15), (2840, 2899, 16), (2900, 2999, 17),
    (3000, 3099, 18), (3100, 3199, 19), (3200, 3299, 20),
    (3300, 3399, 21), (3400, 3499, 22), (3500, 3559, 23),
    (3560, 3599, 24), (3600, 3669, 25), (3670, 3679, 26),
    (3680, 3699, 26), (3700, 3716, 27), (3717, 3749, 28),
    (3750, 3799, 29), (3800, 3839, 30), (3840, 3859, 31),
    (3860, 3899, 32), (3900, 3999, 33), (4000, 4099, 34),
    (4100, 4199, 35), (4200, 4299, 36), (4300, 4399, 37),
    (4400, 4499, 38), (4500, 4599, 39), (4600, 4699, 40),
    (4700, 4799, 41), (4800, 4899, 42), (4900, 4999, 43),
    (5000, 5099, 44), (5100, 5199, 45), (5200, 5999, 46),
    (6000, 6999, 47), (7000, 8999, 48), (9000, 9999, 48),
]

def sic_to_ff48(sic: pd.Series) -> pd.Series:
    """Map numeric SIC codes to Fama-French 48 industry codes."""
    ff48 = pd.Series(np.nan, index=sic.index)
    for lo, hi, ind in FF48_BOUNDARIES:
        mask = sic.between(lo, hi)
        ff48[mask] = ind
    return ff48


# Part A: CRSP event-window calculations

def load_crsp_indexed(crsp_path: Path) -> pd.DataFrame:
    """Load CRSP and create a trading-day index per permno."""
    print("Loading CRSP daily ...")
    crsp = pd.read_parquet(crsp_path)
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp = crsp.sort_values(["permno", "date"]).reset_index(drop=True)

    crsp["td_idx"] = crsp.groupby("permno").cumcount()

    crsp_indexed = crsp.set_index(["permno", "date"])
    print(f"  Loaded {len(crsp):,} obs, {crsp['permno'].nunique():,} permnos")
    return crsp, crsp_indexed


def market_model_per_event(
    firm_ret: np.ndarray,
    mkt_ret:  np.ndarray
) -> dict:
    """OLS market model r_i = alpha + beta * r_m."""
    mask = ~(np.isnan(firm_ret) | np.isnan(mkt_ret))
    n = mask.sum()
    if n < MIN_OBS:
        return dict(alpha=np.nan, beta=np.nan,
                    sigma2_resid=np.nan, sigma2_expl=np.nan, r2=np.nan, n=n)

    y = firm_ret[mask]
    x = mkt_ret[mask]
    slope, intercept, r, p, se = stats.linregress(x, y)
    fitted = intercept + slope * x
    resid  = y - fitted

    sigma2_resid = np.var(resid, ddof=2)
    sigma2_expl  = (slope ** 2) * np.var(x)

    return dict(alpha=intercept, beta=slope,
                sigma2_resid=sigma2_resid, sigma2_expl=sigma2_expl,
                r2=r**2, n=n)


def compute_car_and_risk_vars(events: pd.DataFrame,
                              crsp: pd.DataFrame) -> pd.DataFrame:
    """CAR, EARET, RUNUP, PASTRET, ARBRISK and EXPRISK per announcement."""
    print(f"\nComputing CAR and risk variables for {len(events):,} events ...")

    crsp_gb = crsp.groupby("permno")
    perm_data = {}
    for permno, grp in crsp_gb:
        grp = grp.sort_values("date")
        perm_data[permno] = {
            "dates"   : grp["date"].values.astype("datetime64[ns]"),
            "ret"     : grp["ret"].values.astype(float),
            "mktret"  : grp["mktret"].values.astype(float),
        }

    results = []
    n_events = len(events)

    for i, (_, ev) in enumerate(events.iterrows()):
        if i % 5000 == 0:
            print(f"  Processing event {i:>7,} / {n_events:,} ...")

        permno  = int(ev["permno"])
        tau     = pd.Timestamp(ev["rdq"])
        tau_np  = np.datetime64(tau, "ns")

        if permno not in perm_data:
            results.append({"permno": permno, "rdq": tau})
            continue

        d   = perm_data[permno]
        dates   = d["dates"]
        ret_arr = d["ret"]
        mkt_arr = d["mktret"]

        # Day 0: announcement date or the last trading day before it
        tau_pos = np.searchsorted(dates, tau_np, side="right") - 1
        if tau_pos < 0:
            results.append({"permno": permno, "rdq": tau})
            continue

        def slice_td(start_off: int, end_off: int):
            s = tau_pos + start_off
            e = tau_pos + end_off + 1
            s = max(s, 0)
            e = min(e, len(dates))
            return slice(s, e)

        est_sl = slice_td(EST_WINDOW[0], EST_WINDOW[1])
        mm = market_model_per_event(ret_arr[est_sl], mkt_arr[est_sl])

        alpha = mm["alpha"]
        beta  = mm["beta"]

        arb_sl = slice_td(-200 + ARBRISK_END + 1, ARBRISK_END)
        mm_arb = market_model_per_event(ret_arr[arb_sl], mkt_arr[arb_sl])

        row = {
            "permno"  : permno,
            "rdq"     : tau,
            "ARBRISK" : mm_arb["sigma2_resid"],
            "EXPRISK" : mm_arb["sigma2_expl"],
            "est_n"   : mm["n"],
        }

        runup_sl = slice_td(-30, -1)
        r_runup = ret_arr[runup_sl]
        m_runup = mkt_arr[runup_sl]
        if not (np.isnan(alpha) or np.isnan(beta)) and len(r_runup) > 0:
            ar_runup = r_runup - (alpha + beta * m_runup)
            valid    = ~np.isnan(ar_runup)
            row["RUNUP"] = np.sum(ar_runup[valid]) if valid.any() else np.nan
        else:
            row["RUNUP"] = np.nan

        past_sl = slice_td(-230, -30)
        r_past  = ret_arr[past_sl]
        valid   = ~np.isnan(r_past)
        if valid.sum() >= 10:
            row["PASTRET"] = np.prod(1 + r_past[valid]) - 1
        else:
            row["PASTRET"] = np.nan

        ear_sl = slice_td(-1, 0)
        r_ear  = ret_arr[ear_sl]
        m_ear  = mkt_arr[ear_sl]
        if not (np.isnan(alpha) or np.isnan(beta)) and len(r_ear) > 0:
            ar_ear = r_ear - (alpha + beta * m_ear)
            valid  = ~np.isnan(ar_ear)
            row["EARET"] = np.sum(ar_ear[valid]) if valid.any() else np.nan
        else:
            row["EARET"] = np.nan

        for H in CAR_WINDOWS:
            car_sl = slice_td(2, H)
            r_car  = ret_arr[car_sl]
            m_car  = mkt_arr[car_sl]
            if not (np.isnan(alpha) or np.isnan(beta)) and len(r_car) > 0:
                ar_car = r_car - (alpha + beta * m_car)
                valid  = ~np.isnan(ar_car)
                row[f"CAR_2_{H}"] = np.sum(ar_car[valid]) if valid.any() else np.nan
            else:
                row[f"CAR_2_{H}"] = np.nan

        results.append(row)

    df_out = pd.DataFrame(results)
    print(f"  Done. {df_out.shape[1]} columns computed.")
    return df_out


# Part B: Compustat-based variables

def compute_compustat_vars(comp: pd.DataFrame,
                           lnk: pd.DataFrame) -> pd.DataFrame:
    """Surprise measures and further variables from Compustat quarterly data."""
    print("\nComputing Compustat-based variables ...")

    for col in comp.select_dtypes(include=["Int8","Int16","Int32","Int64",
                                            "Float32","Float64"]).columns:
        comp[col] = comp[col].astype("float64")

    comp = comp.merge(lnk[["gvkey", "permno", "linkdt", "linkenddt"]],
                      on="gvkey", how="inner")
    comp = comp[
        (comp["datadate"] >= comp["linkdt"]) &
        (comp["datadate"] <= comp["linkenddt"])
    ].copy()
    comp = comp.drop(columns=["linkdt", "linkenddt"])
    print(f"  After linking: {len(comp):,} obs, "
          f"{comp['permno'].nunique():,} permnos")

    comp = comp.sort_values(["permno", "datadate"]).reset_index(drop=True)

    # SUE: seasonal random walk
    comp["epsfxq_f"]   = comp["epsfxq"].astype("float64")
    comp["prccq_f"]    = comp["prccq"].astype("float64")

    comp["eps_lag4"]   = comp.groupby("permno")["epsfxq_f"].shift(4)
    comp["surprise"]   = comp["epsfxq_f"] - comp["eps_lag4"]

    comp["price_lag1"] = comp.groupby("permno")["prccq_f"].shift(1)
    price_abs          = comp["price_lag1"].abs()
    comp["SUE"]        = np.where(
        price_abs.fillna(0) > 0.01,
        comp["surprise"] / price_abs.replace(0, np.nan),
        np.nan
    )

    def rolling_std_min(s, window=SUE_ROLL_WIN, min_periods=MIN_SUE_OBS):
        return s.rolling(window=window, min_periods=min_periods).std()

    comp["surprise_std"] = comp.groupby("permno")["surprise"].transform(
        rolling_std_min
    )
    surprise_std_f = comp["surprise_std"].astype("float64")
    comp["SUE_SD"] = np.where(
        surprise_std_f.fillna(0) > 1e-6,
        comp["surprise"] / surprise_std_f,
        np.nan
    )

    comp["LEV"] = np.where(
        comp["atq"] > 0,
        (comp["dlttq"].fillna(0) + comp["dlcq"].fillna(0)) / comp["atq"],
        np.nan
    )

    comp["ibq_lag1"] = comp.groupby("permno")["ibq"].shift(1)
    comp["LOSS"] = (comp["ibq_lag1"] < 0).astype(float)
    comp.loc[comp["ibq_lag1"].isna(), "LOSS"] = np.nan

    comp["REPLAG"] = (comp["rdq"] - comp["datadate"]).dt.days

    comp["fyear_lag1"] = comp.groupby("permno")["fyearq"].shift(1)
    comp["SAMEFIS"] = (comp["fyearq"] == comp["fyear_lag1"]).astype(float)
    comp.loc[comp["fyear_lag1"].isna(), "SAMEFIS"] = np.nan

    comp["eps_lag1"] = comp.groupby("permno")["epsfxq"].shift(1)
    comp["eps_lag2"] = comp.groupby("permno")["epsfxq"].shift(2)
    comp["DECR"] = (comp["eps_lag1"] < comp["eps_lag2"]).astype(float)
    comp.loc[comp["eps_lag1"].isna() | comp["eps_lag2"].isna(), "DECR"] = np.nan

    # NRANK: decile of the number of firms announcing on the same day
    nfirms_per_day = (
        comp.dropna(subset=["rdq"])
        .groupby("rdq")["permno"]
        .nunique()
        .rename("n_announcers")
        .reset_index()
    )
    comp = comp.merge(nfirms_per_day, on="rdq", how="left")
    comp["NRANK"] = pd.qcut(
        comp["n_announcers"].rank(method="first"),
        10, labels=False
    ).astype(float) + 1

    comp["book_eq"] = np.where(
        comp["ceqq"].notna(),
        comp["ceqq"],
        comp["seqq"].fillna(0) - comp["pstkq"].fillna(0)
    )
    comp["mkt_eq"] = comp["prccq"].abs() * comp["cshoq"] * 1e3  # USD thousands, see Script 08
    comp["BM_comp"] = np.where(
        comp["mkt_eq"] > 0,
        comp["book_eq"] / comp["mkt_eq"],
        np.nan
    )

    return comp


# Part C: Remaining Green et al. variables from Compustat

def merge_annual_to_quarterly(comp_q: pd.DataFrame,
                              comp_a: pd.DataFrame,
                              lnk: pd.DataFrame) -> pd.DataFrame:
    """Attach the last fiscal year that ended before the quarter (no look-ahead)."""
    print("  Merging annual Compustat to quarterly events ...")

    comp_a = comp_a.merge(lnk[["gvkey", "permno", "linkdt", "linkenddt"]],
                          on="gvkey", how="inner")
    comp_a = comp_a[
        (comp_a["datadate"] >= comp_a["linkdt"]) &
        (comp_a["datadate"] <= comp_a["linkenddt"])
    ].drop(columns=["linkdt", "linkenddt"])

    comp_a = comp_a.rename(columns={"datadate": "ann_datadate"})
    comp_a = comp_a.sort_values(["permno", "ann_datadate"])

    rename_a = {c: f"ann_{c}" for c in comp_a.columns
                if c not in ["permno", "gvkey", "ann_datadate", "fyear"]}
    comp_a = comp_a.rename(columns=rename_a)

    # merge_asof needs globally sorted keys
    comp_q_sorted = comp_q.sort_values("datadate").reset_index(drop=True)
    comp_a_sorted = comp_a.sort_values("ann_datadate").reset_index(drop=True)
    merged = pd.merge_asof(
        comp_q_sorted,
        comp_a_sorted,
        left_on="datadate",
        right_on="ann_datadate",
        by="permno",
        direction="backward",
        allow_exact_matches=False
    )

    n_matched = merged["ann_datadate"].notna().sum()
    print(f"    Annual data matched to {n_matched:,} / {len(merged):,} "
          f"quarterly observations")
    return merged


def compute_green_remaining(comp: pd.DataFrame,
                            comp_a: pd.DataFrame,
                            lnk: pd.DataFrame) -> pd.DataFrame:
    """Green et al. (2017) variables that are not in the Global Factor Data."""
    print("\nComputing remaining Green et al. variables ...")

    comp = merge_annual_to_quarterly(comp, comp_a, lnk)

    df = comp.copy()
    df = df.sort_values(["permno", "datadate"]).reset_index(drop=True)

    # SIC codes from the Global Factor Data
    if "sic" not in df.columns or df["sic"].isna().all():
        contrib_path = RAW / "contrib_gf.parquet"
        if contrib_path.exists():
            print("  Loading SIC codes from contrib_global_factor ...")
            sic_contrib = pd.read_parquet(contrib_path, columns=["permno", "sic"])
            sic_contrib = sic_contrib.dropna(subset=["sic"])
            sic_contrib["sic"] = pd.to_numeric(sic_contrib["sic"],
                                               errors="coerce")
            sic_mode = (
                sic_contrib.groupby("permno")["sic"]
                .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else np.nan)
                .reset_index()
            )
            df = df.merge(sic_mode, on="permno", how="left",
                          suffixes=("", "_contrib"))
            if "sic_contrib" in df.columns:
                df["sic"] = df.get("sic", np.nan)
                df["sic"] = df["sic_contrib"]
                df = df.drop(columns=["sic_contrib"])
            pct = df["sic"].notna().mean() * 100
            print(f"    SIC coverage: {pct:.1f}%")
        else:
            print("  contrib_gf.parquet not found - SIC-based vars will be NaN")
            df["sic"] = np.nan

    def sdiv(a, b, floor=1e-6):
        return np.where(np.abs(b) > floor, a / b, np.nan)


    df["total_debt"] = df["dlttq"].fillna(0) + df["dlcq"].fillna(0)
    df["CASHDEBT"] = sdiv(
        df.groupby("permno")["ibq"].transform(
            lambda x: x.rolling(4, min_periods=2).sum()
        ) + df.groupby("permno")["dpq"].transform(
            lambda x: x.rolling(4, min_periods=2).sum()
        ),
        df["total_debt"]
    )

    df["book_per_share"] = sdiv(df["book_eq"],
                                df["cshoq"].replace(0, np.nan))
    df["cash_per_share"] = sdiv(df["cheq"].fillna(0),
                                df["cshoq"].replace(0, np.nan))
    df["CASHPR"] = sdiv(
        df["prccq"].abs() - df["book_per_share"],
        df["cash_per_share"]
    )

    df["dpq_ttm"] = df.groupby("permno")["dpq"].transform(
        lambda x: x.rolling(4, min_periods=2).sum()
    )
    df["DEPR"] = sdiv(df["dpq_ttm"], df["atq"])

    # DIVI, DIVO: dividend initiation and omission
    if "ann_dvc" in df.columns:
        df["ann_dvc_fill"] = df["ann_dvc"].fillna(0).clip(lower=0)
        df["ann_dvc_lag"]  = df.groupby("permno")["ann_dvc_fill"].shift(1)
        df["DIVI"] = (
            (df["ann_dvc_lag"] == 0) & (df["ann_dvc_fill"] > 0)
        ).astype(float)
        df["DIVO"] = (
            (df["ann_dvc_lag"] > 0) & (df["ann_dvc_fill"] == 0)
        ).astype(float)
        df.loc[df["ann_dvc_lag"].isna(), ["DIVI", "DIVO"]] = np.nan
    else:
        df["DIVI"] = np.nan
        df["DIVO"] = np.nan

    # HERF: industry sales concentration
    if "sic" in df.columns:
        df["ff48"] = sic_to_ff48(df["sic"].fillna(0).astype(int))
    else:
        df["ff48"] = np.nan

    df["year"] = df["datadate"].dt.year
    df["saleq_pos"] = df["saleq"].clip(lower=0)
    ind_total = df.groupby(["ff48", "year"])["saleq_pos"].transform("sum")
    df["sale_share"] = sdiv(df["saleq_pos"], ind_total)
    df["HERF"] = df.groupby(["ff48", "year"])["sale_share"].transform(
        lambda x: (x ** 2).sum()
    )

    df["INDMOM"] = np.nan

    # ORGCAP: organizational capital
    delta = 0.15 / 4
    df["xsgaq_fill"] = df["xsgaq"].fillna(0)

    df = df.sort_values(["permno", "datadate"]).reset_index(drop=True)
    orgcap_arr = np.zeros(len(df))
    prev_permno = None
    prev_val    = 0.0
    for i, (permno, val) in enumerate(
        zip(df["permno"].values, df["xsgaq_fill"].values)
    ):
        if permno != prev_permno:
            prev_val = 0.0
        prev_val = (1 - delta) * prev_val + val
        orgcap_arr[i] = prev_val
        prev_permno = permno
    df["ORGCAP_raw"] = orgcap_arr
    df["ORGCAP"] = sdiv(pd.Series(df["ORGCAP_raw"].values, index=df.index),
                        df["atq"])

    df["currat_val"] = sdiv(df["actq"], df["lctq"])
    df["currat_lag4"] = df.groupby("permno")["currat_val"].shift(4)
    df["PCHCURRAT"] = sdiv(df["currat_val"] - df["currat_lag4"],
                           df["currat_lag4"].abs())

    df["dpq_lag4"] = df.groupby("permno")["dpq"].shift(4)
    df["PCHDEPR"] = sdiv(df["dpq"] - df["dpq_lag4"], df["dpq_lag4"].abs())

    df["quick_val"]  = sdiv(df["actq"].fillna(0) - df["invtq"].fillna(0),
                            df["lctq"])
    df["quick_lag4"] = df.groupby("permno")["quick_val"].shift(4)
    df["PCHQUICK"] = sdiv(df["quick_val"] - df["quick_lag4"],
                          df["quick_lag4"].abs())

    df["saleq_lag4"]  = df.groupby("permno")["saleq"].shift(4)
    df["invtq_pos"]   = df["invtq"].clip(lower=0.01)
    df["invtq_lag4"]  = df.groupby("permno")["invtq_pos"].shift(4).clip(lower=0.01)
    sale_inv_t  = sdiv(df["saleq"],      df["invtq_pos"])
    sale_inv_t4 = sdiv(df["saleq_lag4"], df["invtq_lag4"])
    df["PCHSALEINV"] = sdiv(sale_inv_t - sale_inv_t4, np.abs(sale_inv_t4))

    df["PRICEDELAY"] = np.nan

    df["xrdq_fill"]  = df["xrdq"].fillna(0)
    df["xrdq_lag4"]  = df.groupby("permno")["xrdq_fill"].shift(4)
    df["RD"] = (df["xrdq_fill"] > df["xrdq_lag4"]).astype(float)
    df.loc[df["xrdq_lag4"].isna(), "RD"] = np.nan

    if "ann_fatb" in df.columns and "ann_fatl" in df.columns:
        real_estate = df["ann_fatb"].fillna(0) + df["ann_fatl"].fillna(0)
        at_denom = df["ann_at"].where(df["ann_at"].fillna(0) > 0, np.nan)
        df["REALESTATE"] = real_estate / at_denom
    else:
        df["REALESTATE"] = np.nan

    df["roaq_val"] = sdiv(df["ibq"], df["atq"])
    df["ROAVOL"] = df.groupby("permno")["roaq_val"].transform(
        lambda x: x.rolling(16, min_periods=8).std()
    )

    df["ebit_q"]  = df["ibq"].fillna(0) + df["dpq"].fillna(0)
    df["inv_cap"] = df["book_eq"].fillna(0) + df["dlttq"].fillna(0)
    df["ROIC"] = sdiv(df["ebit_q"], df["inv_cap"])

    df["SALECASH"] = sdiv(df["saleq"], df["cheq"].fillna(0))

    df["SALEINV"] = sdiv(df["saleq"], df["invtq"].fillna(0).clip(lower=0.01))

    df["SALEREC"] = sdiv(df["saleq"], df["rectq"].fillna(0).clip(lower=0.01))

    if "ann_dm" in df.columns:
        total_debt_ann = (df["ann_dltt"].fillna(0) + df["ann_dlc"].fillna(0))
        df["SECURED"] = np.where(
            total_debt_ann > 0,
            df["ann_dm"].fillna(0) / total_debt_ann,
            np.nan
        )
        df["SECUREDIND"] = (df["ann_dm"].fillna(0) > 0).astype(float)
        df.loc[df["ann_dm"].isna() & total_debt_ann.isna(), "SECUREDIND"] = np.nan
    else:
        df["SECURED"]    = np.nan
        df["SECUREDIND"] = np.nan

    if "ann_dcvt" in df.columns:
        df["CONVIND"] = (df["ann_dcvt"].fillna(0) > 0).astype(float)
        df.loc[df["ann_dcvt"].isna() &
               (df["ann_at"].fillna(0) == 0), "CONVIND"] = np.nan
    else:
        df["CONVIND"] = np.nan

    if "sic" in df.columns:
        sic_int = df["sic"].fillna(0).astype(int)
        df["SIN"] = sic_int.isin(SIN_SIC).astype(float)
    else:
        df["SIN"] = np.nan

    # STDACC: accrual volatility
    grp = df.groupby("permno")
    df["dact"] = df["actq"].fillna(0) - grp["actq"].transform(lambda x: x.shift(1)).fillna(0)
    df["dche"] = df["cheq"].fillna(0) - grp["cheq"].transform(lambda x: x.shift(1)).fillna(0)
    df["dlct"] = df["lctq"].fillna(0) - grp["lctq"].transform(lambda x: x.shift(1)).fillna(0)
    df["ddlc"] = df["dlcq"].fillna(0) - grp["dlcq"].transform(lambda x: x.shift(1)).fillna(0)
    df["wc_accrual"] = (df["dact"] - df["dche"]) - (df["dlct"] - df["ddlc"]) - df["dpq"].fillna(0)
    df["STDACC"] = df.groupby("permno")["wc_accrual"].transform(
        lambda x: x.rolling(16, min_periods=8).std()
    )

    # Industry adjustment: subtract the FF48 x year median
    def ind_adjust(df_in, var_col, out_col):
        med = df_in.groupby(["ff48", "year"])[var_col].transform("median")
        df_in[out_col] = df_in[var_col] - med
        return df_in

    if "BM_comp" in df.columns:
        df = ind_adjust(df, "BM_comp", "BM_IA")
    df["log_me"] = np.log(
        (df["prccq"].abs() * df["cshoq"] * 1e3).clip(lower=1e-6)
    )
    df = ind_adjust(df, "log_me", "MVE_IA")

    df["asset_turn"] = sdiv(df["saleq"], df["atq"])
    df["asset_turn_lag4"] = df.groupby("permno")["asset_turn"].shift(4)
    df["d_asset_turn"] = df["asset_turn"] - df["asset_turn_lag4"]
    df = ind_adjust(df, "d_asset_turn", "CHATOIA")

    if "ann_emp" in df.columns:
        df["ann_emp_pos"]  = df["ann_emp"].clip(lower=0)
        df["ann_emp_lag1"] = df.groupby("permno")["ann_emp_pos"].shift(1)
        denom_emp = ((df["ann_emp_pos"] + df["ann_emp_lag1"]) / 2).replace(0, np.nan)
        df["d_emp"] = (df["ann_emp_pos"] - df["ann_emp_lag1"]) / denom_emp
        df = ind_adjust(df, "d_emp", "CHEMPIA")
    else:
        df["CHEMPIA"] = np.nan

    df["profit_margin"] = sdiv(df["ibq"], df["saleq"])
    df["pm_lag4"] = df.groupby("permno")["profit_margin"].shift(4)
    df["d_pm"] = df["profit_margin"] - df["pm_lag4"]
    df = ind_adjust(df, "d_pm", "CHPMIA")

    df["cfp_raw"] = sdiv(df["ibq"].fillna(0) + df["dpq"].fillna(0),
                         df["mkt_eq"].replace(0, np.nan))
    df = ind_adjust(df, "cfp_raw", "CFP_IA")

    df["capsq_lag4"] = df.groupby("permno")["capsq"].shift(4)
    df["pch_capx"] = sdiv(df["capsq"] - df["capsq_lag4"],
                          df["capsq_lag4"].abs())
    df = ind_adjust(df, "pch_capx", "PCHCAPX_IA")

    df["AEAVOL"] = np.nan

    green_cols = [
        "permno", "gvkey", "datadate", "rdq",
        "SUE", "SUE_SD", "LEV", "LOSS", "REPLAG", "SAMEFIS",
        "DECR", "NRANK", "BM_comp",
        "CASHDEBT", "CASHPR", "DEPR", "DIVI", "DIVO",
        "HERF", "INDMOM", "ORGCAP",
        "PCHDEPR", "PCHSALEINV",
        "PRICEDELAY", "RD", "REALESTATE",
        "ROAVOL", "ROIC",
        "SALECASH", "SALEINV", "SALEREC",
        "CONVIND", "SECURED", "SECUREDIND", "SIN", "STDACC",
        "AEAVOL", "PCHCURRAT", "PCHQUICK",
        "BM_IA", "MVE_IA", "CHATOIA", "CHEMPIA", "CHPMIA",
        "CFP_IA", "PCHCAPX_IA",
        "ff48", "year", "sic", "book_eq", "mkt_eq",
        "n_announcers", "fyearq", "fqtr", "datafqtr",
    ]
    existing = [c for c in green_cols if c in df.columns]
    print(f"  Green remaining: {len(existing)} columns computed")
    return df[existing].copy()


def main():
    crsp     = pd.read_parquet(RAW / "crsp_daily.parquet")
    comp     = pd.read_parquet(RAW / "compustat_quarterly.parquet")
    comp_ann = pd.read_parquet(RAW / "compustat_annual.parquet")
    lnk      = pd.read_parquet(RAW / "link_table.parquet")

    crsp["date"]          = pd.to_datetime(crsp["date"])
    comp["datadate"]      = pd.to_datetime(comp["datadate"])
    comp["rdq"]           = pd.to_datetime(comp["rdq"])
    comp_ann["datadate"]  = pd.to_datetime(comp_ann["datadate"])
    lnk["linkdt"]         = pd.to_datetime(lnk["linkdt"])
    lnk["linkenddt"]      = pd.to_datetime(lnk["linkenddt"])

    comp_path = PROCESSED / "events_compustat.parquet"
    if comp_path.exists():
        print(f"  [checkpoint] Loading Compustat vars from {comp_path} ...")
        comp_vars = pd.read_parquet(comp_path)
        comp_vars["datadate"] = pd.to_datetime(comp_vars["datadate"])
        comp_vars["rdq"]      = pd.to_datetime(comp_vars["rdq"])
    else:
        comp_vars = compute_compustat_vars(comp, lnk)
        comp_vars.to_parquet(comp_path, index=False)
        print(f"  [checkpoint] Saved Compustat vars -> {comp_path}")

    events = (
        comp_vars[["permno", "rdq"]]
        .dropna(subset=["rdq"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"\nTotal announcement events to process: {len(events):,}")

    events_path = PROCESSED / "events_crsp.parquet"
    if events_path.exists():
        print(f"  [checkpoint] CAR variables already computed - loading {events_path}")
        crsp_vars = pd.read_parquet(events_path)
    else:
        crsp_vars = compute_car_and_risk_vars(events, crsp)
        crsp_vars.to_parquet(events_path, index=False)
        print(f"\nSaved CRSP event variables: {events_path}")

    green_vars = compute_green_remaining(comp_vars, comp_ann, lnk)

    print(f"\nCRSP event variables:      {events_path}")
    print(f"Compustat event variables: {comp_path}")

    green_path = PROCESSED / "green_remaining.parquet"
    green_vars.to_parquet(green_path, index=False)
    print(f"Saved Green et al. remaining variables: {green_path}")

    print("\nScript 04 complete.")


if __name__ == "__main__":
    main()
