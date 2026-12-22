"""
Script 01: Download contrib_global_factor from WRDS
"""

import wrds
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW  = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

START_DATE = "1974-01-01"
END_DATE   = "2025-12-31"

VARIABLE_MAP = {
    # Core variables
    "SIZE_raw"   : "me",
    "BM"         : "be_me",
    "BETA"       : "beta_60m",
    "ILLIQ"      : "ami_126d",
    "DOLVOL"     : "dolvol_126d",
    "VOL"        : "tvol",
    "TURNOVER"   : "turnover_126d",
    "PRICE_raw"  : "prc",

    # Green et al. (2017)
    "ABSACC"     : "taccruals_at",
    "ACC"        : "oaccruals_ni",
    "AGE"        : "age",
    "AGR"        : "at_gr1",
    "BASPREAD"   : "bidaskhl_21d",
    "CASH"       : "cash_at",
    "CFP"        : "ocf_me",
    "CHCSHO"     : "chcsho_12m",
    "CHINV"      : "inv_gr1a",
    "CHTX"       : "tax_gr1a",
    "CINVEST"    : "capex_abn",
    "CURRAT"     : "ca_cl",
    "DY"         : "div1m_me",
    "EGR"        : "be_gr1",
    "EP"         : "ni_me",
    "GMA"        : "gp_at",
    "GRCAPX"     : "capx_gr1",
    "GRLTNOA"    : "lnoa_gr1a",
    "HIRE"       : "emp_gr1",
    "IDIOVOL"    : "ivol_capm_21d",
    "INVEST"     : "ppeinv_gr1a",
    "LGR"        : "lt_gr1",
    "MAXRET"     : "rmax1_21d",
    "MOM12M"     : "ret_12_1",
    "MOM1M"      : "ret_1_0",
    "MOM36M"     : "ret_36_1",
    "MS"         : "f_score",
    "NINCR"      : "ni_inc8q",
    "OPERPROF"   : "ope_be",
    "PCHGM_PCHSALE" : "dgp_dsale",
    "PCHSALE_PPCHINVT": "dsale_dinv",
    "PCHSALE_PCHRECT" : "dsale_drec",
    "PCHSALE_PCHXSGA" : "dsale_dsga",
    "QUICK"      : "caliq_cl",
    "RD_MVE"     : "rd_me",
    "RD_SALE"    : "rd_sale",
    "RETVOL"     : "rvol_21d",
    "ROAQ"       : "niq_at",
    "ROEQ"       : "niq_be",
    "RSUP"       : "saleq_su",
    "SGR"        : "sale_gr1",
    "SP"         : "sale_me",
    "STD_DOLVOL" : "dolvol_var_126d",
    "STD_TURN"   : "turnover_var_126d",
    "STDCF"      : "ocfq_saleq_std",
    "TANG"       : "tangibility",
    "TB"         : "pi_nix",
    "ZEROTRADE"  : "zero_trades_21d",

    # Further variables
    "me_company" : "me_company",
    "sic"        : "sic",
    "ff49"       : "ff49",
    "at_me"      : "at_me",
    "debt_me"    : "debt_me",
    "cash_me"    : "cash_me",
    "rvol_252d"  : "rvol_252d",
    "beta_21d"   : "beta_21d",
    "ivol_ff3_21d": "ivol_ff3_21d",
    "zero_trades_126d": "zero_trades_126d",
    "zero_trades_252d": "zero_trades_252d",
    "book_equity": "book_equity",
    "assets"     : "assets",
    "sales"      : "sales",
    "net_income" : "net_income",
    "niq_at_chg1": "niq_at_chg1",
    "niq_be_chg1": "niq_be_chg1",
    "eom"        : "eom",
}

SOURCE_COLS = list(set(VARIABLE_MAP.values()))
ALWAYS_COLS = ["permno", "date", "eom", "obs_main", "exch_main",
               "primary_sec", "common", "excntry"]

ALL_COLS = list(set(ALWAYS_COLS + SOURCE_COLS))


def get_available_columns(db: wrds.Connection,
                          library: str = "contrib_global_factor",
                          table: str   = "global_factor") -> set:
    """Column names of a WRDS table."""
    q = f"""
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = '{library}'
          AND table_name   = '{table}'
    """
    cols_df = db.raw_sql(q)
    return set(cols_df["column_name"].str.lower().tolist())


def download_contrib(db: wrds.Connection) -> pd.DataFrame:
    """Global Factor Data for US common stocks."""
    print("Checking available columns in contrib_global_factor.global_factor ...")
    available = get_available_columns(db)

    wanted = set(ALWAYS_COLS) | set(VARIABLE_MAP.values())
    wanted.add("ret_6_1")

    found   = sorted(wanted & available)
    missing = sorted(wanted - available)

    if missing:
        print(f"  {len(missing)} requested columns NOT found in table "
              f"(will be skipped):")
        for c in missing:
            print(f"       - {c}")
    print(f"  Requesting {len(found)} available columns")

    col_str = ", ".join(f'"{c}"' for c in found)

    date_cols = [c for c in ["date", "eom"] if c in found]

    query = f"""
        SELECT {col_str}
        FROM contrib_global_factor.global_factor
        WHERE excntry = 'USA'
          AND common   = 1
          AND obs_main = 1
          AND primary_sec = 1
          AND date BETWEEN '{START_DATE}' AND '{END_DATE}'
    """

    print("Downloading contrib_global_factor ... (this may take a few minutes)")
    df = db.raw_sql(query, date_cols=date_cols)
    print(f"  Downloaded {len(df):,} rows, {df.shape[1]} columns")
    return df


def clean_contrib(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the columns and add derived variables."""

    rename = {v: k for k, v in VARIABLE_MAP.items() if v in df.columns}
    rename = {k: v for k, v in rename.items()
              if v not in df.columns or k == v}
    df = df.rename(columns=rename)

    expected = set(VARIABLE_MAP.keys())
    present  = set(df.columns)
    absent   = expected - present
    if absent:
        print(f"  {len(absent)} thesis variables absent from contrib data "
              f"(will be NaN): {sorted(absent)}")

    if "ACC" in df.columns:
        df["PCTACC"] = df["ACC"]
    if "MS" in df.columns:
        df["PS"] = df["MS"]

    df["SIZE"] = np.log(df["SIZE_raw"].clip(lower=1e-6))

    df["BETASQ"] = df["BETA"] ** 2

    if "ret_6_1" in df.columns:
        df["CHMOM"] = df["ret_6_1"] - (df["MOM12M"] - df["ret_6_1"])
    else:
        df["CHMOM"] = np.nan

    df["year"] = df["date"].dt.year
    df["PRICE"] = df.groupby("year")["PRICE_raw"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 5,
                          labels=[1, 2, 3, 4, 5]).astype(float)
    )
    df = df.drop(columns=["year"])

    df = df.sort_values(["permno", "date"]).reset_index(drop=True)

    print(f"  After cleaning: {len(df):,} rows")
    return df


def main():
    db = wrds.Connection()

    df = download_contrib(db)
    df = clean_contrib(df)

    out_path = RAW / "contrib_gf.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")

    print(f"\nVariable coverage (non-null %):")
    key_vars = ["SIZE", "BM", "BETA", "ILLIQ", "DOLVOL", "MOM12M", "GMA",
                "AGR", "OPERPROF", "TANG", "TB", "ZEROTRADE"]
    for v in key_vars:
        if v in df.columns:
            pct = df[v].notna().mean() * 100
            print(f"  {v:<20} {pct:.1f}%")

    db.close()
    print("\nScript 01 complete.")


if __name__ == "__main__":
    main()