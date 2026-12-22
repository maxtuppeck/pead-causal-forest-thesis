"""
Script 02: Download CRSP daily returns and Compustat quarterly data

Downloads the raw data needed to compute further variables

Outputs:
  data/raw/crsp_daily.parquet          - Daily returns + market index
  data/raw/compustat_quarterly.parquet - Quarterly fundamentals + dates
  data/raw/compustat_annual.parquet    - Annual fundamentals
  data/raw/link_table.parquet          - CRSP-Compustat link table
"""

import wrds
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW  = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# Buffers for the estimation window (t-231), CAR[2,61] and lagged EPS (t-4)
CRSP_START  = "1973-01-01"
CRSP_END    = "2026-06-30"
COMP_START  = "1970-01-01"
COMP_END    = "2026-03-31"


# 1. CRSP daily stock file

CRSP_CHUNKS_DIR = RAW / "crsp_chunks"

def _crsp_year_query(year: int) -> str:
    return f"""
        SELECT a.permno, a.date,
               a.ret, a.retx,
               ABS(a.prc)         AS prc,
               a.vol,
               a.shrout,
               ABS(a.prc) * a.vol AS dolvol_daily,
               b.shrcd, b.exchcd
        FROM crsp.dsf AS a
        INNER JOIN crsp.stocknames AS b
                ON a.permno = b.permno
               AND a.date BETWEEN b.namedt AND b.nameenddt
        WHERE a.date BETWEEN '{year}-01-01' AND '{year}-12-31'
          AND b.shrcd IN (10, 11)
          AND b.exchcd IN (1, 2, 3)
    """


def download_crsp_daily(db: wrds.Connection) -> pd.DataFrame:
    """CRSP daily returns of US common stocks on NYSE, AMEX and NASDAQ, year by year."""
    CRSP_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    MAX_RETRIES = 3
    years = list(range(int(CRSP_START[:4]), int(CRSP_END[:4]) + 1))

    print("Downloading CRSP daily stock file ...")
    print(f"  Chunks saved to: {CRSP_CHUNKS_DIR}")

    for year in years:
        chunk_path = CRSP_CHUNKS_DIR / f"crsp_{year}.parquet"

        if chunk_path.exists():
            n = len(pd.read_parquet(chunk_path, columns=["permno"]))
            print(f"  {year}: {n:>8,} obs  [cached]")
            continue

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                chunk = db.raw_sql(_crsp_year_query(year), date_cols=["date"])
                chunk.to_parquet(chunk_path, index=False)
                print(f"  {year}: {len(chunk):>8,} obs")
                break

            except Exception as e:
                err_msg = str(e)
                if attempt < MAX_RETRIES and (
                    "timed out" in err_msg.lower() or
                    "could not receive" in err_msg.lower() or
                    "ssl" in err_msg.lower() or
                    "connection" in err_msg.lower()
                ):
                    print(f"  {year}: timeout/connection error "
                          f"(attempt {attempt}/{MAX_RETRIES}), reconnecting ...")
                    try:
                        db.close()
                    except Exception:
                        pass
                    import time; time.sleep(5)
                    db = wrds.Connection()
                else:
                    raise

    print("\nCombining annual chunks ...")
    all_chunks = sorted(CRSP_CHUNKS_DIR.glob("crsp_*.parquet"))
    df = pd.concat(
        [pd.read_parquet(p) for p in all_chunks],
        ignore_index=True
    )

    df = df.sort_values(["permno", "date"]).drop_duplicates(
        subset=["permno", "date"], keep="first"
    )

    # CRSP missing-return codes (-66, -77, -88, -99)
    df["ret"]  = df["ret"].where(df["ret"]  > -1, np.nan)
    df["retx"] = df["retx"].where(df["retx"] > -1, np.nan)

    print(f"  CRSP daily total: {len(df):,} obs | "
          f"{df['permno'].nunique():,} unique permnos")
    return df


def download_crsp_market_index(db: wrds.Connection) -> pd.DataFrame:
    """CRSP value-weighted and equal-weighted market index."""
    print("Downloading CRSP daily market index ...")
    q = f"""
        SELECT date, vwretd, ewretd
        FROM crsp.dsi
        WHERE date BETWEEN '{CRSP_START}' AND '{CRSP_END}'
    """
    mkt = db.raw_sql(q, date_cols=["date"])
    mkt = mkt.sort_values("date").reset_index(drop=True)
    print(f"  Market index: {len(mkt):,} trading days")
    return mkt


# 2. Compustat quarterly fundamentals

def download_compustat_quarterly(db: wrds.Connection) -> pd.DataFrame:
    """Compustat quarterly fundamentals (comp.fundq)."""
    print("Downloading Compustat quarterly ...")

    avail_q = db.raw_sql("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'comp' AND table_name = 'fundq'
    """)
    available = set(avail_q["column_name"].str.lower().tolist())

    id_cols = ["gvkey", "datadate", "rdq", "datafqtr", "fyearq", "fqtr",
               "indfmt", "datafmt", "popsrc", "consol"]

    wanted = [
        "epsfxq", "epspxq", "prccq", "cshoq",
        "atq", "dlttq", "dlcq", "ceqq", "seqq", "pstkq",
        "ibq", "saleq", "revtq", "niq", "cogsq",
        "xsgaq", "capsq", "dpq", "txpq", "cheq",
        "recchq", "invchq", "apalchq",
        "actq", "lctq", "invtq", "xrdq", "rectq",
        "ppentq",
    ]

    found   = [c for c in wanted if c in available]
    missing = [c for c in wanted if c not in available]
    if missing:
        print(f"  {len(missing)} fields not in fundq (skipped): {missing}")
    print(f"  Requesting {len(found)} data columns + identifiers")

    select_cols = ", ".join(id_cols[:6] + found)
    q = f"""
        SELECT {select_cols}
        FROM comp.fundq
        WHERE indfmt  = 'INDL'
          AND datafmt  = 'STD'
          AND popsrc   = 'D'
          AND consol   = 'C'
          AND datadate BETWEEN '{COMP_START}' AND '{COMP_END}'
          AND rdq IS NOT NULL
    """
    df = db.raw_sql(q, date_cols=["datadate", "rdq"])
    df = df.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    print(f"  Compustat quarterly: {len(df):,} obs | "
          f"{df['gvkey'].nunique():,} unique gvkeys")
    return df


# 3. Compustat annual fundamentals

def download_compustat_annual(db: wrds.Connection) -> pd.DataFrame:
    """Compustat annual fundamentals (comp.funda)."""
    print("Downloading Compustat annual ...")

    avail_a = db.raw_sql("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'comp' AND table_name = 'funda'
    """)
    available_a = set(avail_a["column_name"].str.lower().tolist())

    id_cols_a = ["gvkey", "datadate", "fyear"]
    wanted_a  = ["dvc", "dvpsx_f", "emp", "fatb", "fatl", "ppent",
                 "dm", "dcvt", "at", "dltt", "dlc",
                 "sale", "ceq", "seq", "pstk", "xrd", "capx", "dp", "sic"]

    found_a   = [c for c in wanted_a  if c in available_a]
    missing_a = [c for c in wanted_a  if c not in available_a]
    if missing_a:
        print(f"  {len(missing_a)} fields not in funda (skipped): {missing_a}")
    print(f"  Requesting {len(found_a)} data columns")

    select_a = ", ".join(id_cols_a + found_a)
    q = f"""
        SELECT {select_a}
        FROM comp.funda
        WHERE indfmt  = 'INDL'
          AND datafmt  = 'STD'
          AND popsrc   = 'D'
          AND consol   = 'C'
          AND datadate BETWEEN '{COMP_START}' AND '{COMP_END}'
    """
    df = db.raw_sql(q, date_cols=["datadate"])
    df = df.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    print(f"  Compustat annual: {len(df):,} obs | "
          f"{df['gvkey'].nunique():,} unique gvkeys")
    return df


# 4. CRSP-Compustat link table

def download_link_table(db: wrds.Connection) -> pd.DataFrame:
    """CRSP-Compustat link: CCM table if accessible, otherwise 8-digit CUSIP."""
    print("Downloading CRSP-Compustat link table ...")

    try:
        q = """
            SELECT gvkey,
                   lpermno AS permno,
                   linkdt,
                   COALESCE(linkenddt, CURRENT_DATE) AS linkenddt,
                   linktype, linkprim
            FROM crsp.ccmxpf_linktable
            WHERE linktype IN ('LU', 'LC')
              AND linkprim IN ('P', 'C')
        """
        lnk = db.raw_sql(q, date_cols=["linkdt", "linkenddt"])
        lnk["permno"] = lnk["permno"].astype(int)
        print(f"  Link table (CCM): {len(lnk):,} rows | "
              f"{lnk['gvkey'].nunique():,} gvkeys linked")
        return lnk

    except Exception as e:
        err_lower = str(e).lower()
        if "permission denied" in err_lower or "insufficient" in err_lower:
            print(f"  No CCM access ({type(e).__name__}). "
                  f"Falling back to CUSIP-based link ...")
        else:
            raise

    # No CCM access: match on 8-digit CUSIP
    print("  Fetching comp.security (primary securities, iid='01') ...")
    sec = db.raw_sql("""
        SELECT gvkey, cusip
        FROM comp.security
        WHERE iid    = '01'
          AND cusip IS NOT NULL
    """)
    sec["cusip8"] = sec["cusip"].str[:8].str.strip()
    sec = sec[sec["cusip8"].str.len() == 8].drop_duplicates(subset=["gvkey", "cusip8"])

    print("  Fetching crsp.stocknames ...")
    sn = db.raw_sql("""
        SELECT permno, ncusip, namedt, nameenddt
        FROM crsp.stocknames
        WHERE ncusip IS NOT NULL
          AND shrcd IN (10, 11)
    """, date_cols=["namedt", "nameenddt"])
    sn["ncusip"] = sn["ncusip"].str.strip()
    sn = sn[sn["ncusip"].str.len() == 8]

    lnk = sec.merge(sn, left_on="cusip8", right_on="ncusip", how="inner")
    lnk = lnk[["gvkey", "permno", "namedt", "nameenddt"]].copy()
    lnk = lnk.rename(columns={"namedt": "linkdt", "nameenddt": "linkenddt"})

    lnk["linkdt"]    = pd.to_datetime(lnk["linkdt"])
    lnk["linkenddt"] = pd.to_datetime(lnk["linkenddt"])
    lnk["linkenddt"] = lnk["linkenddt"].fillna(pd.Timestamp.today().normalize())

    lnk["permno"] = lnk["permno"].astype(int)

    # Same columns as the CCM table
    lnk["linktype"]  = "LU"
    lnk["linkprim"]  = "P"

    lnk = lnk.drop_duplicates(subset=["gvkey", "permno", "linkdt"]).reset_index(drop=True)

    print(f"  Link table (CUSIP fallback): {len(lnk):,} rows | "
          f"{lnk['gvkey'].nunique():,} gvkeys | "
          f"{lnk['permno'].nunique():,} permnos linked")
    return lnk


def main():
    db = wrds.Connection()

    crsp = download_crsp_daily(db)
    mkt  = download_crsp_market_index(db)

    crsp = crsp.merge(mkt[["date", "vwretd"]], on="date", how="left")
    crsp = crsp.rename(columns={"vwretd": "mktret"})

    crsp_path = RAW / "crsp_daily.parquet"
    crsp.to_parquet(crsp_path, index=False)
    print(f"\nSaved CRSP daily: {crsp_path}  "
          f"({crsp_path.stat().st_size / 1e6:.0f} MB)")

    comp = download_compustat_quarterly(db)
    comp_path = RAW / "compustat_quarterly.parquet"
    comp.to_parquet(comp_path, index=False)
    print(f"Saved Compustat quarterly: {comp_path}  "
          f"({comp_path.stat().st_size / 1e6:.0f} MB)")

    comp_ann = download_compustat_annual(db)
    comp_ann_path = RAW / "compustat_annual.parquet"
    comp_ann.to_parquet(comp_ann_path, index=False)
    print(f"Saved Compustat annual: {comp_ann_path}  "
          f"({comp_ann_path.stat().st_size / 1e6:.0f} MB)")

    lnk = download_link_table(db)
    lnk_path = RAW / "link_table.parquet"
    lnk.to_parquet(lnk_path, index=False)
    print(f"Saved link table: {lnk_path}")

    db.close()
    print("\nScript 02 complete.")


if __name__ == "__main__":
    main()
