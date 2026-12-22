"""
Script 30: Quality of the CRSP-Compustat link

Input : data/raw/link_table.parquet, data/raw/compustat_quarterly.parquet,
        data/processed/events_compustat.parquet, data/processed/panel_final_v2.parquet,
        data/raw/crsp_daily.parquet
Output: results/cusip_link_v2.txt
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lib_inference import PROCESSED, RESULTS, ROOT, Log

RAW = ROOT / "data" / "raw"
log = Log()

# 1 Link table
lnk = pd.read_parquet(RAW / "link_table.parquet")
log("CRSP-COMPUSTAT LINK VIA CUSIP (script 30_cusip_link)")
log(f"\n1  LINK TABLE: {len(lnk):,} link periods | {lnk.gvkey.nunique():,} GVKEYs | {lnk.permno.nunique():,} PERMNOs")
pg = lnk.groupby("gvkey")["permno"].nunique()
gp = lnk.groupby("permno")["gvkey"].nunique()
log(f"   GVKEYs with more than one PERMNO over time: {(pg > 1).sum():,} ({(pg > 1).mean():.1%}); "
    f"PERMNOs with more than one GVKEY: {(gp > 1).sum():,} ({(gp > 1).mean():.1%})")

# 2 Coverage
cq = pd.read_parquet(RAW / "compustat_quarterly.parquet", columns=["gvkey", "datadate", "rdq", "epsfxq", "prccq"])
cq["datadate"], cq["rdq"] = pd.to_datetime(cq["datadate"]), pd.to_datetime(cq["rdq"])
cq = cq[cq["rdq"].notna() & cq["datadate"].dt.year.between(1974, 2024)].drop_duplicates(["gvkey", "datadate"])
m = cq[["gvkey", "datadate"]].merge(lnk[["gvkey", "permno", "linkdt", "linkenddt"]], on="gvkey", how="left")
m = m[m["permno"].notna() & (m["datadate"] >= m["linkdt"]) & (m["datadate"] <= m["linkenddt"])]
n_perm = m.groupby(["gvkey", "datadate"])["permno"].nunique()
cq = cq.merge(n_perm.rename("n_permno").reset_index(), on=["gvkey", "datadate"], how="left")
cq["n_permno"] = cq["n_permno"].fillna(0).astype(int)
cq["decade"] = (cq["datadate"].dt.year // 10) * 10
log("\n2  COVERAGE of Compustat firm-quarters with an announcement date, 1974-2024")
log(f"   firm-quarters {len(cq):,} ({cq.gvkey.nunique():,} GVKEYs): linked {np.mean(cq.n_permno > 0):.1%}, "
    f"more than one PERMNO {np.mean(cq.n_permno > 1):.2%}")
g_cov = cq.groupby("gvkey")["n_permno"].apply(lambda s: (s > 0).any())
log(f"   GVKEYs with at least one linked quarter: {g_cov.mean():.1%}")
sub = cq[cq["epsfxq"].notna() & cq["prccq"].notna()]
log(f"   with EPS and price available: {len(sub):,} firm-quarters, linked {np.mean(sub.n_permno > 0):.1%}")
log("   linked share by decade: " + ", ".join(
    f"{int(k)}s {v:.1%}" for k, v in cq.groupby("decade")["n_permno"].apply(lambda s: (s > 0).mean()).items()))
dup = m.groupby(["permno", "datadate"])["gvkey"].nunique()
log(f"   PERMNO-quarters claimed by more than one GVKEY: {(dup > 1).sum():,} of {len(dup):,}")

# 2b Coverage from the CRSP side: common stocks on NYSE, AMEX and NASDAQ by firm-year
f = pq.ParquetFile(RAW / "crsp_daily.parquet")
fy = []
for i in range(f.metadata.num_row_groups):
    t = f.read_row_group(i, columns=["permno", "date", "shrcd", "exchcd", "prc", "shrout"]).to_pandas()
    t = t[t["shrcd"].isin([10, 11]) & t["exchcd"].isin([1, 2, 3])]
    t = pd.DataFrame({"permno": t["permno"].astype("int64"), "yr": pd.to_datetime(t["date"]).dt.year,
                      "me": (t["prc"].abs() * t["shrout"]).to_numpy(), "nyse": (t["exchcd"] == 1).to_numpy()})
    fy.append(t.groupby(["permno", "yr"]).agg(me_sum=("me", "sum"), n=("me", "count"), nyse=("nyse", "max")))
    del t
fy = pd.concat(fy).groupby(level=[0, 1]).agg(me_sum=("me_sum", "sum"), n=("n", "sum"), nyse=("nyse", "max"))
fy = fy.assign(me=fy["me_sum"] / fy["n"]).reset_index()[["permno", "yr", "me", "nyse"]]
fy = fy[fy["yr"].between(1974, 2024)]
ov = fy.merge(lnk[["permno", "linkdt", "linkenddt"]], on="permno", how="left")
ov["hit"] = (ov["linkdt"].dt.year <= ov["yr"]) & (ov["linkenddt"].dt.year >= ov["yr"])
fy = fy.merge(ov.groupby(["permno", "yr"])["hit"].any().rename("linked").reset_index(), on=["permno", "yr"], how="left")
fy["decade"] = (fy["yr"] // 10) * 10
log(f"\n   CRSP side: {len(fy):,} firm-years of common stocks (share codes 10/11, NYSE/AMEX/NASDAQ), "
    f"{fy.permno.nunique():,} PERMNOs; with a valid link in that year {fy['linked'].mean():.1%}")
log("   by decade: " + ", ".join(f"{int(k)}s {v:.1%}" for k, v in fy.groupby("decade")["linked"].mean().items()))
fy["me_pct"] = fy.groupby("yr")["me"].rank(pct=True)
for name, s in [("linked", fy["linked"]), ("not linked", ~fy["linked"])]:
    log(f"   {name:<10} firm-years: median percentile of average market value within year {fy.loc[s, 'me_pct'].median():.2f}, "
        f"NYSE share {fy.loc[s, 'nyse'].mean():.1%}")
ever = fy.groupby("permno")["linked"].any()
part = fy[fy.permno.isin(ever[ever].index)]
log(f"   PERMNOs with any linked year: {ever.mean():.1%}; among them, share of their CRSP firm-years covered "
    f"{part['linked'].mean():.1%} (gaps can arise where a historical CRSP CUSIP differs from the CUSIP in comp.security)")

# 3 Price check on the final panel
pan = pd.read_parquet(PROCESSED / "panel_final_v2.parquet", columns=["permno", "rdq"])
ev = pd.read_parquet(PROCESSED / "events_compustat.parquet", columns=["permno", "rdq", "datadate", "prccq"])
for df in (pan, ev):
    df["rdq"] = pd.to_datetime(df["rdq"])
ev["datadate"] = pd.to_datetime(ev["datadate"])
ev = pan.merge(ev.drop_duplicates(["permno", "rdq"]), on=["permno", "rdq"], how="left")
ev = ev[ev["datadate"].notna() & ev["prccq"].notna() & (ev["prccq"] > 0)].reset_index(drop=True)
ev["permno"] = ev["permno"].astype("int64")
need = ev[["permno", "datadate"]].drop_duplicates()
windows = set()
for k in range(8):
    windows.update((need["datadate"] - pd.Timedelta(days=k)).unique())
f = pq.ParquetFile(RAW / "crsp_daily.parquet")
parts = []
perms = set(need["permno"].unique())
for i in range(f.metadata.num_row_groups):
    t = f.read_row_group(i, columns=["permno", "date", "prc"]).to_pandas()
    t = t[t["date"].isin(windows) & t["permno"].isin(perms) & t["prc"].notna()]
    parts.append(t)
crsp = pd.concat(parts, ignore_index=True)
crsp["permno"] = crsp["permno"].astype("int64")
crsp["prc"] = crsp["prc"].abs()
crsp = crsp.sort_values("date")
need = need.sort_values("datadate")
px = pd.merge_asof(need, crsp.rename(columns={"date": "crsp_date"}), left_on="datadate", right_on="crsp_date",
                   by="permno", direction="backward", tolerance=pd.Timedelta(days=7))
ev = ev.merge(px, on=["permno", "datadate"], how="left")
ratio = ev["prc"] / ev["prccq"]
dev = (ratio - 1).abs()
ok = ratio.notna()
log("\n3  PRICE CHECK on the announcements of panel_final_v2 (CRSP close at or up to 7 days before the fiscal")
log("   quarter end against Compustat prccq)")
log(f"   announcements {len(ev):,}; CRSP price found for {ok.mean():.1%}")
log(f"   |CRSP / Compustat - 1| <= 1%: {np.mean(dev[ok] <= 0.01):.1%} | <= 5%: {np.mean(dev[ok] <= 0.05):.1%} | "
    f"> 50%: {np.mean(dev[ok] > 0.5):.2%}")
ev["decade"] = (ev["datadate"].dt.year // 10) * 10
by = ev[ok].assign(dev=dev[ok]).groupby("decade")["dev"]
log("   within 5% by decade: " + ", ".join(f"{int(k)}s {v:.1%}" for k, v in by.apply(lambda s: (s <= 0.05).mean()).items()))
bad = ev[ok & (dev > 0.5)]
log(f"   firms with at least one mismatch above 50%: {bad.permno.nunique():,} of {ev.permno.nunique():,}; "
    f"share of their announcements that mismatch: {len(bad) / ev[ev.permno.isin(bad.permno)].shape[0]:.1%}")
log.save(RESULTS / "cusip_link_v2.txt")
