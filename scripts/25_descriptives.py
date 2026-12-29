"""
Script 25: descriptive statistics of Chapter 4 and Appendix B (on panel_final_v2).
"""
import numpy as np, pandas as pd
from lib_inference import RESULTS, PROCESSED, Log
log = Log()
cols = ["CAR_2_61", "SUE_BT", "SUE_BT_decile", "SUE", "SUE_decile", "EAR_decile", "PASTRET", "REPLAG", "SAMEFIS",
        "SIZE", "BETA", "BM", "ILLIQ", "ARBRISK", "DOLVOL", "VOL", "TURNOVER", "permno", "rdq"]
p = pd.read_parquet(PROCESSED / "panel_final_v2.parquet", columns=cols)
log(f"panel: n {len(p):,} firms {p.permno.nunique():,} {pd.to_datetime(p.rdq).min().date()} - {pd.to_datetime(p.rdq).max().date()}")
# GFD tvol is 100 x shares traded (unit check: script 34, results/calibration_size_v2.txt, section 3)
scale = {"ARBRISK": 1e4, "DOLVOL": 1e-6, "VOL": 1e-8}
for c in cols[:-2]:
    x = p[c].dropna() * scale.get(c, 1)
    log(f"{c:<14} N {len(x):>8,} mean {x.mean():>10.4f} sd {x.std():>10.4f} p25 {x.quantile(.25):>10.4f} "
        f"med {x.median():>10.4f} p75 {x.quantile(.75):>10.4f} min {x.min():>10.4f} max {x.max():>10.4f}")
r = pd.to_datetime(p.rdq)
log(f"pre/post in panel: {(r < '2020-03-01').sum():,} / {(r >= '2020-03-01').sum():,}")
log(f"quarters in panel: {r.dt.to_period('Q').nunique()}")
log("\nH&S interactions:\n" + pd.read_csv(RESULTS / "hs_interactions_v2.csv").to_string())
log("\nleaf sizes:\n" + pd.read_csv(RESULTS / "leafsize_v2.csv").to_string())
log("\nheterogeneity robustness:\n" + pd.read_csv(RESULTS / "heterogeneity_robustness_v2.csv").to_string())
log.save(RESULTS / "table_numbers_v2.txt")
