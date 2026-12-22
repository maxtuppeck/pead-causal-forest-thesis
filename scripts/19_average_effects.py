"""
Script 19: Average effects under dependence

Input : results/dml_residuals.parquet, results/marketmodel/dml_residuals.parquet,
        results/cate_estimates.parquet, results/marketmodel_cf/cate_estimates.parquet
Output: results/dml_clustered_se_v2.csv, results/dml_clustered_se_v2.txt
"""
import pandas as pd

from lib_inference import RESULTS, Log, add_clusters, ate, load_estimates

TREATS = ["SUE_BT_decile", "SUE_decile", "SUE_SD", "EAR_decile"]
PANELS = {"market-adjusted": "dml_residuals.parquet",
          "market-model": "marketmodel/dml_residuals.parquet"}

log = Log()
rows = []
for panel, file in PANELS.items():
    if not (RESULTS / file).exists():
        log(f"{panel}: {file} not found, skipped")
        continue
    res = add_clusters(pd.read_parquet(RESULTS / file))
    for spec, ycol in [("Lasso", "Y_res_lasso"), ("RF", "Y_res_rf")]:
        for t in TREATS:
            dcol = f"D_res_{t}_{spec.lower()}"
            if dcol not in res.columns:
                continue
            df = res.dropna(subset=[ycol, dcol]).reset_index(drop=True)
            r = ate(df, ycol, dcol)
            r.update(panel=panel, source="14_dml", spec=spec, treatment=t,
                     firms=df["permno"].nunique(), quarters=df["quarter"].nunique())
            rows.append(r)

for panel, file in [("market-adjusted", "cate_estimates.parquet"),
                    ("market-model", "marketmodel_cf/cate_estimates.parquet")]:
    if (RESULTS / file).exists():
        df = load_estimates(file)
        r = ate(df)
        r.update(panel=panel, source="16_causal_forest forest residuals", spec="RF/Lasso", treatment="SUE_BT_decile",
                 firms=df["permno"].nunique(), quarters=df["quarter"].nunique())
        rows.append(r)

out = pd.DataFrame(rows)
front = ["panel", "source", "spec", "treatment", "n", "firms", "quarters", "theta"]
out = out[front + [c for c in out.columns if c not in front]]
out.to_csv(RESULTS / "dml_clustered_se_v2.csv", index=False)
for _, r in out.iterrows():
    log(f"{r['panel']:<16}{r['source']:<24}{r['spec']:<9}{r['treatment']:<14} n {r['n']:>8,} "
        f"theta {r['theta']:+.5f}  t: HC3 {r['t_hc3']:6.2f} firm {r['t_firm']:6.2f} qtr {r['t_quarter']:6.2f} "
        f"2way {r['t_twoway']:6.2f} half {r['t_halfyear']:6.2f} year {r['t_year']:6.2f}")
log.save(RESULTS / "dml_clustered_se_v2.txt")
print(f"\n-> {RESULTS / 'dml_clustered_se_v2.csv'}")
