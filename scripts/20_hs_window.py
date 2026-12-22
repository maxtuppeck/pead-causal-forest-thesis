"""
Script 20: Results restricted to the sample window of Hansen and Siggaard (2024)

Input : results/dml_residuals.parquet, results/marketmodel/dml_residuals.parquet,
        results/cate_estimates.parquet
Output: results/hs_window_v2.csv, results/hs_window_v2.txt
"""
import pandas as pd

from lib_inference import RESULTS, Log, add_clusters, ate, blp, load_estimates

LO, HI = pd.Timestamp("1984-04-01"), pd.Timestamp("2020-03-31")
log = Log()
rows = []


def window(df):
    return df[(df["rdq"] >= LO) & (df["rdq"] <= HI)].reset_index(drop=True)


for panel, file in [("market-adjusted", "dml_residuals.parquet"),
                    ("market-model", "marketmodel/dml_residuals.parquet")]:
    if not (RESULTS / file).exists():
        log(f"{panel}: {file} not found, skipped"); continue
    res = add_clusters(pd.read_parquet(RESULTS / file))
    res["rdq"] = pd.to_datetime(res["rdq"])
    for spec, ycol, dcol in [("Lasso", "Y_res_lasso", "D_res_SUE_BT_decile_lasso"),
                             ("RF", "Y_res_rf", "D_res_SUE_BT_decile_rf")]:
        full = res.dropna(subset=[ycol, dcol]).reset_index(drop=True)
        for sample, df in [("full", full), ("hs_window", window(full))]:
            r = ate(df, ycol, dcol)
            r.update(kind="ATE", panel=panel, spec=spec, sample=sample, variable="ATE",
                     firms=df["permno"].nunique(), quarters=df["quarter"].nunique())
            rows.append(r)
            log(f"ATE {panel:<16}{spec:<6}{sample:<10} n {r['n']:>8,} theta {r['theta']:+.5f} "
                f"t 2way {r['t_twoway']:6.2f}")

if (RESULTS / "cate_estimates.parquet").exists():
    est = load_estimates("cate_estimates.parquet")
    est["rdq"] = pd.to_datetime(est["rdq"])
    for sample, df in [("full", est), ("hs_window", window(est))]:
        t = blp(df)
        for _, r in t.iterrows():
            rows.append(dict(kind="BLP", panel="market-adjusted", spec="forest", sample=sample,
                             n=len(df), **{k: r[k] for k in t.columns}))
        log(f"BLP {sample:<10} n {len(df):>8,} | ATE t 2way {t.loc[0, 't_twoway']:.2f} | "
            f"SIZE coef {t.loc[t.variable == 'SIZE', 'coef'].item() * 100:+.4f} pp, "
            f"t 2way {t.loc[t.variable == 'SIZE', 't_twoway'].item():.2f}")
        log(f"     forest mean tau {df['cate'].mean():+.6f}, share > 0 {(df['cate'] > 0).mean():.3f}")

pd.DataFrame(rows).to_csv(RESULTS / "hs_window_v2.csv", index=False)
log.save(RESULTS / "hs_window_v2.txt")
print(f"\n-> {RESULTS / 'hs_window_v2.csv'}")
