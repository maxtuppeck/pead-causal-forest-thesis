"""
Script 29: Diagnostics

Input : results/cate_estimates(_pre,_post).parquet, results/dml_residuals.parquet,
        results/crsp_last_date.parquet (from 28_time_nyse), data/processed/panel_final_v2.parquet
Output: results/diagnostics_v2.txt, results/diagnostics_inference_v2.csv,
        results/diagnostics_bounds_v2.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib_inference import (CLUSTERS, FEATURES, PP, PROCESSED, RESULTS, Log, add_clusters, ate, group_effects,
                          load_estimates, ols_all, quartiles, scale_features)

BLOCK = ["SIZE", "DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
log = Log()
est = load_estimates("cate_estimates.parquet")
d = est["D_res"].to_numpy(float)
y = est["Y_res"].to_numpy(float)


def ci(est_, se_):
    return f"[{(est_ - 1.96 * se_) * PP:+.2f}; {(est_ + 1.96 * se_) * PP:+.2f}]"


def terciles_within(x, groups):
    return x.groupby(groups).transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)).to_numpy() + 1


log("1  INFERENCE UNDER ALTERNATIVE CLUSTERING (t statistics), primary forest residuals")
rows = []
a = ate(est)
rows.append(dict(quantity="forest moment", estimate_pp=a["theta"] * PP, t_hc3=a["t_hc3"],
                 **{f"t_{k}": a[f"t_{k}"] for k in CLUSTERS}))
Zb = scale_features(est, BLOCK)
Zb = (Zb - Zb.mean()) / Zb.std(ddof=0)
ev, evec = np.linalg.eigh(np.corrcoef(Zb.T.to_numpy()))
load = evec[:, np.argmax(ev)]
load = load * np.sign(load[0])
Z = pd.DataFrame({"PC1": Zb.to_numpy() @ load}).join(est[["BM", "ARBRISK", "BETA"]])
Z = (Z - Z.mean()) / Z.std(ddof=0)
p, se, _ = ols_all(y, np.column_stack([d] + [d * Z[c].to_numpy() for c in Z.columns]), est)
rows.append(dict(quantity="size-liquidity component (BLP)", estimate_pp=p[1] * PP, t_hc3=np.nan,
                 **{f"t_{k}": p[1] / se[k][1] for k in CLUSTERS}))
_, g, se_g, con = group_effects(est, quartiles(est["SIZE"]))
rows.append(dict(quantity="SIZE Q1 - Q4", estimate_pp=con["diff"] * PP, t_hc3=np.nan,
                 **{f"t_{k}": con[f"t_{k}"] for k in CLUSTERS}))
tab = pd.DataFrame(rows)
tab.to_csv(RESULTS / "diagnostics_inference_v2.csv", index=False)
log(f"  {'quantity':<34}{'estimate':>9}" + "".join(f"{c:>10}" for c in ["HC3"] + CLUSTERS))
for _, r in tab.iterrows():
    log(f"  {r['quantity']:<34}{r['estimate_pp']:>+9.3f}" +
        "".join(f"{r[k]:>10.1f}" if pd.notna(r[k]) else f"{'':>10}" for k in ["t_hc3"] + [f"t_{c}" for c in CLUSTERS]))
log(f"  block component: first eigenvalue share {ev.max() / ev.sum():.3f}, loadings " +
    ", ".join(f"{f} {l:+.2f}" for f, l in zip(BLOCK, load)))

log("\n2  WITHIN SIZE TERCILES: feature T3 - T1 averaged over size terciles [95% CI, quarter clusters],")
log("   small minus large size tercile (t quarter / two-way), unconditional T3 - T1 for comparison")
st = pd.qcut(est["SIZE"].rank(method="first"), 3, labels=False).to_numpy() + 1
rows = []
for f in ["DOLVOL", "VOL", "TURNOVER", "ILLIQ", "BM", "ARBRISK", "BETA"]:
    ft = terciles_within(est[f], st)
    cell = (st - 1) * 3 + ft
    p, _, cov = ols_all(y, np.column_stack([d * (cell == k) for k in range(1, 10)]), est)
    cs = []
    for s in range(3):
        c = np.zeros(9)
        c[s * 3 + 2], c[s * 3] = 1, -1
        cs.append(c)
    ca, cd = sum(cs) / 3, cs[0] - cs[2]
    av, sa = ca @ p, np.sqrt(ca @ cov["quarter"] @ ca)
    df_, sd_q, sd_tw = cd @ p, np.sqrt(cd @ cov["quarter"] @ cd), np.sqrt(cd @ cov["twoway"] @ cd)
    _, gu, _, cu = group_effects(est, pd.qcut(est[f].rank(method="first"), 3, labels=False).to_numpy() + 1)
    rows.append(dict(feature=f, within_avg_pp=av * PP, ci_lo_pp=(av - 1.96 * sa) * PP, ci_hi_pp=(av + 1.96 * sa) * PP,
                     small_minus_large_pp=df_ * PP, t_quarter=df_ / sd_q, t_twoway=df_ / sd_tw,
                     unconditional_pp=-cu["diff"] * PP, t_unconditional_quarter=-cu["t_quarter"]))
    log(f"  {f:<9} within {av * PP:+.2f} {ci(av, sa)} | small - large {df_ * PP:+.2f} "
        f"(t {df_ / sd_q:.1f} / {df_ / sd_tw:.1f}) | unconditional {-cu['diff'] * PP:+.2f} (t {-cu['t_quarter']:.1f})")
pd.DataFrame(rows).to_csv(RESULTS / "diagnostics_bounds_v2.csv", index=False)

log("\n3  Q1 - Q4 CONTRASTS: pooled quartiles versus quartiles formed within each calendar quarter (t quarter)")
for f in FEATURES:
    _, _, _, c0 = group_effects(est, quartiles(est[f]))
    qw = est.groupby("quarter")[f].transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=False)).to_numpy() + 1
    _, _, _, c1 = group_effects(est, qw)
    log(f"  {f:<9} pooled {c0['diff'] * PP:+.3f} ({c0['t_quarter']:.1f})   within quarter {c1['diff'] * PP:+.3f} "
        f"({c1['t_quarter']:.1f})")

log("\n4  PRE/POST COVID STACKED (each regime with its own forest residuals; firm clusters span both)")
pre, post = load_estimates("cate_estimates_pre.parquet"), load_estimates("cate_estimates_post.parquet")
pre["post"], post["post"] = 0, 1
s = pd.concat([pre, post], ignore_index=True)
ds, po = s["D_res"].to_numpy(float), s["post"].to_numpy()
p, se, cov = ols_all(s["Y_res"], np.column_stack([ds * (po == 0), ds * (po == 1)]), s)
c = np.array([-1.0, 1.0])
log(f"  pre {p[0] * PP:.3f} | post {p[1] * PP:.3f} | post - pre {c @ p * PP:+.3f}")
for k in ["firm", "quarter", "twoway"]:
    sk = np.sqrt(c @ cov[k] @ c)
    log(f"    SE {k:<8} {sk * PP:.3f}  95% CI {ci(c @ p, sk)}")
sq = np.concatenate([quartiles(pre["SIZE"]), quartiles(post["SIZE"])])
X = np.column_stack([ds * ((po == r) & (sq == k)) for r in (0, 1) for k in (1, 4)])
p, se, cov = ols_all(s["Y_res"], X, s)
c = np.array([-1.0, 1.0, 1.0, -1.0])        # (post Q1 - Q4) - (pre Q1 - Q4)
log(f"  SIZE Q1 - Q4 post minus pre {c @ p * PP:+.3f} (t firm {(c @ p) / np.sqrt(c @ cov['firm'] @ c):.2f}, "
    f"t two-way {(c @ p) / np.sqrt(c @ cov['twoway'] @ c):.2f})")

log("\n5  OVERLAP: residual treatment variation by size quartile")
D = est["SUE_BT_decile"].to_numpy(float)
sqf = quartiles(est["SIZE"])
for k in range(1, 5):
    m = sqf == k
    log(f"  Q{k}: Var(D_res)/Var(D) {np.var(d[m]) / np.var(D[m]):.3f} | mean D_res^2 {np.mean(d[m] ** 2):.2f} | "
        f"share of sum D_res^2 {np.sum(d[m] ** 2) / np.sum(d ** 2):.3f}")

log("\n6  DELISTING PROXY: CRSP series ends within 90 calendar days after the announcement (before Dec 2024)")
last = pd.read_parquet(RESULTS / "crsp_last_date.parquet")
rdq = pd.to_datetime(est["rdq"])
ld = est[["permno"]].merge(last, on="permno", how="left")["last_date"]
flag = ((ld > rdq) & (ld <= rdq + pd.Timedelta(days=90)) & (ld < "2024-12-01")).to_numpy()
log(f"  flagged {flag.mean():.4f} of announcements | by size quartile " +
    ", ".join(f"Q{k} {flag[sqf == k].mean():.4f}" for k in range(1, 5)))
for name, keep in [("all", np.ones(len(est), bool)), ("without flagged", ~flag)]:
    sub = est[keep].reset_index(drop=True)
    th = (sub.D_res @ sub.Y_res) / (sub.D_res @ sub.D_res)
    _, g, _, con = group_effects(sub, sqf[keep])
    log(f"  {name:<16} n {keep.sum():,}: theta {th * PP:.3f} | SIZE Q1..Q4 {np.round(g * PP, 3).tolist()} | "
        f"Q1 - Q4 {con['diff'] * PP:+.3f} (t {con['t_quarter']:.1f})")
log(f"  moment among flagged only {(d[flag] @ y[flag]) / (d[flag] @ d[flag]) * PP:.3f} (n {flag.sum():,})")

log("\n7  SELECTIVITY: 14_dml lasso residuals, forest sample versus excluded (SUE_BT available, V incomplete)")
r = pd.read_parquet(RESULTS / "dml_residuals.parquet")
r = add_clusters(r.dropna(subset=["Y_res_lasso", "D_res_SUE_BT_decile_lasso"]).reset_index(drop=True))
r["rdq"] = pd.to_datetime(r["rdq"])
key = est[["permno"]].assign(rdq=pd.to_datetime(est["rdq"]), inn=True).drop_duplicates(["permno", "rdq"])
r = r.merge(key, on=["permno", "rdq"], how="left")
r["inn"] = r["inn"].fillna(False).astype(bool)
pan = pd.read_parquet(PROCESSED / "panel_final_v2.parquet", columns=["permno", "rdq", "SIZE"])
pan["rdq"] = pd.to_datetime(pan["rdq"])
pan = pan.drop_duplicates(["permno", "rdq"])
r = r.merge(pan, on=["permno", "rdq"], how="left")
for name, m in [("in forest sample", r["inn"].to_numpy()), ("excluded", ~r["inn"].to_numpy())]:
    sub = r[m].reset_index(drop=True)
    a = ate(sub, "Y_res_lasso", "D_res_SUE_BT_decile_lasso")
    log(f"  {name:<17} n {m.sum():,}: theta {a['theta'] * PP:.3f} (t quarter {a['t_quarter']:.1f}) | "
        f"median SIZE {sub['SIZE'].median():.2f} | median year {int(sub['rdq'].dt.year.median())}")

log("\n8  TIME-AVERAGED SHARES (size quartiles within each calendar quarter)")
qq = est.groupby("quarter")["SIZE"].transform(lambda x: pd.qcut(x.rank(method="first"), 4, labels=False)) + 1
me = np.exp(est["SIZE"])
t8 = pd.DataFrame({"quarter": est["quarter"], "q": qq, "me": me, "tau": est["cate"]})
sh = t8.groupby(["quarter", "q"])[["me", "tau"]].sum().groupby(level=0).transform(lambda x: x / x.sum())
mes, taus = sh["me"].groupby(level=1).mean(), sh["tau"].groupby(level=1).mean()
log("  mean market-value share: " + ", ".join(f"Q{int(k)} {v:.2%}" for k, v in mes.items()))
log("  mean share of the summed effect: " + ", ".join(f"Q{int(k)} {v:.1%}" for k, v in taus.items()))
log(f"  smaller half: {taus.loc[[1, 2]].sum():.1%} of the effect at {mes.loc[[1, 2]].sum():.2%} of market value")
w = np.sqrt(me.to_numpy())
p, se, _ = ols_all(y * w, (d * w)[:, None], est)
log(f"  value-weighted moment {p[0] * PP:.3f} pp (t firm {p[0] / se['firm'][0]:.1f}, t quarter "
    f"{p[0] / se['quarter'][0]:.1f}, t two-way {p[0] / se['twoway'][0]:.1f})")
wq = np.sqrt((me / t8.groupby("quarter")["me"].transform("sum")).to_numpy())
p, se, _ = ols_all(y * wq, (d * wq)[:, None], est)
log(f"  value-weighted, weights normalized within quarter {p[0] * PP:.3f} pp (t quarter {p[0] / se['quarter'][0]:.1f}, "
    f"t two-way {p[0] / se['twoway'][0]:.1f})")

log("\n9  PORTFOLIO VIEW: quarterly D10 - D1 mean CAR[2,61], raw SUE_BT sorts, mean over quarters (Newey-West, 2 lags)")
pan = pd.read_parquet(PROCESSED / "panel_final_v2.parquet", columns=["permno", "rdq", "SIZE", "CAR_2_61", "SUE_BT_decile"])
pan = pan.dropna(subset=["SUE_BT_decile", "CAR_2_61", "SIZE"])
pan["q"] = pd.to_datetime(pan["rdq"]).dt.to_period("Q")
pan["me"] = np.exp(pan["SIZE"])


def spread(g, vw):
    out = {}
    for k in (1, 10):
        x = g[g["SUE_BT_decile"] == k]
        if len(x) == 0:
            return np.nan
        out[k] = np.average(x["CAR_2_61"], weights=x["me"]) if vw else x["CAR_2_61"].mean()
    return out[10] - out[1]


for vw in (False, True):
    sp = pan.groupby("q").apply(lambda g: spread(g, vw)).dropna()
    rr = sm.OLS(sp.to_numpy(), np.ones(len(sp))).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    log(f"  {'VW' if vw else 'EW'}: {rr.params[0] * 100:.2f} pp over 60 days (t {rr.tvalues[0]:.1f}), {len(sp)} quarters")
dm = pan.groupby(["q", "SUE_BT_decile"])["CAR_2_61"].mean().groupby(level=1).mean() * 100
xk = dm.index.to_numpy(float)
b = np.polyfit(xk, dm.to_numpy(), 1)
fit = np.polyval(b, xk)
r2 = 1 - np.sum((dm.to_numpy() - fit) ** 2) / np.sum((dm.to_numpy() - dm.mean()) ** 2)
log("  EW mean CAR by decile (pp, mean over quarters): " + " / ".join(f"{v:.2f}" for v in dm))
log(f"  linear fit {b[0]:.3f} pp per decile, R2 {r2:.3f}; D10 - D1 {dm.iloc[-1] - dm.iloc[0]:.2f} pp against "
    f"9 x slope {9 * b[0]:.2f} pp")
log.save(RESULTS / "diagnostics_v2.txt")
