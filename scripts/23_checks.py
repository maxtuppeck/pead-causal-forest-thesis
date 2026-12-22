"""
Script 23: Checks behind the argument of Chapters 5 and 6

Input : results/cate_estimates*.parquet, marketmodel_cf/cate_estimates.parquet,
        dml_residuals.parquet, marketmodel/dml_residuals.parquet,
        data/processed/panel_final_v2(_ALPHA).parquet (selected columns)
Output: results/pruefung_v2.txt, results/pruefung_v2_*.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from lib_inference import (RESULTS, PROCESSED, FEATURES, PP, Log, add_clusters, ate, blp, calibration,
                          group_effects, holm, load_estimates, ols_all, quartiles, scale_features)

log = Log()
BLOCK = ["SIZE", "DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
OTHER = ["BM", "ARBRISK", "BETA"]


def terciles(x):
    return pd.qcut(pd.Series(x).rank(method="first"), 3, labels=False).to_numpy() + 1


def wald(params, cov, idx):
    b = params[idx]; V = cov[np.ix_(idx, idx)]
    w = float(b @ np.linalg.solve(V, b))
    return w, len(idx), float(stats.chi2.sf(w, len(idx)))


def blp_full(df, Z, ycol="Y_res", dcol="D_res"):
    """BLP on given (already transformed) features; returns params, se, cov, names."""
    Zs = (Z - Z.mean()) / Z.std(ddof=0)
    d = df[dcol].to_numpy(float)
    X = np.column_stack([d] + [d * Zs[c].to_numpy() for c in Zs.columns])
    p, se, cov = ols_all(df[ycol], X, df)
    return p, se, cov, ["ATE"] + list(Zs.columns)


def fmt_blp(p, se, names, keys=("firm", "quarter", "twoway")):
    out = []
    for i, n in enumerate(names):
        out.append(f"    {n:<9}{p[i] * PP:+8.4f}  " + "  ".join(f"t {k[:4]} {p[i] / se[k][i]:+6.2f}" for k in keys))
    return "\n".join(out)


full = load_estimates("cate_estimates.parquet")
pre = load_estimates("cate_estimates_pre.parquet")
post = load_estimates("cate_estimates_post.parquet")
mm = load_estimates("marketmodel_cf/cate_estimates.parquet")
SAMPLES = {"full": full, "pre": pre, "post": post, "market_model": mm}

log("A  PIPELINE CHECKS")
dres = pd.read_parquet(RESULTS / "dml_residuals.parquet", columns=["permno", "rdq", "fold"])
for n, df in SAMPLES.items():
    nf = df.groupby("permno")["fold"].nunique().max()
    w = df["D_res"] ** 2
    top_firm = (w.groupby(df["permno"]).sum() / w.sum()).sort_values(ascending=False)
    top_obs = np.sort(w.to_numpy())[::-1]
    contrib = (df["D_res"] * df["Y_res"]).abs()
    log(f"  {n:<13} n {len(df):,} | folds per firm max {nf} | top firm share of sum D_res^2 "
        f"{top_firm.iloc[0]:.4f} (permno {top_firm.index[0]}), top 10 firms {top_firm.iloc[:10].sum():.4f} | "
        f"top 100 obs {top_obs[:100].sum() / w.sum():.4f} | max |D_res| {df['D_res'].abs().max():.2f} | "
        f"top 100 obs share of |D*Y| {np.sort(contrib.to_numpy())[::-1][:100].sum() / contrib.sum():.4f}")
m = full[["permno", "fold"]].drop_duplicates().merge(dres[["permno", "fold"]].drop_duplicates(), on="permno",
                                                     suffixes=("_cf", "_dml"))
log(f"  fold assignment forest vs 14_dml identical for {np.mean(m.fold_cf == m.fold_dml):.4f} of firms")
for n, df in SAMPLES.items():
    t = calibration(df, df["cate_oob"]).set_index("variable")
    log(f"  OOB calibration {n:<13} slope {t.loc['slope', 'coef']:.3f} (t qtr {t.loc['slope', 't_quarter']:.2f}, "
        f"t 2way {t.loc['slope', 't_twoway']:.2f}) | H0 slope = 1: t qtr "
        f"{(t.loc['slope', 'coef'] - 1) / t.loc['slope', 'se_quarter']:+.2f}")

log("\nB  BEST LINEAR PROJECTION ON THE LOG SCALE (pp per decile per SD)")
rows = []
for n, df in SAMPLES.items():
    Z = scale_features(df)
    p, se, cov, names = blp_full(df, Z)
    log(f"  {n} (n {len(df):,})")
    log(fmt_blp(p, se, names))
    for k in ["quarter", "twoway"]:
        pv = holm(pd.Series([2 * stats.norm.sf(abs(p[i] / se[k][i])) for i in range(1, 9)]))
        log(f"    Holm-adjusted p ({k}): " + ", ".join(f"{f} {v:.3f}" for f, v in zip(FEATURES, pv)))
    for lab, sub in [("block (size + liquidity, 5)", BLOCK), ("liquidity beyond size (4)", BLOCK[1:]),
                     ("BM, ARBRISK, BETA (3)", OTHER), ("all eight", FEATURES)]:
        idx = [names.index(f) for f in sub]
        res = []
        for k in ["quarter", "twoway"]:
            w, dfree, pv = wald(p, cov[k], idx)
            res.append(f"{k} chi2({dfree}) = {w:7.1f}, p = {pv:.2g}")
        log(f"    Wald {lab:<28}: " + " | ".join(res))
    for i, nm in enumerate(names):
        rows.append(dict(sample=n, variable=nm, coef_pp=p[i] * PP, t_firm=p[i] / se["firm"][i],
                         t_quarter=p[i] / se["quarter"][i], t_twoway=p[i] / se["twoway"][i]))
pd.DataFrame(rows).to_csv(RESULTS / "pruefung_v2_blp_log.csv", index=False)

# principal component of the block
Zb = scale_features(full, BLOCK)
Zb = (Zb - Zb.mean()) / Zb.std(ddof=0)
evals, evecs = np.linalg.eigh(np.corrcoef(Zb.T.to_numpy()))
order = np.argsort(evals)[::-1]; evals, evecs = evals[order], evecs[:, order]
load = evecs[:, 0] * np.sign(evecs[0, 0])
log(f"\n  Size/liquidity block, log scale: eigenvalues {np.round(evals, 2)}; PC1 explains {evals[0] / evals.sum():.1%}; "
    f"loadings " + ", ".join(f"{f} {l:+.2f}" for f, l in zip(BLOCK, load)))
for n, df in SAMPLES.items():
    Zb_n = scale_features(df, BLOCK); Zb_n = (Zb_n - Zb.mean().values * 0 - Zb_n.mean()) / Zb_n.std(ddof=0)
    Z = pd.concat([pd.Series(Zb_n.to_numpy() @ load, name="PC1_SIZELIQ", index=df.index), df[OTHER]], axis=1)
    p, se, cov, names = blp_full(df, Z)
    log(f"  BLP with PC1 of the block, {n}:")
    log(fmt_blp(p, se, names))

# collinearity on the log scale
Vs = scale_features(full)
Zs = (Vs - Vs.mean()) / Vs.std(ddof=0)
C = np.corrcoef(Zs.T.to_numpy())
vif = dict(zip(FEATURES, np.diag(np.linalg.inv(C))))
log("\n  Pearson correlation on the log scale:")
log(pd.DataFrame(C, index=FEATURES, columns=FEATURES).to_string(float_format=lambda v: f"{v:+.2f}"))
log("  VIF log scale: " + ", ".join(f"{f} {v:.1f}" for f, v in vif.items()))
Vr = full[FEATURES].rank(pct=True)
Cr = np.corrcoef(((Vr - Vr.mean()) / Vr.std()).T.to_numpy())
log("  VIF ranks:     " + ", ".join(f"{f} {v:.1f}" for f, v in zip(FEATURES, np.diag(np.linalg.inv(Cr)))))
Vl = full[FEATURES].astype(float)
Cl = np.corrcoef(((Vl - Vl.mean()) / Vl.std()).T.to_numpy())
log("  VIF levels:    " + ", ".join(f"{f} {v:.1f}" for f, v in zip(FEATURES, np.diag(np.linalg.inv(Cl)))))
log("  Scale sensitivity of the full-sample BLP (coef pp, t qtr):")
for lab, Z in [("levels", full[FEATURES].astype(float)), ("log", scale_features(full)), ("ranks", Vr)]:
    p, se, cov, names = blp_full(full, Z)
    log(f"    {lab:<7}" + " ".join(f"{nm} {p[i] * PP:+.3f}({p[i] / se['quarter'][i]:+.1f})" for i, nm in enumerate(names[1:], 1)))

log("\nC  WHAT THE FOREST ADDS TO A LINEAR PROJECTION")
tau = full["cate_oob"].to_numpy()
var_tau = tau.var()


def r2_of(X):
    X = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X, tau, rcond=None)
    return 1 - (tau - X @ b).var() / var_tau


Zl = scale_features(full); Zl = ((Zl - Zl.mean()) / Zl.std(ddof=0)).to_numpy()
pc1 = Zl[:, :5] @ load
qd = np.column_stack([(quartiles(full[f]) == q).astype(float) for f in FEATURES for q in (2, 3, 4)])
dd = np.column_stack([(pd.qcut(full[f].rank(method="first"), 10, labels=False) == q).astype(float)
                      for f in FEATURES for q in range(1, 10)])
inter = np.column_stack([Zl[:, i] * Zl[:, j] for i in range(8) for j in range(i + 1, 8)])
sq = Zl ** 2
log(f"  Var(OOB tau) explained by: SIZE alone {r2_of(Zl[:, [0]]):.3f} | PC1 block {r2_of(pc1[:, None]):.3f} | "
    f"8 features linear {r2_of(Zl):.3f} | + squares {r2_of(np.column_stack([Zl, sq])):.3f} | "
    f"+ squares + pairwise interactions {r2_of(np.column_stack([Zl, sq, inter])):.3f} | "
    f"quartile dummies (additive) {r2_of(qd):.3f} | decile dummies (additive) {r2_of(dd):.3f} | "
    f"decile dummies + pairwise linear interactions {r2_of(np.column_stack([dd, inter])):.3f}")
# curvature in size
for n, df in [("full", full), ("pre", pre), ("post", post)]:
    s = (df["SIZE"] - df["SIZE"].mean()) / df["SIZE"].std(ddof=0)
    p, se, cov, names = blp_full(df, pd.DataFrame({"SIZE": s, "SIZE_SQ": s ** 2 - 1}))
    log(f"  Curvature {n:<5}: SIZE {p[1] * PP:+.3f} (t qtr {p[1] / se['quarter'][1]:+.2f}), "
        f"SIZE^2 {p[2] * PP:+.3f} (t qtr {p[2] / se['quarter'][2]:+.2f})")
dec = pd.qcut(full["SIZE"].rank(method="first"), 10, labels=False).to_numpy() + 1
lv, pr, se, con = group_effects(full, dec)
log("  Effect by SIZE decile (pp, SE qtr): " + ", ".join(f"D{int(l)} {p * PP:+.2f}({s * PP:.2f})"
                                                        for l, p, s in zip(lv, pr, se["quarter"])))
log(f"  Forest tau by SIZE quartile (mean, share < 0.30 pp, share > 0): " + "; ".join(
    f"Q{q} {full['cate'][quartiles(full['SIZE']) == q].mean() * PP:.2f}, "
    f"{(full['cate'][quartiles(full['SIZE']) == q] * PP < 0.30).mean():.2f}, "
    f"{(full['cate'][quartiles(full['SIZE']) == q] > 0).mean():.2f}" for q in (1, 2, 3, 4)))
lowmode = full["cate"] * PP < 0.30
log(f"  Lower mode (tau < 0.30 pp, {lowmode.mean():.1%} of obs): median SIZE {full.SIZE[lowmode].median():.2f} vs "
    f"{full.SIZE[~lowmode].median():.2f}; median log ILLIQ {np.log(full.ILLIQ[lowmode]).median():.2f} vs "
    f"{np.log(full.ILLIQ[~lowmode]).median():.2f}; median BETA {full.BETA[lowmode].median():.2f} vs {full.BETA[~lowmode].median():.2f}")

log("\nD  CONDITIONAL ON SIZE: DOUBLE SORTS (size tercile x feature tercile), orthogonal moment, pp")
rows = []
st = terciles(full["SIZE"])
for f in FEATURES[1:]:
    ft = np.zeros(len(full), int)
    for s in (1, 2, 3):            # feature terciles within each size tercile
        msk = st == s
        ft[msk] = terciles(full.loc[msk, f])
    cell = st * 10 + ft
    levels = np.array(sorted(np.unique(cell)))
    d = full["D_res"].to_numpy(float)
    X = np.column_stack([d * (cell == c) for c in levels])
    p, se, cov = ols_all(full["Y_res"], X, full)
    idx = {c: i for i, c in enumerate(levels)}
    parts, cs = [], []
    for s in (1, 2, 3):
        c = np.zeros(len(levels)); c[idx[s * 10 + 3]], c[idx[s * 10 + 1]] = 1, -1
        cs.append(c)
        val = c @ p; sq_ = np.sqrt(c @ cov["quarter"] @ c)
        parts.append(f"S{s}: {p[idx[s*10+1]] * PP:.2f}/{p[idx[s*10+2]] * PP:.2f}/{p[idx[s*10+3]] * PP:.2f} "
                     f"T3-T1 {val * PP:+.2f} (t {val / sq_:+.1f})")
        rows.append(dict(feature=f, size_tercile=s, t1=p[idx[s*10+1]] * PP, t2=p[idx[s*10+2]] * PP,
                         t3=p[idx[s*10+3]] * PP, diff=val * PP, t_quarter=val / sq_))
    cavg = sum(cs) / 3
    val = cavg @ p
    log(f"  {f:<9} " + " | ".join(parts) + f" || avg within-size T3-T1 {val * PP:+.2f} "
        f"(t qtr {val / np.sqrt(cavg @ cov['quarter'] @ cavg):+.2f}, t 2way {val / np.sqrt(cavg @ cov['twoway'] @ cavg):+.2f})")
    rows.append(dict(feature=f, size_tercile=0, diff=val * PP, t_quarter=val / np.sqrt(cavg @ cov['quarter'] @ cavg)))
pd.DataFrame(rows).to_csv(RESULTS / "pruefung_v2_double_sorts.csv", index=False)

log("\nE  REGIMES AND DECADES")
for f in FEATURES:
    _, _, sp, cp = group_effects(pre, quartiles(pre[f]))
    _, _, so, co = group_effects(post, quartiles(post[f]))
    dlt = co["diff"] - cp["diff"]; sed = np.sqrt(co["se_quarter"] ** 2 + cp["se_quarter"] ** 2)
    log(f"  {f:<9} Q1-Q4 pre {cp['diff'] * PP:+.3f} post {co['diff'] * PP:+.3f} | post - pre {dlt * PP:+.3f} "
        f"(SE qtr {sed * PP:.3f}, t {dlt / sed:+.2f}, 95% CI [{(dlt - 1.96 * sed) * PP:+.2f}; {(dlt + 1.96 * sed) * PP:+.2f}])")
pp_, ps_, _, _ = blp_full(pre, scale_features(pre))
po_, pos_, _, _ = blp_full(post, scale_features(post))
d1 = po_[1] - pp_[1]; s1 = np.sqrt(ps_["quarter"][1] ** 2 + pos_["quarter"][1] ** 2)
log(f"  BLP SIZE (log scale) pre {pp_[1] * PP:+.3f} post {po_[1] * PP:+.3f}, difference {d1 * PP:+.3f} (t qtr {d1 / s1:+.2f})")
# decades in the full forest
yr = pd.to_datetime(full["rdq"]).dt.year
bins = [(1974, 1989), (1990, 2004), (2005, 2019), (2020, 2024)]
for a, b in bins:
    df = full[(yr >= a) & (yr <= b)].reset_index(drop=True)
    r = ate(df)
    _, _, _, con = group_effects(df, quartiles(df["SIZE"]))
    log(f"  {a}-{b}: n {len(df):,} | theta {r['theta'] * PP:+.3f} (t qtr {r['t_quarter']:.2f}) | "
        f"SIZE Q1-Q4 {con['diff'] * PP:+.3f} (t qtr {con['t_quarter']:.2f}) | mean tau {df['cate'].mean() * PP:.3f}")

log("\nF  SURPRISE MEASURES BY SIZE QUARTILE")
pan = pd.read_parquet(PROCESSED / "panel_final_v2.parquet",
                      columns=["permno", "rdq", "SUE_BT_decile", "EAR_decile", "EAR", "EARET", "CAR_2_61", "PASTRET"])
pan["rdq"] = pd.to_datetime(pan["rdq"])
f2 = full[["permno", "rdq", "SIZE", "ILLIQ"]].copy(); f2["rdq"] = pd.to_datetime(f2["rdq"])
pf = f2.merge(pan, on=["permno", "rdq"], how="left")
pf["sq"] = quartiles(pf["SIZE"])
for q in (1, 2, 3, 4):
    g = pf[pf.sq == q].dropna(subset=["SUE_BT_decile", "EAR_decile"])
    rho = stats.spearmanr(g.SUE_BT_decile, g.EAR_decile).correlation
    hi = g[g.SUE_BT_decile >= 9]; lo = g[g.SUE_BT_decile <= 2]
    log(f"  Q{q}: Spearman(SUE_BT dec, EAR dec) {rho:.3f} | sd EAR {g.EAR.std() * PP:.2f} pp | "
        f"mean EAR D9-10 minus D1-2 {(hi.EAR.mean() - lo.EAR.mean()) * PP:+.2f} pp | "
        f"share EAR decile >= 9 among SUE_BT D1-2 {(lo.EAR_decile >= 9).mean():.3f}")
# effects by size quartile, 14_dml residuals (lasso)
dr = pd.read_parquet(RESULTS / "dml_residuals.parquet")
dr["rdq"] = pd.to_datetime(dr["rdq"])
dd_ = add_clusters(dr.merge(f2, on=["permno", "rdq"], how="inner"))
dd_["sq"] = quartiles(dd_["SIZE"])
for meas in ["SUE_BT_decile", "EAR_decile"]:
    sub = dd_.dropna(subset=[f"D_res_{meas}_lasso", "Y_res_lasso"]).reset_index(drop=True)
    lv, pr, se, con = group_effects(sub, sub["sq"], ycol="Y_res_lasso", dcol=f"D_res_{meas}_lasso")
    log(f"  {meas:<14} by size quartile (pp): " + ", ".join(f"Q{int(l)} {p * PP:+.3f}" for l, p in zip(lv, pr))
        + f" | Q1-Q4 {con['diff'] * PP:+.3f} (t qtr {con['t_quarter']:.2f})")
# SUE_BT and EAR jointly
for q in (1, 4):
    sub = dd_[(dd_.sq == q)].dropna(subset=["D_res_SUE_BT_decile_lasso", "D_res_EAR_decile_lasso"]).reset_index(drop=True)
    X = sub[["D_res_SUE_BT_decile_lasso", "D_res_EAR_decile_lasso"]].to_numpy()
    p, se, cov = ols_all(sub["Y_res_lasso"], X, sub)
    log(f"  joint Q{q}: SUE_BT {p[0] * PP:+.3f} (t qtr {p[0] / se['quarter'][0]:.2f}), EAR {p[1] * PP:+.3f} (t qtr {p[1] / se['quarter'][1]:.2f})")

log("\nG  OUTCOME DEFINITION")
for f in FEATURES:
    _, _, _, ca = group_effects(full, quartiles(full[f]))
    _, _, _, cm = group_effects(mm, quartiles(mm[f]))
    log(f"  {f:<9} Q1-Q4 market-adjusted {ca['diff'] * PP:+.3f} (t qtr {ca['t_quarter']:.1f}) | "
        f"market model {cm['diff'] * PP:+.3f} (t qtr {cm['t_quarter']:.1f})")
log(f"  corr(tau market-adjusted, tau market model) = {np.corrcoef(full['cate'], mm['cate'])[0, 1]:.3f} "
    f"(same rows: {bool((full['permno'].values == mm['permno'].values).all())})")
pa = pd.read_parquet(PROCESSED / "panel_final_v2_ALPHA.parquet", columns=["permno", "rdq", "CAR_2_61"])
pa["rdq"] = pd.to_datetime(pa["rdq"])
g = pan.merge(pa, on=["permno", "rdq"], suffixes=("_adj", "_mm"))
g["gap"] = g["CAR_2_61_adj"] - g["CAR_2_61_mm"]
g = g.dropna(subset=["gap", "SUE_BT_decile"])
log(f"  gap CAR_adj - CAR_mm: mean {g.gap.mean() * PP:+.2f} pp, Spearman with PASTRET "
    f"{stats.spearmanr(g.gap, g.PASTRET, nan_policy='omit').correlation:+.3f}, with SUE_BT decile "
    f"{stats.spearmanr(g.gap, g.SUE_BT_decile).correlation:+.3f}")
log("  mean gap by SUE_BT decile (pp): " + ", ".join(f"D{int(k)} {v * PP:+.2f}" for k, v in g.groupby("SUE_BT_decile").gap.mean().items()))
log("  mean PASTRET by SUE_BT decile (pp): " + ", ".join(f"D{int(k)} {v * PP:+.1f}" for k, v in g.groupby("SUE_BT_decile").PASTRET.mean().items()))
r_adj = pd.read_parquet(RESULTS / "dml_residuals.parquet", columns=["permno", "rdq", "Y_res_lasso", "D_res_SUE_BT_decile_lasso"])
r_mm = pd.read_parquet(RESULTS / "marketmodel/dml_residuals.parquet", columns=["permno", "rdq", "Y_res_lasso"])
rr = add_clusters(r_adj.merge(r_mm, on=["permno", "rdq"], suffixes=("_adj", "_mm")).dropna())
rr["gap_res"] = rr["Y_res_lasso_adj"] - rr["Y_res_lasso_mm"]
r = ate(rr, ycol="gap_res", dcol="D_res_SUE_BT_decile_lasso")
log(f"  theta on the residualized gap (Lasso): {r['theta'] * PP:+.3f} pp (t qtr {r['t_quarter']:.2f})")

log("\nH  WHERE THE DRIFT SITS (full CATE sample)")
q = quartiles(full["SIZE"])
me = np.exp(full["SIZE"])
tot_me = me.sum()
for k in (1, 2, 3, 4):
    m_ = q == k
    log(f"  size Q{k}: median ME {np.median(me[m_]):,.0f} (units of SIZE), share of aggregate ME {me[m_].sum() / tot_me:.3%}, "
        f"median ILLIQ {full.ILLIQ[m_].median():.3f}, median DOLVOL {full.DOLVOL[m_].median():,.0f}, "
        f"mean tau {full.cate[m_].mean() * PP:.3f} pp, share of sum tau {full.cate[m_].sum() / full.cate.sum():.1%}")

log.save(RESULTS / "pruefung_v2.txt")
print("\n-> results/pruefung_v2.txt")
