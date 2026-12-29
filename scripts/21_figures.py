"""
Script 21: Numbers and figures

Input : results/cate_estimates.parquet, cate_estimates_pre.parquet,
        cate_estimates_post.parquet, cate_blp_v2.csv (script 18_blp)
Output: results/numbers_v2.txt and csv files; figures/figA..figD (.pdf, .png)
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from lib_inference import (ROOT, RESULTS, FEATURES, LABELS, PP, Log, ate, blp, calibration, scale_features,
                          group_effects, load_estimates, ols_all, quartiles, add_clusters)

OUT = RESULTS.parent / ("figures" if RESULTS.name == "results" else "figures_test")
OUT.mkdir(exist_ok=True)
log = Log()
full = load_estimates("cate_estimates.parquet")
pre = load_estimates("cate_estimates_pre.parquet")
post = load_estimates("cate_estimates_post.parquet")

log("1. CALIBRATION: Y_res on D_res and D_res x (tau - mean tau), forest residuals")
for name, col in [("in-sample tau", "cate"), ("out-of-bag tau", "cate_oob")]:
    c = calibration(full, full[col])
    s = c.iloc[1]
    log(f"  {name:<15} slope {s['coef']:7.3f}  t firm {s['t_firm']:6.2f}  t qtr {s['t_quarter']:6.2f}  "
        f"t 2way {s['t_twoway']:6.2f} | mean {c.iloc[0]['coef'] * PP:.3f} pp (t 2way {c.iloc[0]['t_twoway']:.2f})")
log(f"  corr(in-sample, out-of-bag) = {np.corrcoef(full.cate, full.cate_oob)[0, 1]:.3f}")
g5 = pd.qcut(full["cate_oob"].rank(method="first"), 5, labels=False).to_numpy() + 1
lv, gp, gse, con = group_effects(full, g5)
pred5 = full.groupby(g5)["cate_oob"].mean().to_numpy() * PP
log("  Sorted groups by OOB quintile (pp): group, mean OOB prediction, realized effect, SE (quarter)")
for k in range(5):
    log(f"    G{k + 1}  {pred5[k]:+.3f}  {gp[k] * PP:+.3f}  {gse['quarter'][k] * PP:.3f}")
log(f"  G5 - G1 realized {-con['diff'] * PP:+.3f} pp, t qtr {-con['t_quarter']:.2f}, t firm {-con['t_firm']:.2f}, "
    f"t 2way {-con['t_twoway']:.2f}")
log(f"  tau: mean {full.cate.mean() * PP:+.3f} pp, sd {full.cate.std() * PP:.3f}, share > 0 "
    f"{(full.cate > 0).mean():.1%}, share < 0 {(full.cate < 0).mean():.1%}")
pd.DataFrame({"group": lv, "forest_oob_mean_pp": pred5, "realized_pp": gp * PP,
              "se_quarter_pp": gse["quarter"] * PP}).to_csv(RESULTS / "figA_sorted_groups.csv", index=False)


# Group effects by feature quartile
def quartile_effects(df, f):
    q = quartiles(df[f])
    lv, g, se, con = group_effects(df, q)
    forest = df.groupby(q)["cate"].mean().to_numpy() * PP
    return g * PP, {k: v * PP for k, v in se.items()}, con, forest


log("\n2. GROUP EFFECTS BY FEATURE QUARTILE, full sample (pp per decile)")
log(f"{'feature':<9}   Q1      Q2      Q3      Q4    Q1-Q4  t qtr  t firm  t 2way | forest Q1..Q4")
rowsB = []
for f in FEATURES:
    g, se, con, forest = quartile_effects(full, f)
    log(f"{f:<9} " + " ".join(f"{v:+.3f}" for v in g) + f"  {con['diff'] * PP:+.3f}  "
        f"{con['t_quarter']:5.2f}  {con['t_firm']:5.2f}  {con['t_twoway']:5.2f} | "
        + " ".join(f"{v:+.3f}" for v in forest))
    for k in range(4):
        rowsB.append(dict(feature=f, quartile=f"Q{k + 1}", gate_pp=g[k], se_quarter_pp=se["quarter"][k],
                          se_firm_pp=se["firm"][k], forest_mean_pp=forest[k]))
    rowsB.append(dict(feature=f, quartile="Q1-Q4", gate_pp=con["diff"] * PP, se_quarter_pp=con["se_quarter"] * PP,
                      se_firm_pp=con["se_firm"] * PP, se_twoway_pp=con["se_twoway"] * PP,
                      forest_mean_pp=forest[0] - forest[3], t_quarter=con["t_quarter"],
                      t_firm=con["t_firm"], t_twoway=con["t_twoway"]))
pd.DataFrame(rowsB).to_csv(RESULTS / "figB_gates_quartiles.csv", index=False)

log("\n3. EFFECT BY SUE_BT DECILE (forest mean and orthogonal moment), pp")
lv, gd, sed, _ = group_effects(full, full["SUE_BT_decile"].to_numpy())
fm = full.groupby("SUE_BT_decile")["cate"].mean()
for i, d in enumerate(lv):
    log(f"  D{int(d):<2} forest {fm.loc[d] * PP:+.3f}   moment {gd[i] * PP:+.3f} (SE qtr {sed['quarter'][i] * PP:.3f})")

log("\n4. REGIMES (each regime with its own forest and residuals)")
both = add_clusters(pd.concat([pre.assign(post=0.0), post.assign(post=1.0)], ignore_index=True))
d = both["D_res"].to_numpy(float)
params, se, _ = ols_all(both["Y_res"], np.column_stack([d, d * both["post"].to_numpy()]), both)
for k in ["firm", "quarter", "twoway"]:
    log(f"  average effect pre {params[0] * PP:.3f} pp, post {params.sum() * PP:.3f} pp, difference "
        f"{params[1] * PP:+.3f} pp (SE {se[k][1] * PP:.3f}, 95% CI [{(params[1] - 1.96 * se[k][1]) * PP:+.3f}, "
        f"{(params[1] + 1.96 * se[k][1]) * PP:+.3f}]) cluster = {k}")
for name, df in [("pre", pre), ("post", post)]:
    a = ate(df)
    log(f"  {name}: n = {a['n']:,}, quarters = {df['quarter'].nunique()}, theta {a['theta'] * PP:.3f} pp, "
        f"t firm {a['t_firm']:.2f}, t qtr {a['t_quarter']:.2f}; mean tau {df['cate'].mean() * PP:+.3f} pp, "
        f"share > 0 {(df['cate'] > 0).mean():.1%}")
rowsD = []
for name, df in [("Pre-COVID", pre), ("Post-COVID", post)]:
    for f in FEATURES:
        g, se_, con, forest = quartile_effects(df, f)
        log(f"  {name:<10} {f:<9} Q1-Q4 {con['diff'] * PP:+.3f}  t firm {con['t_firm']:5.2f}  "
            f"t qtr {con['t_quarter']:5.2f}   (forest {forest[0] - forest[3]:+.3f})")
        rowsD.append(dict(regime=name, feature=f, q1_minus_q4_pp=con["diff"] * PP,
                          se_firm_pp=con["se_firm"] * PP, se_qtr_pp=con["se_quarter"] * PP,
                          forest_pp=forest[0] - forest[3]))
pd.DataFrame(rowsD).to_csv(RESULTS / "figD_gradients_regimes.csv", index=False)

blp_path = RESULTS / "cate_blp_v2.csv"
if blp_path.exists():
    B = pd.read_csv(blp_path)
else:
    B = pd.concat([blp(df).assign(sample=n) for n, df in [("full", full), ("pre", pre), ("post", post)]])
log.save(RESULTS / "numbers_v2.txt")

# Figures
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52514e", "axes.linewidth": 0.6, "xtick.color": "#52514e", "ytick.color": "#52514e",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": "#e4e3df", "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
W = 5.51
BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b"
YL = "pp per SUE$\\_$BT decile"
y0 = np.arange(len(FEATURES))[::-1]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=220); plt.close(fig)


def ci_legend(ax, ncol, anchor):
    ci1 = mpl.lines.Line2D([], [], color=GREY, lw=2.2, label="95% CI, clustered by firm")
    ci2 = mpl.lines.Line2D([], [], color=GREY, lw=0.8, alpha=0.7, label="95% CI, clustered by quarter")
    hs, _ = ax.get_legend_handles_labels()
    ax.legend(handles=hs + [ci1, ci2], loc="upper center", bbox_to_anchor=(0.5, anchor), ncol=ncol,
              frameon=False, handlelength=1.4, columnspacing=1.0, fontsize=7)


# A: distribution and out-of-bag calibration
tau = full["cate"].to_numpy() * PP
fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw={"width_ratios": [1.35, 1]})
lo, hi = np.percentile(tau, [0.5, 99.5])
bins = np.linspace(min(lo, -0.05), max(hi, 0.05), 120)
ax.hist(tau, bins=bins, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.3)
ax.axvline(0, color=INK, lw=0.7); ax.axvline(tau.mean(), color=ORANGE, lw=1.2, ls="--")
ax.text(tau.mean(), ax.get_ylim()[1] * 0.97, f"  mean ${tau.mean():.2f}$", color=INK, fontsize=7.5, va="top")
ax.text(0.98, 0.70, f"{(tau > 0).mean() * 100:.0f}%\nabove 0", transform=ax.transAxes, ha="right", va="top",
        fontsize=7.5, color="#52514e")
ax.set_xlabel(r"$\hat\tau(v_i)$, " + YL); ax.set_ylabel("Announcements")
ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: f"{v / 1000:.0f}k" if v >= 1000 else f"{v:.0f}"))
ax.set_title("(a) Distribution of the forest estimates", loc="left")
x5 = np.arange(1, 6)
bx.axhline(0, color=INK, lw=0.6)
bx.errorbar(x5, gp * PP, yerr=1.96 * gse["quarter"] * PP, fmt="o", ms=4, color=BLUE, elinewidth=1, capsize=0,
            label="Realized group effect, 95% CI", zorder=3)
bx.plot(x5, pred5, "D", ms=3.5, mfc="white", mec=INK, mew=0.7, label="Forest prediction (out-of-bag)", zorder=4)
bx.set_xticks(x5, ["G1", "G2", "G3", "G4", "G5"]); bx.grid(axis="y")
bx.set_xlabel(r"Quintile of out-of-bag $\hat\tau(v_i)$"); bx.set_ylabel(YL)
bx.set_title("(b) Out-of-bag calibration", loc="left")
bx.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1)
fig.tight_layout(w_pad=1.2); save(fig, "figA_cate_distribution_calibration")

# B: group effects by quartile
fig, axs = plt.subplots(2, 4, figsize=(W, 3.5), sharey=True)
for ax, f in zip(axs.ravel(), FEATURES):
    g, se_, con, forest = quartile_effects(full, f)
    x = np.arange(1, 5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.errorbar(x, g, yerr=1.96 * se_["quarter"], fmt="o", ms=4, color=BLUE, elinewidth=1, capsize=0, zorder=3)
    ax.plot(x, forest, "D", ms=3.5, mfc="white", mec=INK, mew=0.7, zorder=4)
    ax.set_title(LABELS[f], pad=3); ax.set_xticks(x, ["Q1", "Q2", "Q3", "Q4"]); ax.grid(axis="y")
    dl = con["diff"] * PP
    top = dl > 0
    ax.text(0.97, 0.95 if top else 0.03, f"Q1$-$Q4: ${dl:+.2f}$\n($t = {con['t_quarter']:.1f}$)",
            transform=ax.transAxes, ha="right", va="top" if top else "bottom", fontsize=7, color="#52514e",
            linespacing=1.2)
for ax in axs[:, 0]:
    ax.set_ylabel(YL)
h1 = mpl.lines.Line2D([], [], color=BLUE, marker="o", ms=4, lw=1, label="Group effect, 95% CI (clustered by quarter)")
h2 = mpl.lines.Line2D([], [], color=INK, marker="D", ms=3.5, mfc="white", lw=0, mew=0.7,
                      label=r"Forest: mean of $\hat\tau(v)$ in quartile")
fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.0, w_pad=0.6); save(fig, "figB_gates_quartiles")

# C: projection on the first principal component of the size-liquidity block
BLOCK = ["SIZE", "DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
Zf = scale_features(full, BLOCK); Zf = (Zf - Zf.mean()) / Zf.std(ddof=0)
ev, evec = np.linalg.eigh(np.corrcoef(Zf.T.to_numpy()))
load = evec[:, np.argmax(ev)]; load = load * np.sign(load[0])
log(f"\nBlock component: PC1 share {ev.max() / ev.sum():.3f}, loadings " +
    ", ".join(f"{f} {l:+.2f}" for f, l in zip(BLOCK, load)))
C_ROWS = ["PC1", "BM", "ARBRISK", "BETA"]
C_LAB = {"PC1": "Size and liquidity\n(first component)", "BM": "Book-to-market", "ARBRISK": "Arbitrage risk",
         "BETA": "Market beta"}
rowsC = []
for name, df in [("full", full), ("pre", pre), ("post", post)]:
    Zb = scale_features(df, BLOCK); Zb = (Zb - Zb.mean()) / Zb.std(ddof=0)
    Z = pd.DataFrame({"PC1": Zb.to_numpy() @ load}, index=df.index).join(df[["BM", "ARBRISK", "BETA"]])
    Z = (Z - Z.mean()) / Z.std(ddof=0)
    d = df["D_res"].to_numpy(float)
    p_, se_, _ = ols_all(df["Y_res"], np.column_stack([d] + [d * Z[c].to_numpy() for c in C_ROWS]), df)
    for i, c in enumerate(["ATE"] + C_ROWS):
        rowsC.append(dict(sample=name, variable=c, coef_pp=p_[i] * PP, se_firm_pp=se_["firm"][i] * PP,
                          se_quarter_pp=se_["quarter"][i] * PP, t_firm=p_[i] / se_["firm"][i],
                          t_quarter=p_[i] / se_["quarter"][i], t_twoway=p_[i] / se_["twoway"][i]))
        log(f"  BLP-PC {name:<5} {c:<8} {p_[i] * PP:+.3f} pp  t firm {p_[i] / se_['firm'][i]:+.2f}  "
            f"t qtr {p_[i] / se_['quarter'][i]:+.2f}  t 2way {p_[i] / se_['twoway'][i]:+.2f}")
pd.DataFrame(rowsC).to_csv(RESULTS / "figC_blp_component.csv", index=False)
log.save(RESULTS / "numbers_v2.txt")
yc = np.arange(len(C_ROWS))[::-1]
fig, ax = plt.subplots(figsize=(W, 2.3))
for j, (name, label, col, mk) in enumerate([("full", "Full sample", INK, "o"), ("pre", "Pre-COVID", BLUE, "s"),
                                            ("post", "Post-COVID", ORANGE, "^")]):
    t = pd.DataFrame([r for r in rowsC if r["sample"] == name]).set_index("variable").loc[C_ROWS]
    b, sf, sq = t["coef_pp"].to_numpy(), t["se_firm_pp"].to_numpy(), t["se_quarter_pp"].to_numpy()
    yy = yc + (0.2 - 0.2 * j)
    ax.hlines(yy, b - 1.96 * sq, b + 1.96 * sq, color=col, lw=0.8, alpha=0.55)
    ax.hlines(yy, b - 1.96 * sf, b + 1.96 * sf, color=col, lw=2.2)
    ax.plot(b, yy, mk, color=col, ms=4.5, mec="white", mew=0.5, label=label, zorder=3)
ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(yc, [C_LAB[c] for c in C_ROWS]); ax.grid(axis="x")
ax.set_xlabel("BLP coefficient (" + YL + " per one-SD change)")
ci_legend(ax, 5, -0.24); save(fig, "figC_blp_regimes")

# D: Q1-Q4 by regime
fig, ax = plt.subplots(figsize=(W, 3.0))
for j, (name, col, mk) in enumerate([("Pre-COVID", BLUE, "s"), ("Post-COVID", ORANGE, "^")]):
    for i, f in enumerate(FEATURES):
        r = [x for x in rowsD if x["regime"] == name and x["feature"] == f][0]
        dl, dsf, dsq = r["q1_minus_q4_pp"], r["se_firm_pp"], r["se_qtr_pp"]
        yy = y0[i] + (0.14 - 0.28 * j)
        ax.hlines(yy, dl - 1.96 * dsq, dl + 1.96 * dsq, color=col, lw=0.8, alpha=0.55)
        ax.hlines(yy, dl - 1.96 * dsf, dl + 1.96 * dsf, color=col, lw=2.2)
        ax.plot(dl, yy, mk, color=col, ms=4.5, mec="white", mew=0.5, label=name if i == 0 else None, zorder=3)
ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(y0, [LABELS[f] for f in FEATURES]); ax.grid(axis="x")
ax.set_xlabel("Q1 $-$ Q4 difference in the group effect (" + YL + ")")
ci_legend(ax, 4, -0.17); save(fig, "figD_gradients_regimes")
print(f"\n-> {RESULTS / 'numbers_v2.txt'}\n-> figures in {OUT}")
