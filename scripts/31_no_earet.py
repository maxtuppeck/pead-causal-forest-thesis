"""
Script 31: Evaluation of the DML run without EARET in the controls

Input : results/dml_residuals.parquet, results/noEARET/dml_residuals.parquet,
        results/cate_estimates.parquet
Output: results/noearet_v2.txt, results/noearet_v2.csv
"""
import numpy as np
import pandas as pd

from lib_inference import (CLUSTERS, FEATURES, PP, RESULTS, ROOT, Log, add_clusters, ate, group_effects,
                          load_estimates, ols_all, quartiles, scale_features)

NOE = next(p for p in [RESULTS / "noEARET", ROOT / "results" / "noEARET"] if p.exists())
BLOCK = ["SIZE", "DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
SURPRISE = ["SUE_BT_decile", "SUE_decile", "SUE_SD", "EAR_decile"]
log = Log()

old = pd.read_parquet(RESULTS / "dml_residuals.parquet")
new = pd.read_parquet(NOE / "dml_residuals.parquet")
assert len(old) == len(new) and (old["permno"].to_numpy() == new["permno"].to_numpy()).all()
assert (old["fold"].to_numpy() == new["fold"].to_numpy()).all()
res = old.join(new.drop(columns=["permno", "rdq", "fold"]))
res["rdq"] = pd.to_datetime(res["rdq"])


def cols(t, spec, variant):
    """Outcome and treatment residual columns of one estimation."""
    if variant == "with EARET":
        return f"Y_res_{spec}", f"D_res_{t}_{spec}"
    return f"Y_res_{spec}_{variant}", f"D_res_{t}_{spec}_{variant}"


log("EVALUATION OF THE RUN WITHOUT EARET (script 31_no_earet)")
log(f"Residuals: results/dml_residuals.parquet (with EARET) and {NOE.relative_to(ROOT)}/dml_residuals.parquet; "
    f"same rows and firm folds: True")

log("\n1  AVERAGE EFFECTS, full panel (pp per decile; t statistics)")
log(f"  {'treatment':<14}{'spec':<7}{'controls':<18}{'theta':>8}{'HC3':>8}" + "".join(f"{c:>10}" for c in CLUSTERS))
rows = []
base = add_clusters(res)
for t in SURPRISE:
    for spec in ["lasso", "rf"]:
        for variant in ["with EARET", "noEARET", "noEARET_noRUNUP"]:
            y, d = cols(t, spec, variant)
            if d not in base.columns:
                continue
            df = base.dropna(subset=[y, d]).reset_index(drop=True)
            a = ate(df, y, d)
            rows.append(dict(section="ate", treatment=t, spec=spec, controls=variant, n=a["n"], theta_pp=a["theta"] * PP,
                             t_hc3=a["t_hc3"], **{f"t_{k}": a[f"t_{k}"] for k in CLUSTERS}))
            log(f"  {t:<14}{spec:<7}{variant:<18}{a['theta'] * PP:>+8.3f}{a['t_hc3']:>8.1f}" +
                "".join(f"{a[f't_{k}']:>10.1f}" for k in CLUSTERS))

# 2 Table 5.11
est = load_estimates("cate_estimates.parquet")
fs = est[["permno", "rdq"] + FEATURES].copy()
fs["rdq"] = pd.to_datetime(fs["rdq"])
cs = add_clusters(fs.merge(res, on=["permno", "rdq"], how="inner"))
cs["sq"] = quartiles(cs["SIZE"])
log(f"\n2  SURPRISE MEASURES BY SIZE QUARTILE, forest sample (n {len(cs):,}); t quarter in parentheses")
for spec in ["lasso", "rf"]:
    for variant in ["with EARET", "noEARET"]:
        log(f"  [{spec}, {variant}]")
        for t in ["SUE_BT_decile", "EAR_decile"] + (["EAR_decile*"] if variant == "noEARET" else []):
            v = "noEARET_noRUNUP" if t.endswith("*") else variant
            y, d = cols(t.rstrip("*"), spec, v)
            sub = cs.dropna(subset=[y, d]).reset_index(drop=True)
            lv, g, se, con = group_effects(sub, sub["sq"], y, d)
            name = f"{t.rstrip('*')}{' (also no RUNUP)' if t.endswith('*') else ''}"
            log(f"    {name:<30} separate: " + " | ".join(f"Q{int(l)} {g[i] * PP:+.2f} ({g[i] / se['quarter'][i]:.1f})"
                                                     for i, l in enumerate(lv)) +
                f" || Q1-Q4 {con['diff'] * PP:+.2f} (t {con['t_quarter']:.1f})")
            rows.append(dict(section="by size, separate", treatment=name, spec=spec, controls=v, n=len(sub),
                             **{f"q{int(l)}_pp": g[i] * PP for i, l in enumerate(lv)},
                             q1_q4_pp=con["diff"] * PP, t_q1_q4_quarter=con["t_quarter"]))
        ys, ds = cols("SUE_BT_decile", spec, variant)
        ye, de = cols("EAR_decile", spec, variant)
        assert ys == ye
        parts = []
        for q in (1, 2, 3, 4):
            sub = cs[cs["sq"] == q].dropna(subset=[ys, ds, de]).reset_index(drop=True)
            p, se, _ = ols_all(sub[ys], sub[[ds, de]].to_numpy(), sub)
            parts.append(f"Q{q} SUE_BT {p[0] * PP:+.2f} ({p[0] / se['quarter'][0]:.1f}), EAR {p[1] * PP:+.2f} "
                         f"({p[1] / se['quarter'][1]:.1f})")
            rows.append(dict(section="by size, joint", treatment="SUE_BT and EAR", spec=spec, controls=variant, n=len(sub),
                             size_quartile=q, sue_bt_pp=p[0] * PP, t_sue_bt=p[0] / se["quarter"][0],
                             ear_pp=p[1] * PP, t_ear=p[1] / se["quarter"][1]))
        log("    joint: " + " | ".join(parts))

log("\n3  HETEROGENEITY OF THE SUE_BT EFFECT, forest sample: Q1 - Q4 contrasts (t quarter) and projection on the")
log("   size-liquidity component (loadings as in 21_figures), with and without EARET")
Zb = scale_features(cs, BLOCK)
Zb = (Zb - Zb.mean()) / Zb.std(ddof=0)
ev, vec = np.linalg.eigh(np.corrcoef(Zb.T.to_numpy()))
load = vec[:, np.argmax(ev)]
load = load * np.sign(load[0])
Z = pd.DataFrame({"PC1": Zb.to_numpy() @ load}).join(cs[["BM", "ARBRISK", "BETA"]])
Z = (Z - Z.mean()) / Z.std(ddof=0)
sets = [("forest (16_causal_forest)", est, "Y_res", "D_res", None)]
for spec in ["lasso", "rf"]:
    for variant in ["with EARET", "noEARET"]:
        y, d = cols("SUE_BT_decile", spec, variant)
        sets.append((f"{spec}, {variant}", cs, y, d, Z))
for name, df, y, d, Zc in sets:
    keep = df[[y, d]].notna().all(axis=1).to_numpy()
    sub = df[keep].reset_index(drop=True)
    parts = []
    out = dict(section="heterogeneity", treatment="SUE_BT_decile", controls=name, n=len(sub))
    for f in FEATURES:
        _, _, _, con = group_effects(sub, quartiles(sub[f]), y, d)
        parts.append(f"{f} {con['diff'] * PP:+.2f} ({con['t_quarter']:.1f})")
        out[f"{f}_q1q4_pp"] = con["diff"] * PP
    if Zc is not None:
        Zs = Zc[keep].reset_index(drop=True)
        dd = sub[d].to_numpy(float)
        p, se, _ = ols_all(sub[y], np.column_stack([dd] + [dd * Zs[c].to_numpy() for c in Zs.columns]), sub)
        comp = f" || ATE {p[0] * PP:+.3f}, component {p[1] * PP:+.3f} (t {p[1] / se['quarter'][1]:.1f})"
        out.update(ate_pp=p[0] * PP, component_pp=p[1] * PP, t_component_quarter=p[1] / se["quarter"][1])
    else:
        comp = ""
    rows.append(out)
    log(f"  {name:<20} n {len(sub):,}: " + ", ".join(parts) + comp)
pd.DataFrame(rows).to_csv(RESULTS / "noearet_v2.csv", index=False)
log.save(RESULTS / "noearet_v2.txt")
