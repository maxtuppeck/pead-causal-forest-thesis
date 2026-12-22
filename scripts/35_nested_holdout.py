"""
Script 35: Firm hold-out with the full estimation pipeline separated

Scripts 26_firm_holdout and 27_horse_race refitted only the final stage on four firm folds. They reused the
residuals of 16_causal_forest, and the nuisance models behind the training residuals had partly been
fitted on announcements of the held-out firms. Here every step that is estimated from data
uses the four training folds only:

for each outer firm fold k (folds of 14_dml/16_causal_forest):
  1  preprocessing on the training firms: winsorizing bounds of V and W, medians of W,
     non-constant W columns; applied unchanged to the held-out firms
  2  training residuals: inner cross-fitting by firm over the four training folds (each
     inner fold is predicted by nuisance models fitted on the other three)
  3  test residuals: nuisance models fitted on all four training folds, applied to fold k
  4  final stage on the training residuals only: causal forest (2,000 trees, settings of
     16_causal_forest/26_firm_holdout) and the five parametric projections of 27_horse_race; standardization, decile
     cut-offs and the principal component of the size-liquidity block also from the
     training rows
  5  all models predict the held-out firms and are evaluated on the test residuals
Nuisance learners as in 16_causal_forest: outcome random forest (200 trees), treatment LassoCV; the
penalty of the lasso is now chosen by a 5-fold cross-validation grouped by firm.

Still from the whole panel (no learning involved, documented in the text): the outcome
CAR[2,61] is winsorized at the panel percentiles (script 09), and the firm-to-fold mapping
uses all firms of the panel.

Stages (all resume from checkpoints, so an interrupted Colab session loses little):
  python 35_nested_holdout.py nuisance [--folds 0 1]
  python 35_nested_holdout.py forest   [--folds 0 1] [--max-minutes 200] [--reverse] [--merge DIR]
  python 35_nested_holdout.py summary
  python 35_nested_holdout.py all      (nuisance, forest, summary)
Option --industry: W with Fama-French 49 dummies instead of the numeric ff49 code; own checkpoint folder and output names with suffix _ind. The summary runs without the
forest if its predictions are missing (parametric models only).

Input : data/processed/panel_final_v2.parquet, scripts/kontrollliste_v2.csv,
        results/cate_estimates.parquet (row check, OOB, old residuals for comparison),
        results/firm_holdout_calibration_v2.csv and horse_race_v2.csv (old values, optional)
Output: results/nested_holdout_v2[_ind].txt, nested_horse_race_v2[_ind].csv,
        cate_nested_holdout_v2[_ind].parquet, checkpoints in results/checkpoints_35[_ind]/
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib_inference import (CLUSTERS, FEATURES, LOG_FEATURES, PP, RESULTS, Log, add_clusters, ate, calibration,
                          group_effects, ols_all)
from lib_sample import (N_FOLDS, OUTCOME, RF_TREES, TEST_MODE, TREATMENT, apply_preprocess, fit_preprocess,
                       industry_dummies, load_sample, model_t, model_y, r2)

N_TREES = 100 if TEST_MODE else 2000
CHUNK, MIN_LEAF = 50, 50
N_CHUNKS = N_TREES // CHUNK
BLOCK = ["SIZE", "DOLVOL", "VOL", "TURNOVER", "ILLIQ"]
PARAMETRIC = ["SIZE linear + quadratic", "eight features linear", "block component + BM, ARBRISK, BETA",
              "linear + squares + pairwise interactions", "decile dummies per feature (additive)"]


def paths(industry):
    sfx = "_ind" if industry else ""
    ck = Path(os.environ.get("MT_CK35", RESULTS / f"checkpoints_35{sfx}"))
    ck.mkdir(parents=True, exist_ok=True)
    return sfx, ck


def build(industry):
    panel, v_feats, w_cols, fold = load_sample(extra_cols=["ff49"] if industry else ())
    assert set(v_feats) == set(FEATURES), v_feats
    if industry:
        w_cols = [c for c in w_cols if c != "ff49"]
    return panel, v_feats, w_cols, fold


def prep_fold(panel, v_feats, w_cols, rows_fit, rows_apply, industry):
    """Preprocessing fitted on rows_fit, applied to rows_apply; returns V and X = [V, W]."""
    p = fit_preprocess(panel.loc[rows_fit, v_feats], panel.loc[rows_fit, w_cols])
    V, W = apply_preprocess(p, panel.loc[rows_apply, v_feats], panel.loc[rows_apply, w_cols])
    if industry:
        W = np.hstack([W, industry_dummies(panel.loc[rows_fit, "ff49"], panel.loc[rows_apply, "ff49"])])
    X = np.hstack([V, W])                                   # nuisance input in the column order of 16_causal_forest
    V_final = V[:, [v_feats.index(f) for f in FEATURES]]    # final stage in the order of 26_firm_holdout/27_horse_race
    return V_final, X


# stage 1: nuisance

def fit_predict(X_tr, y_tr, t_tr, g_tr, X_te, tag, ck):
    """Outcome RF and treatment lasso on the training part; predictions for the test part."""
    p = ck / f"{tag}.npz"
    if p.exists():
        z = np.load(p)
        return z["yhat"], z["that"]
    t0 = time.time()
    my = model_y().fit(X_tr, y_tr)
    yhat = my.predict(X_te)
    del my
    mt = model_t(groups=g_tr).fit(X_tr, t_tr)
    that = mt.predict(X_te)
    alpha = mt.named_steps["lasso"].alpha_
    del mt
    np.savez(p, yhat=yhat, that=that, alpha=alpha)
    print(f"  {tag}: {time.time() - t0:.0f}s (lasso alpha {alpha:.2e})", flush=True)
    return yhat, that


def nuisance(folds, industry):
    sfx, ck = paths(industry)
    panel, v_feats, w_cols, fold = build(industry)
    Y = panel[OUTCOME].to_numpy(float)
    T = panel[TREATMENT].to_numpy(float)
    G = panel["permno"].to_numpy()
    for k in folds:
        out = ck / f"res_fold{k}.npz"
        if out.exists():
            print(f"outer fold {k}: residuals exist", flush=True)
            continue
        print(f"outer fold {k}", flush=True)
        tr = np.flatnonzero(fold != k)
        te = np.flatnonzero(fold == k)
        V_tr, X_tr = prep_fold(panel, v_feats, w_cols, tr, tr, industry)
        V_te, X_te = prep_fold(panel, v_feats, w_cols, tr, te, industry)
        # training residuals by inner cross-fitting over the other four firm folds
        f_tr = fold[tr]
        yres_tr, dres_tr = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
        r2_inner = []
        for j in [j for j in range(N_FOLDS) if j != k]:
            a, b = f_tr != j, f_tr == j
            yh, th = fit_predict(X_tr[a], Y[tr][a], T[tr][a], G[tr][a], X_tr[b], f"k{k}_inner{j}", ck)
            yres_tr[b], dres_tr[b] = Y[tr][b] - yh, T[tr][b] - th
            r2_inner.append((r2(Y[tr][b], yh), r2(T[tr][b], th)))
        # test residuals from nuisance models fitted on the whole outer training set
        yh, th = fit_predict(X_tr, Y[tr], T[tr], G[tr], X_te, f"k{k}_outer", ck)
        yres_te, dres_te = Y[te] - yh, T[te] - th
        np.savez(out, tr=tr, te=te, V_tr=V_tr, V_te=V_te, yres_tr=yres_tr, dres_tr=dres_tr,
                 yres_te=yres_te, dres_te=dres_te, r2_inner=np.array(r2_inner),
                 r2_outer=np.array([r2(Y[te], yh), r2(T[te], th)]))
        print(f"outer fold {k} done: R2(Y) inner {np.mean([r[0] for r in r2_inner]):.4f} / test "
              f"{r2(Y[te], yh):.4f}, R2(D) inner {np.mean([r[1] for r in r2_inner]):.4f} / test "
              f"{r2(T[te], th):.4f}", flush=True)


# stage 2: forest

def save_sum(path, alpha, jac, done):
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez(tmp, alpha=alpha, jac=jac, done=np.array(done, dtype=int))
    try:
        os.replace(tmp, path)
    except OSError:
        np.savez(path, alpha=alpha, jac=jac, done=np.array(done, dtype=int))


def forest(folds, budget_s, reverse, industry):
    from econml.grf import CausalForest
    sfx, ck = paths(industry)
    t0 = time.time()
    for k in folds:
        if (ck / f"pred_fold{k}.npy").exists():
            continue
        rp = ck / f"res_fold{k}.npz"
        if not rp.exists():
            print(f"fold {k}: run the nuisance stage first", flush=True)
            continue
        z = np.load(rp)
        path = ck / f"fold{k}_sum.npz"
        if path.exists():
            s = np.load(path)
            A, J, done = s["alpha"], s["jac"], [int(c) for c in s["done"]]
        else:
            A, J, done = None, None, []
        for c in (range(N_CHUNKS - 1, -1, -1) if reverse else range(N_CHUNKS)):
            if c in done:
                continue
            if budget_s is not None and time.time() - t0 > budget_s:
                print(f"time budget reached: fold {k} at {len(done)}/{N_CHUNKS} chunks", flush=True)
                return False
            t1 = time.time()
            f = CausalForest(n_estimators=CHUNK, min_samples_leaf=MIN_LEAF, min_samples_split=10,
                             max_samples=0.45, honest=True, inference=False,
                             random_state=20_000 + 100 * k + c, n_jobs=-1)
            f.fit(z["V_tr"], z["dres_tr"], z["yres_tr"])
            a, j = f.predict_alpha_and_jac(z["V_te"])
            A = a if A is None else A + a
            J = j if J is None else J + j
            done.append(c)
            save_sum(path, A, J, done)
            print(f"fold {k} chunk {c + 1}/{N_CHUNKS} ({len(done) * CHUNK} trees) {time.time() - t1:.0f}s", flush=True)
        n = len(done)
        theta = np.einsum("ijk,ik->ij", np.linalg.pinv(J / n), A / n)[:, 0]
        np.save(ck / f"pred_fold{k}.npy", np.column_stack([z["te"], theta]))
        print(f"fold {k} finished: {n * CHUNK} trees, {len(z['te']):,} held-out announcements", flush=True)
    return True


def merge(other, industry):
    sfx, ck = paths(industry)
    for k in range(N_FOLDS):
        p_other, p_own = Path(other) / f"fold{k}_sum.npz", ck / f"fold{k}_sum.npz"
        if not p_other.exists() or (ck / f"pred_fold{k}.npy").exists():
            continue
        z1 = np.load(p_other)
        if p_own.exists():
            z0 = np.load(p_own)
            overlap = set(z0["done"]) & set(z1["done"])
            assert not overlap, f"fold {k}: chunks {sorted(overlap)} in both folders"
            A, J, done = z0["alpha"] + z1["alpha"], z0["jac"] + z1["jac"], list(z0["done"]) + list(z1["done"])
        else:
            A, J, done = z1["alpha"], z1["jac"], list(z1["done"])
        save_sum(p_own, A, J, [int(c) for c in done])
        print(f"fold {k}: merged, {len(done)}/{N_CHUNKS} chunks", flush=True)


# stage 3: parametric models and evaluation

def scale(V):
    Z = pd.DataFrame(V, columns=FEATURES)
    for f in LOG_FEATURES:
        Z[f] = np.log(Z[f])
    return Z


def design(kind, Z_tr, Z_te, V_tr, V_te):
    """Design matrices for training and test rows, all transformations from the training rows."""
    mu, sd = Z_tr.mean(), Z_tr.std(ddof=0)
    A, B = ((Z_tr - mu) / sd), ((Z_te - mu) / sd)
    if kind == "SIZE linear + quadratic":
        f = lambda D: np.column_stack([D["SIZE"], D["SIZE"] ** 2])
        return f(A), f(B)
    if kind == "eight features linear":
        return A.to_numpy(), B.to_numpy()
    if kind == "block component + BM, ARBRISK, BETA":
        _, vec = np.linalg.eigh(np.corrcoef(A[BLOCK].to_numpy().T))
        f = lambda D: np.column_stack([D[BLOCK].to_numpy() @ vec[:, -1], D[["BM", "ARBRISK", "BETA"]].to_numpy()])
        return f(A), f(B)
    if kind == "linear + squares + pairwise interactions":
        def f(D):
            M = D.to_numpy()
            return np.column_stack([M, M ** 2] + [(M[:, i] * M[:, j])[:, None] for i in range(8) for j in range(i + 1, 8)])
        return f(A), f(B)
    if kind == "decile dummies per feature (additive)":
        cols_tr, cols_te = [], []
        for i in range(8):
            cuts = np.quantile(V_tr[:, i], np.linspace(0.1, 0.9, 9))
            d_tr, d_te = np.searchsorted(cuts, V_tr[:, i], side="right"), np.searchsorted(cuts, V_te[:, i], side="right")
            cols_tr += [(d_tr == q).astype(float) for q in range(1, 10)]
            cols_te += [(d_te == q).astype(float) for q in range(1, 10)]
        return np.column_stack(cols_tr), np.column_stack(cols_te)
    raise ValueError(kind)


def summary(industry):
    sfx, ck = paths(industry)
    panel, v_feats, w_cols, fold = build(industry)
    n = len(panel)
    yres, dres = np.full(n, np.nan), np.full(n, np.nan)
    preds = {m: np.full(n, np.nan) for m in ["constant"] + PARAMETRIC}
    forest_pred = np.full(n, np.nan)
    r2_in, r2_out = [], []
    for k in range(N_FOLDS):
        rp = ck / f"res_fold{k}.npz"
        if not rp.exists():
            sys.exit(f"fold {k}: nuisance stage missing")
        z = np.load(rp)
        te = z["te"]
        yres[te], dres[te] = z["yres_te"], z["dres_te"]
        r2_in.append(z["r2_inner"].mean(axis=0)); r2_out.append(z["r2_outer"])
        y_tr, d_tr = z["yres_tr"], z["dres_tr"]
        preds["constant"][te] = (d_tr @ y_tr) / (d_tr @ d_tr)
        Z_tr, Z_te = scale(z["V_tr"]), scale(z["V_te"])
        for kind in PARAMETRIC:
            G_tr, G_te = design(kind, Z_tr, Z_te, z["V_tr"], z["V_te"])
            X_tr = np.column_stack([np.ones(len(G_tr)), G_tr])
            b, *_ = np.linalg.lstsq(X_tr * d_tr[:, None], y_tr, rcond=None)
            preds[kind][te] = np.column_stack([np.ones(len(G_te)), G_te]) @ b
        pf = ck / f"pred_fold{k}.npy"
        if pf.exists():
            a = np.load(pf)
            forest_pred[a[:, 0].astype(int)] = a[:, 1]
    have_forest = not np.isnan(forest_pred).any()
    assert not np.isnan(yres).any() and not np.isnan(dres).any()

    df = add_clusters(pd.DataFrame({"permno": panel["permno"].to_numpy(), "rdq": panel["rdq"].to_numpy(),
                                    "Y_res": yres, "D_res": dres, "fold": fold}))
    log = Log()
    log(f"FIRM HOLD-OUT WITH THE FULL PIPELINE SEPARATED (script 35_nested_holdout{sfx})"
        + ("  [TEST MODE]" if TEST_MODE else ""))
    log(f"n = {n:,} announcements, {panel.permno.nunique():,} firms, {N_FOLDS} outer firm folds as in 14_dml/16_causal_forest")
    log("Per outer fold: preprocessing, nuisance models and final stage on the four training folds only;")
    log("training residuals by inner cross-fitting over those four folds, test residuals from nuisance models")
    log("fitted on all four. Every prediction and every residual used for evaluation is out of sample by firm.")
    log(f"Nuisance: outcome random forest ({RF_TREES} trees), treatment LassoCV with firm-grouped 5-fold CV; "
        f"W {'with ff49 dummies' if industry else 'with numeric ff49 code, as in 16_causal_forest'}")
    log(f"Forest: {N_TREES} trees per fold, honest, min_samples_leaf {MIN_LEAF}, min_samples_split 10, max_samples 0.45")
    log("Still from the whole panel: winsorizing of CAR[2,61] (script 09) and the firm-to-fold mapping.")
    ri, ro = np.mean(r2_in, axis=0), np.mean(r2_out, axis=0)
    log(f"Nuisance R2, mean over outer folds: inner (training residuals) Y {ri[0]:.4f}, D {ri[1]:.4f}; "
        f"test Y {ro[0]:.4f}, D {ro[1]:.4f}")
    a = ate(df)
    log(f"Average effect on the test residuals: {a['theta'] * PP:.3f} pp per decile (t quarter {a['t_quarter']:.1f}, "
        f"two-way {a['t_twoway']:.1f})")

    est = pd.read_parquet(RESULTS / "cate_estimates.parquet")
    same_rows = len(est) == n and (est["permno"].to_numpy() == df["permno"].to_numpy()).all()
    if same_rows:
        log(f"For comparison, 16_causal_forest residuals: {ate(add_clusters(est.assign(rdq=est['rdq'])))['theta'] * PP:.3f} pp; "
            f"corr of test residuals with 16_causal_forest residuals: Y {np.corrcoef(yres, est['Y_res'])[0, 1]:.4f}, "
            f"D {np.corrcoef(dres, est['D_res'])[0, 1]:.4f}")

    models = ({"causal forest": forest_pred} if have_forest else {}) | {m: preds[m] for m in PARAMETRIC}
    if not have_forest:
        log("Forest predictions incomplete: parametric models only.")
    if have_forest and same_rows:
        log(f"Forest prediction: mean {forest_pred.mean() * PP:.3f} pp, sd {forest_pred.std() * PP:.3f}, "
            f"corr with main forest {np.corrcoef(forest_pred, est['cate'])[0, 1]:.3f}")

    log("")
    log("1  CALIBRATION ON THE TEST RESIDUALS: Y_res on D_res and D_res x (prediction - mean); slope 1 = calibrated")
    log("   " + f"{'model':<42}{'slope':>7}" + "".join(f"{'t ' + c:>11}" for c in CLUSTERS) + f"{'t(=1) q':>9}{'t(=1) 2w':>10}")
    rows = []
    L0 = ((yres - preds["constant"] * dres) ** 2)
    for name, tau in models.items():
        c = calibration(df, tau).set_index("variable").loc["slope"]
        q = pd.qcut(pd.Series(tau).rank(method="first"), 5, labels=False).to_numpy() + 1
        _, g, se, con = group_effects(df, q)
        L = (yres - tau * dres) ** 2
        diff = (L0 - L) * 1e6
        rr = sm.OLS(diff, np.ones(n)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["quarter"])[0]})
        row = dict(model=name, slope=c["coef"], **{f"t_slope_{cl}": c[f"t_{cl}"] for cl in CLUSTERS},
                   t_slope_eq1_quarter=(c["coef"] - 1) / c["se_quarter"], t_slope_eq1_twoway=(c["coef"] - 1) / c["se_twoway"],
                   **{f"G{i + 1}_pp": g[i] * PP for i in range(5)},
                   g5_g1_pp=-con["diff"] * PP, t_g5_g1_quarter=-con["t_quarter"], t_g5_g1_twoway=-con["t_twoway"],
                   rloss_gain_1e6=diff.mean(), se_rloss_gain_quarter=rr.bse[0])
        rows.append(row)
        log("   " + f"{name:<42}{c['coef']:>7.3f}" + "".join(f"{c['t_' + cl]:>11.1f}" for cl in CLUSTERS)
            + f"{row['t_slope_eq1_quarter']:>9.2f}{row['t_slope_eq1_twoway']:>10.2f}")
    log("")
    log("2  REALIZED EFFECT BY QUINTILE OF THE HELD-OUT PREDICTION, pp per decile, and R-loss gain over a constant")
    log("   effect (x 1e6, SE clustered by quarter)")
    log("   " + f"{'model':<42}" + "".join(f"{'G' + str(i + 1):>8}" for i in range(5))
        + f"{'G5-G1':>8}{'t q':>6}{'t 2w':>6}{'R-loss gain':>13}{'(SE)':>8}")
    for r in rows:
        log("   " + f"{r['model']:<42}" + "".join(f"{r[f'G{i + 1}_pp']:>+8.3f}" for i in range(5))
            + f"{r['g5_g1_pp']:>+8.3f}{r['t_g5_g1_quarter']:>6.1f}{r['t_g5_g1_twoway']:>6.1f}"
            + f"{r['rloss_gain_1e6']:>13.2f}{r['se_rloss_gain_quarter']:>8.2f}")
    pd.DataFrame(rows).to_csv(RESULTS / f"nested_horse_race_v2{sfx}.csv", index=False)

    log("")
    log("3  PAIRED R-LOSS DIFFERENCES (gain of the first over the second, x 1e6; SE clustered by quarter and two-way)")
    groups_q = pd.factorize(df["quarter"])[0]
    pairs = [(m, "constant") for m in models]
    if have_forest:
        pairs += [("causal forest", m) for m in PARAMETRIC]
    allp = models | {"constant": preds["constant"]}
    pair_rows = []
    for na, nb in pairs:
        diff = ((yres - allp[nb] * dres) ** 2 - (yres - allp[na] * dres) ** 2) * 1e6
        rq = sm.OLS(diff, np.ones(n)).fit(cov_type="cluster", cov_kwds={"groups": groups_q})
        _, se, _ = ols_all(diff, np.ones((n, 1)), df)
        pair_rows.append(dict(first=na, second=nb, gain_1e6=rq.params[0], se_quarter=rq.bse[0],
                              t_quarter=rq.tvalues[0], se_twoway=se["twoway"][0], t_twoway=rq.params[0] / se["twoway"][0]))
        log(f"   {na} vs {nb}: {rq.params[0]:+.2f} (SE {rq.bse[0]:.2f}, t quarter {rq.tvalues[0]:.1f}, "
            f"t two-way {rq.params[0] / se['twoway'][0]:.1f})")
    pd.DataFrame(pair_rows).to_csv(RESULTS / f"nested_paired_rloss_v2{sfx}.csv", index=False)

    # old values (26_firm_holdout and 27_horse_race) for the comparison
    old_c, old_h = RESULTS / "firm_holdout_calibration_v2.csv", RESULTS / "horse_race_v2.csv"
    if old_c.exists() and old_h.exists():
        oh = pd.read_csv(old_h)
        log("")
        log("4  COMPARISON WITH 26_firm_holdout/27_horse_race (final stage held out, residuals of 16_causal_forest reused)")
        log(f"   {'model':<42}{'slope old':>10}{'slope new':>10}{'G5-G1 old':>11}{'G5-G1 new':>11}{'gain old':>10}{'gain new':>10}")
        name_old = {"causal forest": "causal forest (26_firm_holdout)"}
        for r in rows:
            o = oh[oh["model"] == name_old.get(r["model"], r["model"])]
            if o.empty:
                continue
            o = o.iloc[0]
            log(f"   {r['model']:<42}{o['slope']:>10.3f}{r['slope']:>10.3f}{o['g5_g1_pp']:>+11.3f}{r['g5_g1_pp']:>+11.3f}"
                f"{o['rloss_gain_1e6']:>10.2f}{r['rloss_gain_1e6']:>10.2f}")
    if have_forest:
        out = df[["permno", "rdq", "fold", "Y_res", "D_res"]].copy()
        out["cate_nested_holdout"] = forest_pred
        for m in PARAMETRIC:
            out[f"pred_{m}"] = preds[m]
        out.to_parquet(RESULTS / f"cate_nested_holdout_v2{sfx}.parquet", index=False)
    log.save(RESULTS / f"nested_holdout_v2{sfx}.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["nuisance", "forest", "summary", "all"])
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(N_FOLDS)))
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--merge", default=None)
    ap.add_argument("--industry", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.industry)
    if a.stage in ("nuisance", "all"):
        nuisance(a.folds, a.industry)
    finished = True
    if a.stage in ("forest", "all"):
        finished = forest(a.folds, None if a.max_minutes is None else a.max_minutes * 60, a.reverse, a.industry)
    if a.stage == "summary" or (a.stage == "all" and finished):
        summary(a.industry)
