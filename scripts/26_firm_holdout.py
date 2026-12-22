"""
Script 26: Calibration of the causal forest on held-out firms

The out-of-bag predictions of the main forest (16_causal_forest) leave out announcements, not firms:
other announcements of the same firm can sit in the trees that predict an announcement.
Here the final forest is refitted on the forest's own residuals (Y_res, D_res from
cate_estimates.parquet) five times, each time on four firm folds, and predicts the
announcements of the fifth fold. Settings as in the final stage of 16_causal_forest.

Input : results/cate_estimates.parquet
Output: results/cate_firm_holdout.parquet, results/firm_holdout_v2.txt,
        checkpoints in results/checkpoints_26/ (or the folder in MT_CK26)
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from econml.grf import CausalForest

from lib_inference import CLUSTERS, FEATURES, PP, RESULTS, Log, calibration, group_effects, load_estimates

N_FOLDS, N_TREES, CHUNK, MIN_LEAF = 5, 2000, 50, 50
N_CHUNKS = N_TREES // CHUNK
CK = Path(os.environ.get("MT_CK26", RESULTS / "checkpoints_26"))
CK.mkdir(parents=True, exist_ok=True)


def save_sum(path, alpha, jac, done):
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez(tmp, alpha=alpha, jac=jac, done=np.array(done, dtype=int))
    try:
        os.replace(tmp, path)
    except OSError:  # folder does not allow replacing files
        np.savez(path, alpha=alpha, jac=jac, done=np.array(done, dtype=int))


def merge(other):
    """Add the running sums of a second checkpoint folder."""
    for k in range(N_FOLDS):
        p_other, p_own = Path(other) / f"fold{k}_sum.npz", CK / f"fold{k}_sum.npz"
        if not p_other.exists() or (CK / f"pred_fold{k}.npy").exists():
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


def run(folds, budget_s, reverse=False):
    est = load_estimates("cate_estimates.parquet")
    V = est[FEATURES].to_numpy(float)
    d = est["D_res"].to_numpy(float)
    y = est["Y_res"].to_numpy(float)
    fold = est["fold"].to_numpy()
    t0 = time.time()
    for k in folds:
        if (CK / f"pred_fold{k}.npy").exists():
            continue
        tr, te = fold != k, fold == k
        path = CK / f"fold{k}_sum.npz"
        if path.exists():
            z = np.load(path)
            A, J, done = z["alpha"], z["jac"], [int(c) for c in z["done"]]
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
                             random_state=10_000 + 100 * k + c, n_jobs=-1)
            f.fit(V[tr], d[tr], y[tr])
            a, j = f.predict_alpha_and_jac(V[te])
            A = a if A is None else A + a
            J = j if J is None else J + j
            done.append(c)
            save_sum(path, A, J, done)
            print(f"fold {k} chunk {c + 1}/{N_CHUNKS} ({len(done) * CHUNK} trees) {time.time() - t1:.0f}s",
                  flush=True)
        n = len(done)
        theta = np.einsum("ijk,ik->ij", np.linalg.pinv(J / n), A / n)[:, 0]
        np.save(CK / f"pred_fold{k}.npy", np.column_stack([np.where(te)[0], theta]))
        print(f"fold {k} finished: {n * CHUNK} trees, {te.sum():,} held-out announcements", flush=True)
    return True


def summary():
    est = load_estimates("cate_estimates.parquet")
    pred = np.full(len(est), np.nan)
    for k in range(N_FOLDS):
        a = np.load(CK / f"pred_fold{k}.npy")
        pred[a[:, 0].astype(int)] = a[:, 1]
    assert not np.isnan(pred).any(), "prediction missing for some announcements"
    out = est[["permno", "rdq", "fold"]].copy()
    out["cate_firm_holdout"] = pred
    out.to_parquet(RESULTS / "cate_firm_holdout.parquet", index=False)

    log = Log()
    log("FIRM HOLD-OUT CALIBRATION OF THE CAUSAL FOREST (script 26_firm_holdout)")
    log(f"n = {len(est):,} announcements, {est.permno.nunique():,} firms, {N_FOLDS} firm folds as in 14_dml/16_causal_forest; "
        f"{N_TREES} trees per fold, honest, min_samples_leaf {MIN_LEAF}, max_samples 0.45")
    log("Prediction for each announcement from a forest that saw none of the firm's announcements.")
    log("")
    log(f"mean {pred.mean() * PP:.3f} pp | sd {pred.std() * PP:.3f} | share > 0 {np.mean(pred > 0):.3f} | "
        f"corr with main forest (cate) {np.corrcoef(pred, est['cate'])[0, 1]:.3f} | "
        f"with OOB (cate_oob) {np.corrcoef(pred, est['cate_oob'])[0, 1]:.3f}")
    log("")
    log("Calibration: Y_res on D_res and D_res x (prediction - mean); slope 1 = calibrated")
    head = "  " + f"{'prediction':<34}{'slope':>7}" + "".join(f"{'t ' + c:>12}" for c in CLUSTERS) + \
        f"{'t(=1) qtr':>11}{'t(=1) 2way':>12}"
    log(head)
    rows = []
    for name, tau in [("OOB, main forest (announcements)", est["cate_oob"].to_numpy()),
                      ("firm held-out (this script)", pred)]:
        s = calibration(est, tau).set_index("variable").loc["slope"]
        r = {"prediction": name, "slope": s["coef"]}
        r.update({f"t_{c}": s[f"t_{c}"] for c in CLUSTERS})
        r["t_eq1_quarter"] = (s["coef"] - 1) / s["se_quarter"]
        r["t_eq1_twoway"] = (s["coef"] - 1) / s["se_twoway"]
        rows.append(r)
        log("  " + f"{name:<34}{r['slope']:>7.3f}" + "".join(f"{r['t_' + c]:>12.1f}" for c in CLUSTERS) +
            f"{r['t_eq1_quarter']:>11.2f}{r['t_eq1_twoway']:>12.2f}")
    pd.DataFrame(rows).to_csv(RESULTS / "firm_holdout_calibration_v2.csv", index=False)
    log("")
    log("Realized effect by quintile of the firm held-out prediction, pp per decile (SE quarter)")
    q = pd.qcut(pd.Series(pred).rank(method="first"), 5, labels=False).to_numpy() + 1
    _, g, se, con = group_effects(est, q)
    log("  " + " | ".join(f"G{i + 1} {g[i] * PP:+.3f} ({se['quarter'][i] * PP:.3f})" for i in range(5)))
    log(f"  G5 - G1 {-con['diff'] * PP:+.3f} (t quarter {-con['t_quarter']:.1f}, t two-way {-con['t_twoway']:.1f})")
    log.save(RESULTS / "firm_holdout_v2.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(N_FOLDS)))
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="grow the chunks of a fold from the last one")
    ap.add_argument("--merge", default=None, help="checkpoint folder of a second machine to add")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge)
    if a.summary:
        summary()
    else:
        finished = run(a.folds, None if a.max_minutes is None else a.max_minutes * 60, a.reverse)
        if finished and all((CK / f"pred_fold{k}.npy").exists() for k in range(N_FOLDS)):
            summary()
