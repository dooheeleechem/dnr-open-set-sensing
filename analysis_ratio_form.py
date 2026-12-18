"""
Two checks on the primary result that DNR, a ratio, tracks distance-based
open-set AUROC.

1. Leave-one-batch-out. Batch pairs share batches (batch 1 is the source of every
   Setting 1 pair), a dependence that resampling batch pairs does not capture. The
   Spearman correlation of DNR and of d_drift alone with the Mahalanobis AUROC is
   recomputed on the splits that involve a given batch neither as source nor as
   target, for each of the ten batches in turn. This is the counterpart, on the
   primary dataset, of the leave-one-board-out check in analysis_paired_boot.py.

2. Ratio form. log10(DNR) = log10(d_drift) - log10(d_novel), so a linear model of
   AUROC on log10(DNR) is the special case of a model with separate coefficients
   on log10(d_drift) and log10(d_novel) in which the two coefficients are equal
   and opposite. Fitting the free model tests that constraint: the sum of the two
   free coefficients should be near zero, the explained variance should not rise
   materially, and predictions for held-out clusters should not improve. The sum
   of the coefficients receives a cluster bootstrap interval under the resampling
   units of the manuscript, and held-out predictions are made leaving one batch
   pair (primary) or one unordered board pair (twin) out at a time.

Run after analysis_main.py and analysis_twin.py. Reads results/raw_results.csv and
results/twin_results.csv, writes results/ratio_form.json.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd

SEED = 20260822
B = 2000


def rank(x):
    x = np.asarray(x, float); n = len(x); o = np.argsort(x, kind="mergesort")
    r = np.empty(n); r[o] = np.arange(1, n + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    s = np.zeros(len(cnt)); np.add.at(s, inv, r)
    return (s / cnt)[inv]


def rho(x, y):
    a, b = rank(x), rank(y)
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def ols(X, y):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X1, y, rcond=None)[0]
    res = y - X1 @ beta
    r2 = 1.0 - float(res @ res) / float(((y - y.mean()) ** 2).sum())
    return beta, r2


def heldout_rho(X, y, groups):
    """Spearman correlation between observed AUROC and predictions made for each
    cluster by a model fitted without that cluster."""
    pred = np.zeros(len(y))
    for g in np.unique(groups):
        te = groups == g
        beta, _ = ols(X[~te], y[~te])
        pred[te] = np.column_stack([np.ones(int(te.sum())), X[te]]) @ beta
    return rho(pred, y)


def coef_sum_ci(df, dcol, ncol, ycol, cluster_col, n_boot=B, seed=SEED):
    """Cluster bootstrap interval of b_drift + b_novel in the free model."""
    rs = np.random.default_rng(seed)
    clusters = df[cluster_col].unique()
    idx = {c: df.index[df[cluster_col] == c].to_numpy() for c in clusters}
    boot = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[c] for c in rs.choice(clusters, len(clusters), replace=True)])
        s = df.loc[pick]
        X = np.column_stack([np.log10(s[dcol].to_numpy()), np.log10(s[ncol].to_numpy())])
        if np.linalg.matrix_rank(np.column_stack([np.ones(len(s)), X])) < 3:
            continue
        beta, _ = ols(X, s[ycol].to_numpy())
        boot.append(beta[1] + beta[2])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def ratio_form(df, dcol, ncol, rcol, ycol, cluster_cols, heldout_col):
    y = df[ycol].to_numpy()
    ld, ln, lr = (np.log10(df[c].to_numpy()) for c in (dcol, ncol, rcol))
    b_ratio, r2_ratio = ols(lr[:, None], y)
    Xf = np.column_stack([ld, ln])
    b_free, r2_free = ols(Xf, y)
    groups = df[heldout_col].to_numpy()
    out = {"n_splits": int(len(df)),
           "ratio_model": {"coef_log10_DNR": round(float(b_ratio[1]), 3), "R2": round(r2_ratio, 3),
                           "heldout_rho": round(heldout_rho(lr[:, None], y, groups), 3)},
           "free_model": {"coef_log10_d_drift": round(float(b_free[1]), 3),
                          "coef_log10_d_novel": round(float(b_free[2]), 3),
                          "coef_sum": round(float(b_free[1] + b_free[2]), 3),
                          "R2": round(r2_free, 3),
                          "heldout_rho": round(heldout_rho(Xf, y, groups), 3)},
           "heldout_unit": heldout_col}
    cis = {c: coef_sum_ci(df, dcol, ncol, ycol, c) for c in cluster_cols}
    out["free_model"]["coef_sum_ci_by_cluster"] = cis
    out["free_model"]["coef_sum_ci_union"] = [min(v[0] for v in cis.values()),
                                              max(v[1] for v in cis.values())]
    return out


def main():
    out = {}

    # ---- primary dataset
    d = pd.read_csv("results/raw_results.csv")
    d["pair"] = d.src.astype(str) + "->" + d.tgt.astype(str)
    u = d.drop_duplicates(subset=["pair", "unknown"]).reset_index(drop=True)

    lobo = {}
    for b in sorted(set(u.src) | set(u.tgt)):
        s = u[(u.src != b) & (u.tgt != b)]
        lobo[f"without_batch_{b}"] = {"n_splits": int(len(s)), "n_batch_pairs": int(s.pair.nunique()),
                                     "rho_DNR": round(rho(s.DNR_maha, s.AUROC_maha), 3),
                                     "rho_d_drift": round(rho(s.d_drift_maha, s.AUROC_maha), 3)}
        v = lobo[f"without_batch_{b}"]
        print(f"without batch {b:2d}: n={v['n_splits']:2d} pairs={v['n_batch_pairs']:2d}"
              f"  rho DNR {v['rho_DNR']:+.3f}  rho d_drift {v['rho_d_drift']:+.3f}")
    vals = [v["rho_DNR"] for v in lobo.values()]
    dv = [v["rho_d_drift"] for v in lobo.values()]
    out["primary_leave_one_batch_out"] = lobo
    out["primary_leave_one_batch_out_range"] = {"rho_DNR": [min(vals), max(vals)],
                                                "rho_d_drift": [min(dv), max(dv)],
                                                "DNR_stronger_in_every_subset":
                                                    bool(all(abs(a) > abs(b) for a, b in zip(vals, dv)))}

    out["primary_ratio_form"] = ratio_form(u, "d_drift_maha", "d_novel_maha", "DNR_maha", "AUROC_maha",
                                           cluster_cols=("pair", "unknown"), heldout_col="pair")
    print("primary ratio form", json.dumps(out["primary_ratio_form"]))

    # ---- twin dataset
    t = pd.read_csv("results/twin_results.csv")
    t["cluster"] = t.apply(lambda r: "-".join(sorted([str(r.src), str(r.tgt)])), axis=1)
    out["twin_ratio_form"] = ratio_form(t, "d_drift", "d_novel", "DNR_maha", "AUROC_maha",
                                        cluster_cols=("cluster", "unknown"), heldout_col="cluster")
    print("twin    ratio form", json.dumps(out["twin_ratio_form"]))

    with open("results/ratio_form.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
