"""
Paired comparison of DNR with the drift magnitude alone, and a leave-one-board-out
check of the replication.

Comparing two separately bootstrapped intervals is an indirect test of whether
DNR predicts open-set AUROC better than d_drift does. The direct quantity is the
difference in absolute Spearman correlation

    delta = |rho(DNR, AUROC)| - |rho(d_drift, AUROC)|

evaluated on the same resample, so that the two correlations share their
sampling variation. This script reports the paired cluster bootstrap interval of
delta on both datasets, under the same resampling units as the manuscript: batch
pairs and analytes on the primary dataset (union of the two intervals), unordered
board pairs on the twin dataset. It also recomputes the twin correlation with
each board excluded in turn, using the splits that involve neither of the
excluded board's roles.

Run after analysis_extra.py and analysis_twin.py. Reads results/raw_results.csv
and results/twin_results.csv, writes results/paired_bootstrap.json.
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


def paired_delta(df, x1, x2, y, cluster_col, n_boot=B, seed=SEED):
    """Cluster bootstrap of |rho(x1,y)| - |rho(x2,y)| on shared resamples."""
    rs = np.random.default_rng(seed)
    clusters = df[cluster_col].unique()
    idx = {c: df.index[df[cluster_col] == c].to_numpy() for c in clusters}
    obs = abs(rho(df[x1], df[y])) - abs(rho(df[x2], df[y]))
    boot = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[c] for c in rs.choice(clusters, len(clusters), replace=True)])
        s = df.loc[pick]
        if s[x1].nunique() < 3 or s[y].nunique() < 3:
            continue
        boot.append(abs(rho(s[x1], s[y])) - abs(rho(s[x2], s[y])))
    boot = np.asarray(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"observed": round(obs, 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
            "frac_resamples_positive": round(float((boot > 0).mean()), 3),
            "n_resamples": int(len(boot))}


def main():
    out = {}

    # ---- primary dataset: batch-pair and analyte clusters, union reported
    d = pd.read_csv("results/raw_results.csv")
    d["pair"] = d.src.astype(str) + "->" + d.tgt.astype(str)
    u = d.drop_duplicates(subset=["pair", "unknown"]).reset_index(drop=True)
    p_pair = paired_delta(u, "DNR_maha", "d_drift_maha", "AUROC_maha", "pair")
    p_anal = paired_delta(u, "DNR_maha", "d_drift_maha", "AUROC_maha", "unknown")
    out["primary"] = {"n_splits": int(len(u)),
                      "rho_DNR": round(rho(u.DNR_maha, u.AUROC_maha), 3),
                      "rho_d_drift": round(rho(u.d_drift_maha, u.AUROC_maha), 3),
                      "delta_batch_pair_clusters": p_pair,
                      "delta_analyte_clusters": p_anal,
                      "delta_union_ci": [min(p_pair["ci"][0], p_anal["ci"][0]),
                                         max(p_pair["ci"][1], p_anal["ci"][1])]}
    print("primary  delta", p_pair["observed"], "pair CI", p_pair["ci"], "analyte CI", p_anal["ci"])
    # the same paired test for the ratio and magnitude forms of MMD
    m_pair = paired_delta(u, "MMD_ratio", "MMD_drift", "AUROC_maha", "pair")
    m_anal = paired_delta(u, "MMD_ratio", "MMD_drift", "AUROC_maha", "unknown")
    out["primary"]["delta_MMD_ratio_minus_magnitude"] = {
        "batch_pair_clusters": m_pair, "analyte_clusters": m_anal,
        "union_ci": [min(m_pair["ci"][0], m_anal["ci"][0]), max(m_pair["ci"][1], m_anal["ci"][1])]}
    print("primary  MMD delta", m_pair["observed"], "pair CI", m_pair["ci"], "analyte CI", m_anal["ci"])

    # ---- twin dataset: unordered board-pair clusters
    t = pd.read_csv("results/twin_results.csv")
    t["cluster"] = t.apply(lambda r: "-".join(sorted([str(r.src), str(r.tgt)])), axis=1)
    p_twin = paired_delta(t, "DNR_maha", "d_drift", "AUROC_maha", "cluster")
    p_twin_a = paired_delta(t, "DNR_maha", "d_drift", "AUROC_maha", "unknown")
    out["twin"] = {"n_splits": int(len(t)),
                   "rho_DNR": round(rho(t.DNR_maha, t.AUROC_maha), 3),
                   "rho_d_drift": round(rho(t.d_drift, t.AUROC_maha), 3),
                   "delta_board_pair_clusters": p_twin,
                   "delta_analyte_clusters": p_twin_a,
                   "delta_union_ci": [min(p_twin["ci"][0], p_twin_a["ci"][0]),
                                      max(p_twin["ci"][1], p_twin_a["ci"][1])]}
    print("twin     delta", p_twin["observed"], "board-pair CI", p_twin["ci"], "analyte CI", p_twin_a["ci"])

    # ---- twin intervals under analyte resampling (four clusters), for the SI
    def cluster_ci(df, x, y, cluster_col, n_boot=B, seed=SEED):
        rs = np.random.default_rng(seed)
        clusters = df[cluster_col].unique()
        idx = {c: df.index[df[cluster_col] == c].to_numpy() for c in clusters}
        boot = []
        for _ in range(n_boot):
            pick = np.concatenate([idx[c] for c in rs.choice(clusters, len(clusters), replace=True)])
            s = df.loc[pick]
            if s[x].nunique() < 3 or s[y].nunique() < 3:
                continue
            boot.append(rho(s[x], s[y]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return [round(float(lo), 3), round(float(hi), 3)]
    sens = {}
    for det, col in (("maha", "AUROC_maha"), ("knn", "AUROC_knn"), ("msp", "AUROC_msp")):
        for pred in ("DNR_maha", "d_drift", "d_novel"):
            sens[f"{pred}|{det}"] = {"rho": round(rho(t[pred], t[col]), 3),
                                     "ci_board_pair": cluster_ci(t, pred, col, "cluster"),
                                     "ci_analyte": cluster_ci(t, pred, col, "unknown")}
    out["twin"]["intervals_by_resampling_unit"] = sens

    # ---- leave-one-board-out correlation on the twin dataset
    lobo = {}
    for b in sorted(set(t.src) | set(t.tgt)):
        s = t[(t.src != b) & (t.tgt != b)]
        lobo[f"without_board_{b}"] = {"n_splits": int(len(s)),
                                     "rho_DNR": round(rho(s.DNR_maha, s.AUROC_maha), 3),
                                     "rho_d_drift": round(rho(s.d_drift, s.AUROC_maha), 3)}
        print(f"without board {b}: n={len(s)}  rho DNR {lobo[f'without_board_{b}']['rho_DNR']:+.3f}"
              f"  rho d_drift {lobo[f'without_board_{b}']['rho_d_drift']:+.3f}")
    out["twin"]["leave_one_board_out"] = lobo
    vals = [v["rho_DNR"] for v in lobo.values()]
    out["twin"]["leave_one_board_out_range"] = [min(vals), max(vals)]

    with open("results/paired_bootstrap.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
