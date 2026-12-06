"""
Sensitivity of the maximum mean discrepancy comparator to the estimator and to
the kernel bandwidth.

The ratio form of MMD (Equation 8 of the manuscript) divides one unbiased
squared-MMD estimate by another. Two implementation details could in principle
affect it: the unbiased estimator can be negative in finite samples, and the
median-heuristic bandwidth is fitted separately on each pair of samples, so the
numerator and the denominator are evaluated under different kernels. This script
recomputes both MMD terms for every split under four variants

    estimator  x  bandwidth
    unbiased      per pair      (what the manuscript reports)
    unbiased      common        (one bandwidth per split, median pairwise
                                 distance over the pooled source-known,
                                 target-known and target-unknown samples)
    biased        per pair      (V-statistic, never negative)
    biased        common

and reports, for each variant, the sign and range of the numerator and the
denominator across the 95 splits and the Spearman correlation of the resulting
ratio with the Mahalanobis open-set AUROC. The same subsample of at most 250
points per side is used for all four variants of a split so that the comparison
isolates the estimator and bandwidth choice.

Run after analysis_main.py. Reads data/Dataset and results/raw_results.csv,
writes results/mmd_sensitivity.json.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

import analysis_main as A

DATA = Path("data/Dataset")
rs = np.random.default_rng(A.SEED)


def sub(X, n=250):
    return X[rs.choice(len(X), n, replace=False)] if len(X) > n else X


def median_bandwidth(*sets):
    Z = np.vstack(sets)
    d = cdist(Z, Z)
    return float(np.median(d[d > 0])) if (d > 0).any() else 1.0


def mmd2(Aset, Bset, sigma, biased):
    g = 1.0 / (2 * sigma ** 2)
    Kaa = np.exp(-g * cdist(Aset, Aset) ** 2)
    Kbb = np.exp(-g * cdist(Bset, Bset) ** 2)
    Kab = np.exp(-g * cdist(Aset, Bset) ** 2)
    if biased:
        return float(Kaa.mean() + Kbb.mean() - 2 * Kab.mean())
    na, nb = len(Aset), len(Bset)
    np.fill_diagonal(Kaa, 0.0); np.fill_diagonal(Kbb, 0.0)
    return float(Kaa.sum() / (na * (na - 1)) + Kbb.sum() / (nb * (nb - 1)) - 2 * Kab.mean())


def main():
    batches = A.load_all(DATA)
    raw = pd.read_csv("results/raw_results.csv")
    raw["pair"] = raw.src.astype(str) + "->" + raw.tgt.astype(str)
    u = raw.drop_duplicates(subset=["pair", "unknown"]).reset_index(drop=True)

    variants = {"unbiased_per_pair": (False, False), "unbiased_common": (False, True),
                "biased_per_pair": (True, False), "biased_common": (True, True)}
    rows = []
    for _, r in u.iterrows():
        src, tgt, unk = int(r.src), int(r.tgt), int(r.unknown)
        Xs, ys = batches[src]["X"], batches[src]["y"]
        Xt, yt = batches[tgt]["X"], batches[tgt]["y"]
        ok_s = {c for c in set(ys) if (ys == c).sum() >= A.MIN_PER_CLASS}
        ok_t = {c for c in set(yt) if (yt == c).sum() >= A.MIN_PER_CLASS}
        known = sorted((ok_s & ok_t) - {unk})
        scaler, _ = A.fit_space(Xs[np.isin(ys, known)], ys[np.isin(ys, known)])
        Zs_k = sub(scaler.transform(Xs[np.isin(ys, known)]))
        Zt_k = sub(scaler.transform(Xt[np.isin(yt, known)]))
        Zt_u = sub(scaler.transform(Xt[yt == unk]))
        s_drift = median_bandwidth(Zs_k, Zt_k)      # per-pair bandwidths
        s_novel = median_bandwidth(Zs_k, Zt_u)
        s_common = median_bandwidth(Zs_k, Zt_k, Zt_u)
        row = {"src": src, "tgt": tgt, "unknown": unk, "AUROC_maha": r.AUROC_maha,
               "sigma_drift": s_drift, "sigma_novel": s_novel, "sigma_common": s_common}
        for name, (biased, common) in variants.items():
            num = mmd2(Zs_k, Zt_k, s_common if common else s_drift, biased)
            den = mmd2(Zs_k, Zt_u, s_common if common else s_novel, biased)
            row[f"{name}_num"], row[f"{name}_den"] = num, den
            row[f"{name}_ratio"] = num / den if den > 0 else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv("results/mmd_sensitivity.csv", index=False)

    out = {"n_splits": int(len(t)), "subsample_per_side": 250,
           "bandwidth_ratio_drift_over_novel": {
               "min": float((t.sigma_drift / t.sigma_novel).min()),
               "median": float((t.sigma_drift / t.sigma_novel).median()),
               "max": float((t.sigma_drift / t.sigma_novel).max())},
           "reported_MMD_ratio": {
               "rho_with_AUROC_maha": float(spearmanr(u.MMD_ratio, u.AUROC_maha)[0]),
               "min_numerator": float(u.MMD_drift.min()),
               "min_denominator": float(u.MMD_novel.min()),
               "n_negative_numerator": int((u.MMD_drift < 0).sum()),
               "n_negative_denominator": int((u.MMD_novel < 0).sum())}}
    for name in variants:
        num, den, ratio = t[f"{name}_num"], t[f"{name}_den"], t[f"{name}_ratio"]
        rho = spearmanr(ratio, t.AUROC_maha, nan_policy="omit")[0]
        rho_num = spearmanr(num, t.AUROC_maha, nan_policy="omit")[0]
        out[name] = {"n_negative_numerator": int((num < 0).sum()),
                     "n_negative_denominator": int((den < 0).sum()),
                     "min_numerator": float(num.min()), "min_denominator": float(den.min()),
                     "max_numerator": float(num.max()), "max_denominator": float(den.max()),
                     "rho_ratio_with_AUROC_maha": float(rho),
                     "rho_magnitude_with_AUROC_maha": float(rho_num),
                     "rho_ratio_vs_reported_ratio": float(spearmanr(ratio, u.MMD_ratio, nan_policy="omit")[0])}
        print(f"{name:18s} neg num {out[name]['n_negative_numerator']}  neg den "
              f"{out[name]['n_negative_denominator']}  min den {den.min():.4f}  "
              f"rho(ratio) {rho:+.3f}  rho(magnitude) {rho_num:+.3f}")
    with open("results/mmd_sensitivity.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("reported ratio rho", round(out["reported_MMD_ratio"]["rho_with_AUROC_maha"], 3))


if __name__ == "__main__":
    main()
