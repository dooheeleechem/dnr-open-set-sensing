# Drift-to-Novelty Ratio (DNR) for open-set evaluation of gas sensor arrays

Analysis code for the manuscript

> **When Drift Outweighs Novelty: A Drift-to-Novelty Ratio for Open-Set Evaluation of Gas Sensor Arrays**
> Seungmin Kang and Doo-Hee Lee

The drift-to-novelty ratio places the displacement of a known class and the
separation of an unknown class on one scale, so that the difficulty of an
open-set evaluation can be reported alongside openness. This repository
reproduces every number, table and figure in the paper.

## Datasets

None of the raw data is redistributed here. Download from the UCI Machine
Learning Repository and place as shown.

| Dataset | DOI | Place under |
|---|---|---|
| Gas Sensor Array Drift | [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W) | `data/Dataset/batch{1..10}.dat` |
| Gas Sensor Array Drift at Different Concentrations | [10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M) | `data_conc/batch{1..10}.dat` |
| Twin gas sensor arrays | [10.24432/C5MW3K](https://doi.org/10.24432/C5MW3K) | `data_twin/twin+gas+sensor+arrays.zip` |

All three are distributed under CC BY 4.0. The twin archive is 195 MB
compressed and 2.77 GB expanded; `extract_twin.py` streams it from the zip
without expanding it to disk.

For convenience, `twin_features.csv` contains the 640 x 64 feature matrix that
`extract_twin.py` produces, so the replication analysis can be run without
downloading the raw traces.

## Reproducing the paper

```bash
pip install -r requirements.txt

python analysis_main.py      # 95 splits, DNR, AUROC, MMD, PAD  -> raw_results.csv
python analysis_extra.py     # cluster bootstrap, detector-specific rho, segmented fit
python analysis_extra2.py    # oracle compensation, centroid-only DNR intervals
python analysis_dnr_ci.py    # full-pipeline per-split DNR intervals (run repeatedly)
python analysis_conc.py      # concentration confounding control
python extract_twin.py       # feature extraction from raw twin traces
python check_twin_onset.py   # exposure timing check on all 640 raw twin recordings
python check_twin_units.py   # recorded quantity is resistance: the signal falls under all four reducing gases
python analysis_twin.py      # replication on 80 board-pair splits
python analysis_twin_extra.py  # twin breakpoint and feature sanity checks
python analysis_paired_boot.py   # paired |rho| differences, analyte-resampled twin intervals, leave-one-board-out
python analysis_mmd_sensitivity.py  # MMD estimator and bandwidth sensitivity (reads data/Dataset)
python analysis_ratio_form.py    # leave-one-batch-out on the primary dataset, test of the ratio form

python make_figure1.py       # openness is blind        (Figure 1)
python make_figure2.py       # DNR core results         (Figure 2)
python make_figure4.py       # external replication     (Figure 3)
python make_figure3.py       # DNR landscape            (Figure S1)
python make_toc.py           # table-of-contents graphic
```

The script names follow the order in which the analyses were written, not the
figure order in the submitted manuscript. `make_figure4.py` produces Figure 3 and
`make_figure3.py` produces Figure S1 of the supplementary material.

Every script fixes the same seed (`SEED = 20260822`), reads from `results/` and
writes to `results/`. The output files listed below ship at the repository root,
so copy them into `results/` before running any script that consumes them, or
regenerate them with the analysis scripts.

## Outputs included here

| File | Contents |
|---|---|
| `raw_results.csv` | per-split DNR, AUROC and competing descriptors, 100 rows |
| `experiment_summary.json` | headline statistics of the primary analysis |
| `extra_statistics.json` | cluster bootstrap intervals, descriptor x detector table, segmented regression |
| `extra_statistics2.json` | compensation with and without unknown contamination; its `dnr_uncertainty` block is the superseded fixed-metric run and is not what the paper reports |
| `dnr_uncertainty.csv` | per-split DNR interval, metric held fixed |
| `dnr_uncertainty_full.csv` | per-split DNR interval, whole estimation chain re-fitted per resample |
| `dnr_uncertainty_full.json` | summary of the full-pipeline intervals (the 28 / 25 / 42 split and 32.9% median width reported in the paper) |
| `concentration_analysis.json` | concentration descriptors, partial correlations, restricted-window reanalysis |
| `twin_features.csv` | 640 x 64 features derived from the twin arrays raw traces |
| `twin_results.csv` | per-split DNR and AUROC for the 80 board-pair splits |
| `twin_analysis.json` | replication correlations with cluster bootstrap intervals |
| `twin_extra.json` | twin breakpoint, closed-set and board-identification checks |
| `twin_onset.json` | timing of the mean response in the raw twin recordings (SI Section S1) |
| `twin_units.json` | direction of the raw twin signal under exposure, which identifies it as resistance (SI Section S1) |
| `paired_bootstrap.json` | paired cluster bootstrap differences in \|rho\| (DNR vs d_drift, MMD ratio vs magnitude), twin intervals by resampling unit, leave-one-board-out correlations (SI Section S3) |
| `mmd_sensitivity.json`, `mmd_sensitivity.csv` | MMD numerator and denominator per split under four estimator x bandwidth variants (SI Section S4) |
| `ratio_form.json` | leave-one-batch-out correlations on the primary dataset; log-linear model with separate coefficients for d_drift and d_novel against the ratio model, on both datasets (SI Section S5) |

## Notes on method

- Distances are Mahalanobis under a Ledoit-Wolf shrunk pooled within-class
  covariance, estimated from the source known classes only. Euclidean and
  energy-distance variants are computed in parallel.
- `d_novel` uses the unknown class **in the target batch**, so that drift
  compensation is able to affect it.
- The twin files record sensor resistance, which falls on exposure to the four
  reducing gases (`check_twin_units.py`), whereas the response in the drift
  dataset rises. `extract_twin.py` therefore negates each trace before computing
  the features, so that the transient features (EMA maximum over the rising
  phase, minimum over the decaying phase) capture the transient as they do in the
  drift dataset. Versions before 2.9 computed them on the un-negated trace, where
  they captured little more than noise; all twin results were regenerated.
- Twin-array features are cut at the valve events of the published acquisition
  protocol: 50 s of carrier air, 100 s of gas, 450 s of purging, so the baseline
  window is 0-45 s, the rising phase 50-150 s and the decaying phase 150-300 s.
  Averaged over all 640 recordings on a common 0.5 s grid, the normalized
  response reaches 10% of its maximum at 55.0 s, is still at 99.8% of the maximum
  at 150 s and has fallen to 90% of it by 160.0 s, which is the protocol plus
  sensor lag (`check_twin_onset.py`).
- Confidence intervals for correlations are cluster bootstrap intervals. On the
  primary dataset they are the union of the batch-pair and the analyte
  resampling; this is a deliberately conservative sensitivity interval, not a
  formal multiway cluster interval. On the twin dataset the reported intervals
  resample the 10 unordered board pairs, because only four analytes exist; the
  analyte-resampled intervals are in `paired_bootstrap.json`. Resampling splits
  independently understates the uncertainty because a batch pair contributes up
  to six splits.
- MMD uses the median-heuristic bandwidth fitted separately on each pair of
  samples compared, so the two terms of the ratio are evaluated under their own
  kernels. `analysis_mmd_sensitivity.py` repeats the computation with one
  bandwidth per split and with the biased estimator; no term is negative on any
  split under any variant, and the ratio's correlation rises under a common
  bandwidth.
- Batch pairs share batches (batch 1 is the source of every Setting 1 pair), which
  resampling batch pairs does not capture. `analysis_ratio_form.py` recomputes the
  primary correlation with each batch excluded in turn, and tests the ratio form
  by fitting a log-linear model with separate coefficients for `d_drift` and
  `d_novel`: a ratio corresponds to equal and opposite coefficients.
- Per-split DNR intervals re-fit the standardization, the shrunk covariance and
  the centroids on every bootstrap resample. Holding the metric fixed narrows
  the interval by a factor of 1.5 in median width.
- Compensation is computed in a deployable variant, with alignment statistics
  from the entire target batch, and an oracle variant, with statistics from
  known target samples only. The contrast isolates the effect of unknown
  samples entering the transformation.

## Citation

Cite the manuscript, and the datasets under their own DOIs.

## License

MIT for the code. The datasets keep their own CC BY 4.0 licenses.
