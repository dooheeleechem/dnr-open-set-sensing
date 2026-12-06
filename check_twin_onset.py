"""Check of the exposure timing in the Twin Gas Sensor Arrays recordings.

The feature windows in extract_twin.py are cut at the valve events of the
published protocol (gas admitted at 50 s, withdrawn at 150 s). This script
verifies those instants against the recordings themselves. Every recording is
interpolated onto a common 0.5 s grid; each sensor trace is expressed as its
absolute deviation from the pre-exposure baseline (median over 0-45 s) divided
by the largest deviation in that trace; the eight sensors are averaged, and the
recordings are averaged. From the mean trajectory it reports the time at which
the rise reaches 10% of the peak, the time of the peak, and the time at which
the response has fallen to 90% of the peak.

All 640 recordings are used, so the result involves no random selection.
Reads data_twin/twin+gas+sensor+arrays.zip, writes results/twin_onset.json.
The --start/--stop options let the pass over the archive be split into chunks;
partial sums are kept in results/twin_onset_partial.npz.
"""
from __future__ import annotations
import argparse, io, json, os, zipfile
import numpy as np, pandas as pd

GRID = np.arange(0.0, 600.0, 0.5)
BASE_END = 45.0
PART = "results/twin_onset_partial.npz"


def trajectory(d):
    t, X = d[:, 0], d[:, 1:].astype(np.float64)
    base = np.median(X[t < BASE_END], 0)
    dev = np.abs(X - base)
    dev = dev / (dev.max(0) + 1e-12)
    return np.interp(GRID, t, dev.mean(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    a = ap.parse_args()
    z = zipfile.ZipFile("data_twin/twin+gas+sensor+arrays.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".txt"))
    stop = len(names) if a.stop is None else min(a.stop, len(names))
    if a.start > 0 and os.path.exists(PART):
        p = np.load(PART); total, n = p["total"], int(p["n"])
        assert n == a.start, f"partial sums cover {n} recordings, expected {a.start}"
    else:
        total, n = np.zeros_like(GRID), 0
    for name in names[a.start:stop]:
        d = pd.read_csv(io.BytesIO(z.read(name)), sep=r"\s+", header=None,
                        dtype=np.float32).values
        total += trajectory(d); n += 1
    np.savez(PART, total=total, n=n)
    print(f"processed {n}/{len(names)}")
    if n < len(names):
        return
    m = total / n
    ipk = int(np.argmax(m)); pk = m[ipk]
    onset = GRID[np.argmax(m >= 0.10 * pk)]
    half = GRID[np.argmax(m >= 0.50 * pk)]
    after = np.where(m[ipk:] <= 0.90 * pk)[0]
    fall90 = GRID[ipk + after[0]]
    out = {"n_recordings": n, "grid_step_s": 0.5,
           "rise_10pct_s": float(onset), "rise_50pct_s": float(half),
           "peak_s": float(GRID[ipk]), "fall_to_90pct_s": float(fall90),
           "signal_at_50s_rel_peak": round(float(m[GRID == 50.0][0] / pk), 3),
           "signal_at_150s_rel_peak": round(float(m[GRID == 150.0][0] / pk), 3)}
    with open("results/twin_onset.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(out)


if __name__ == "__main__":
    main()
