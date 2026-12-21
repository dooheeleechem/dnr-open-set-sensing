"""
Check of the physical quantity recorded in the twin gas sensor arrays dataset.

The UCI variable description gives each column as the sensor resistance in kOhm,
while the dataset summary refers to conductivity. The four analytes (ethanol,
ethylene, carbon monoxide, methane) are reducing gases, which lower the
resistance of n-type metal-oxide sensors and raise their conductance. For every
recording this script compares the median of each sensor over the last 30 s of
exposure (120-150 s) with its pre-exposure baseline (median over 0-45 s) and
reports how often the signal falls. A falling signal identifies the recorded
quantity as resistance.

Reads data_twin/twin+gas+sensor+arrays.zip, writes results/twin_units.json.
"""
from __future__ import annotations
import io, json, re, zipfile
import numpy as np, pandas as pd

BASE_END, LATE = 45.0, (120.0, 150.0)


def main():
    z = zipfile.ZipFile("data_twin/twin+gas+sensor+arrays.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".txt"))
    rows = []
    for n in names:
        d = pd.read_csv(io.BytesIO(z.read(n)), sep=r"\s+", header=None, dtype=np.float32).values
        t, X = d[:, 0], d[:, 1:]
        base = np.median(X[t < BASE_END], 0)
        late = np.median(X[(t >= LATE[0]) & (t <= LATE[1])], 0)
        rel = (late - base) / base
        rows.append({"gas": re.search(r"_G(\w\w)_", n).group(1),
                     "median_relative_change": float(np.median(rel)),
                     "fraction_of_sensors_falling": float((rel < 0).mean())})
    r = pd.DataFrame(rows)
    out = {"n_recordings": int(len(r)),
           "n_recordings_with_falling_median_signal": int((r.median_relative_change < 0).sum()),
           "by_gas": {g: {"n": int(len(s)),
                          "median_relative_change": round(float(s.median_relative_change.median()), 3),
                          "fraction_of_recordings_with_all_sensors_falling":
                              round(float((s.fraction_of_sensors_falling == 1).mean()), 3)}
                      for g, s in r.groupby("gas")}}
    print(json.dumps(out, indent=2))
    with open("results/twin_units.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
