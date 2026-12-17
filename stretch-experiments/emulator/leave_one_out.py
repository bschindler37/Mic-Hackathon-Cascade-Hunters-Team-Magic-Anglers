"""Accuracy of the NCA emulator: leave each of the 344 cascades out, emulate it from the other 343, compare.

    uv run python stretch-experiments/emulator/leave_one_out.py

Metrics on the matcher view (broadened Af + 0.15 Ac, |E| <= 60 meV, column-normalised): Pearson correlation of the whole map
and relative L2 error. Baseline: the nearest other cascade in parameter space (one grid step = 0.02 deg, 1 in eps, 0.1 in
w0/w1, 0.15 % in strain). Output: stretch-experiments/emulator/leave_one_out.json and a summary per strain plane.
"""

import json
from pathlib import Path

import numpy as np

import dmft_ml  # noqa: F401
from dmft_ml import nca_grid as G

OUT = Path(__file__).resolve().parent

if __name__ == "__main__":
    bank = G.load_npz_bank()
    rows = G.leave_one_out(bank)
    (OUT / "leave_one_out.json").write_text(json.dumps(rows, indent=1))
    print(f"{'strain':>8} {'n':>4} {'corr median':>12} {'corr 10 %':>10} {'L2 median':>10} {'L2 nearest':>11}")
    for s in (None, 0.0, 0.1, 0.2, 0.4):
        r = [x for x in rows if s is None or abs(x["params"][3] - s) < 1e-9]
        c = np.array([x["corr"] for x in r])
        e = np.array([x["err"] for x in r])
        n = np.array([x["err_nearest"] for x in r])
        lab = "all" if s is None else f"{s:g} %"
        print(f"{lab:>8} {len(r):>4} {np.median(c):>12.3f} {np.percentile(c, 10):>10.3f} {np.median(e):>10.3f} {np.median(n):>11.3f}")
