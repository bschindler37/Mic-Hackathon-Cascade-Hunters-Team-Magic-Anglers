"""Format check of a task 2 submission CSV against the test (or dev) ids of the dataset.

    uv run python scripts/check_submission.py submission/task2_test.csv [test|dev]
"""

import sys

import dmft_ml  # noqa: F401  (first: sets the dataset path)
import cascade_hunters as ch
import numpy as np
import pandas as pd

COLS = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]

if __name__ == "__main__":
    path, split = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "test")
    d = pd.read_csv(path)
    ids = list(ch.pseudo_ids(split))
    errors = []
    if list(d.columns) != COLS:
        errors.append(f"columns {list(d.columns)} != {COLS}")
    if len(d) != len(ids) or set(d["id"]) != set(ids) or d["id"].duplicated().any():
        errors.append(f"ids: {len(d)} rows, {d['id'].nunique()} unique, expected the {len(ids)} {split} ids")
    num = d[[c for c in COLS[1:] if c in d]].to_numpy(float)
    if not np.isfinite(num).all():
        errors.append("non-finite numbers")
    if (d.get("theta_sigma", pd.Series([1])) <= 0).any() or (d.get("eps_sigma", pd.Series([1])) <= 0).any():
        errors.append("non-positive sigma")
    print("OK" if not errors else "FAILED", path, f"({len(d)} rows, split {split})")
    for e in errors:
        print("  -", e)
    sys.exit(1 if errors else 0)
