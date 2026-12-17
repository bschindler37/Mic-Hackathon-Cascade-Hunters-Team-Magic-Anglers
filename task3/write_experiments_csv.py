"""Write the Task 3 table of the four measured maps (submission/task3_experiments.csv).

    uv run python task3/fit_fixed_theta.py          # writes task3/results/fixed_theta/result.json
    uv run python task3/write_experiments_csv.py

Reads task3/results/fixed_theta/result.json (NCA templates, theta preset from the papers, final distance ``Ds`` = six feature
families plus the splitting at neutrality). One row per map: the best template (eps, w0/w1, strain), its distance, the
near-best ranges (templates within 0.02 of the best distance; no statistical meaning, ';'-joined) and the splitting of the
template and of the measured map.
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dmft_ml  # noqa: E402  (first: points cascade_hunters at the dataset)
from place import PANELS  # noqa: E402

SRC = HERE / "results" / "fixed_theta" / "result.json"
DST = dmft_ml.REPO_ROOT / "submission" / "task3_experiments.csv"
COLUMNS = ["dataset", "panel", "label", "theta", "theta_source", "eps", "eps_near_min", "eps_near_max", "w0w1", "w0w1_near",
           "strain_percent", "strain_near", "distance", "splitting_meV", "splitting_measured_meV"]  # fmt: skip


def join(values):
    return ";".join(f"{v:g}" for v in values)


def main():
    res = json.loads(SRC.read_text())
    rows = []
    for ds, panel, lab, _ in PANELS:
        r = res[lab]
        d = r["Ds"]
        b = d["best"]
        rows.append(dict(dataset=ds, panel=panel, label=lab, theta=b["theta"], theta_source="paper", eps=b["eps"],
                         eps_near_min=d["eps_near"][0], eps_near_max=d["eps_near"][1], w0w1=b["w0w1"], w0w1_near=join(d["w_near"]),
                         strain_percent=b["strain"], strain_near=join(d["strain_near"]), distance=round(d["D"], 4),
                         splitting_meV=round(b["split"], 2), splitting_measured_meV=round(r["split_measured"][0], 2)))  # fmt: skip
    DST.parent.mkdir(parents=True, exist_ok=True)
    with open(DST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {DST}")


if __name__ == "__main__":
    main()
