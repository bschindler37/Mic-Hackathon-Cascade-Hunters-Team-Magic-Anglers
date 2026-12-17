"""Task lists for the 344 NCA cascades: the 86 nodes of the organisers' IPT grid at strain 0, 0.1, 0.2 and 0.4 %.

Writes <out>/params/<node>.json and one task file per strain, <out>/tasks_s<strain>.txt. Each line is one chunk of
fillings of one cascade (`run_cascade.py`, T = 11.6 K, filling step 0.1; unstrained: 0..4, mirrored on loading;
strained: -4..4 with the valley sectors). Run the lines as array jobs; a rerun of a line resumes where it stopped.
Usage: python task3/nca_solver/make_tasks.py <out dir> [--strains 0,0.1,0.2,0.4] [--chunks 8]
"""

import argparse
from pathlib import Path

import numpy as np

import dmft_ml  # noqa: F401
import cascade_hunters as ch
from cascade_hunters import params as P

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--strains", default="0,0.1,0.2,0.4")
ap.add_argument("--chunks", type=int, default=8, help="chunks of fillings per strained cascade (half for unstrained)")
a = ap.parse_args()
out = Path(a.out).resolve()
(out / "params").mkdir(parents=True, exist_ok=True)
(out / "logs").mkdir(exist_ok=True)
run = Path(__file__).resolve().parent / "run_cascade.py"
common = "--order 1 --T 11.6 --tol-sig 0.02 --maxit 150"
for s in [float(x) for x in a.strains.split(",") if x]:
    lines = []
    for n in ch.theory_index():
        tag = f"th{n['theta']:.2f}_e{n['eps']:g}_w{n['w0w1']:g}"
        P.write_params(out / "params" / f"{tag}.json", theta=n["theta"], eps=n["eps"], w0w1=n["w0w1"])
        grid = np.round(np.arange(-4 if s > 0 else 0, 4.0001, 0.1), 4)
        extra = f"--strain {s:g} --conserved valley" if s > 0 else "--strain 0"
        d = f"{tag}_s{s:g}"
        for i, chunk in enumerate(np.array_split(grid, a.chunks if s > 0 else a.chunks // 2)):
            nus = ",".join(f"{x + 0.0:.4f}" for x in chunk)
            lines.append(f"IPT_PARAMS={out}/params/{tag}.json python {run} {extra} --nus={nus} --dir {out}/{d} {common} "
                         f"> {out}/logs/{d}_{i}.log 2>&1")  # fmt: skip
    (out / f"tasks_s{s:g}.txt").write_text("\n".join(lines) + "\n")
    print(f"strain {s:g}: {len(lines)} tasks")
