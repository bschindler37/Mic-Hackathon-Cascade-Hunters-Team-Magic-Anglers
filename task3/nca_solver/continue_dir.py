"""Spectra of the fillings of one cascade directory, for machines without the full package (e.g. the cluster).

Same scheme and output files as ``dmft_ml.nca_spectra.continue_filling`` (factor, floor, eta below must match its SCHEME):
every column of ``gloc_diag`` is continued with ``continue_smooth_auto`` and the 12 spectra are summed.

python task3/nca_solver/continue_dir.py <cascade dir> <output dir> [--nproc 14] [--step10 1] [--dw 0.25]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dmft_ml.dmft import continuation as C

FACTOR, FLOOR, ETA = 10.0, 1e-7, 0.5


def one(args):
    src, dst, W_OUT = args
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    z = np.load(src, allow_pickle=True)
    wn, g = np.asarray(z["wn"], float), np.asarray(z["gloc_diag"])
    grid = C.smooth_grid(w_in=150.0, h_in=0.5)
    A = np.zeros((len(W_OUT), 12))
    done, noise = [], 0.0
    for i in range(12):
        for j in done:
            if np.max(np.abs(g[:, i] - g[:, j])) < 1e-9:
                A[:, i] = A[:, j]
                break
        else:
            pe = C.continue_smooth_auto(
                wn, g[:, i], grid=grid, static=0.0, factor=FACTOR, floor=FLOOR
            )
            A[:, i] = pe.spectral(W_OUT, eta=ETA)
            noise = max(noise, float(pe.info["noise"]))
            done.append(i)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        w=W_OUT,
        nu=float(z["nu"]),
        converged=bool(z["converged"]),
        noise=noise,
        A_tot=A.sum(1),
        A_f=A[:, 8:].sum(1),
        A_c=A[:, :8].sum(1),
    )
    tmp.rename(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--nproc", type=int, default=14)
    ap.add_argument(
        "--step10",
        type=float,
        default=0,
        help="keep fillings with round(|nu| * 10) divisible by this (0: all)",
    )
    ap.add_argument("--dw", type=float, default=0.5, help="step of the output energy grid (meV)")
    a = ap.parse_args()
    w_out = np.arange(-150.0, 150.0 + 1e-9, a.dw)
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    jobs = []
    for f in sorted(src.glob("nu_*.npz")):
        if f.name.endswith((".spec.npz", ".tmp.npz")):
            continue
        x = abs(float(f.stem[3:])) * 10
        if a.step10 and (abs(x - round(x)) > 1e-6 or round(x) % a.step10):
            continue
        jobs.append((f, dst / f.name, w_out))
    print(src.name, len(jobs), "fillings", flush=True)
    with ProcessPoolExecutor(a.nproc) as ex:
        list(ex.map(one, jobs, chunksize=1))
    print("done", src.name, flush=True)
