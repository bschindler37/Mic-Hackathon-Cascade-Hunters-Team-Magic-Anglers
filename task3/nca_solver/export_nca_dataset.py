"""Export the NCA cascades as one npz per cascade, in the layout of the organisers' IPT files (theory/ipt/*.npz).

    uv run python task3/nca_solver/export_nca_dataset.py <runs dir> <spectra dir> <params dir>

Inputs: solver output ``<runs dir>/<th.._e.._w.._s..>/nu_*.npz`` (run_cascade.py), spectra ``<spectra dir>/<same name>/nu_*.npz``
(continue_dir.py, 0.25 meV grid; every second point is exported), THF parameter files ``<params dir>/th<theta>_e<eps>_w<w0w1>.json``.
Only the strain planes 0, 0.1, 0.2 and 0.4 % are exported.
Output: task3/nca_344/<name>.npz and task3/nca_344/index.csv. Load with dmft_ml.nca_data.load_nca.
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

import dmft_ml  # noqa: F401
from dmft_ml import nca_spectra as S

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "task3" / "nca_344"
STRAINS = (0.0, 0.1, 0.2, 0.4)
NAME_GRID = re.compile(r"^th(?P<theta>[\d.]+)_e(?P<eps>[\d.]+)_w(?P<w>[\d.]+)_s(?P<strain>[\d.]+)$")
W_KEEP = (
    np.abs(S.W_OUT) <= 100.0 + 1e-9
)  # the continuation grid ends at +-150; spectra are used within +-100


def export(run_dir, spec_root, pdir, kind="grid"):
    m = NAME_GRID.match(run_dir.name)
    eps, strain, theta, w0w1 = (float(m[k]) for k in ("eps", "strain", "theta", "w"))
    spec = spec_root / run_dir.name
    rows, bad, todo = [], [], []
    for f in sorted(run_dir.glob("nu_*.npz")):
        if f.name.endswith((".spec.npz", ".tmp.npz")):
            continue
        g = spec / f.name
        if not g.exists():  # solved but not continued yet (task3/nca_solver/continue_dir.py)
            todo.append(round(float(f.stem[3:]), 4))
            continue
        z, s = np.load(f, allow_pickle=True), np.load(g)
        keep = np.isin(np.round(s["w"] * 4).astype(int), np.round(S.W_OUT[W_KEEP] * 4).astype(int))
        assert keep.sum() == W_KEEP.sum()
        nu = round(float(z["nu_target"]), 4)
        if not (bool(z["converged"]) and float(s["noise"]) <= S.NOISE_MAX):
            bad.append(nu)
            continue
        n_f = float(np.real(np.diag(z["dm"])[8:]).mean())
        rows.append(
            (
                nu,
                float(z["nu"]),
                float(z["mu"]),
                n_f,
                float(s["noise"]),
                s["A_f"][keep],
                s["A_c"][keep],
            )
        )
    rows.sort(key=lambda r: r[0])
    meta0 = json.loads(
        str(np.load(next(iter(sorted(run_dir.glob("nu_*.npz")))), allow_pickle=True)["meta"])
    )
    pfile = pdir / f"th{theta:g}_e{eps:g}_w{w0w1:g}.json"
    if not pfile.exists():
        pfile = pdir / f"th{theta:.2f}_e{eps:g}_w{w0w1:g}.json"
    params = {
        "point": {"theta": theta, "w0w1": w0w1, "xi_nm": 10, "eps": eps, "strain_percent": strain},
        "thf": json.loads(pfile.read_text()) if pfile.exists() else None,
        "model": meta0["model"],
        "solver_settings": {
            k: meta0[k] for k in ("solver", "order", "nk_param", "nk", "nw", "tol_sig", "tol_dm")
        },
        "continuation": {
            **S.SCHEME,
            "noise_max": S.NOISE_MAX,
            "input": "gloc_diag, each of 12 components separately",
        },
        "nu_dropped": sorted(bad),
        "nu_solved_without_spectrum": sorted(todo),
    }
    name = f"th{theta:.2f}_w{w0w1:g}_xi10_eps{eps:g}_s{strain:g}"
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / f"{name}.npz",
        w=S.W_OUT[W_KEEP],
        nu=np.array([r[1] for r in rows]),
        A_f=np.array([r[5] for r in rows], np.float32),
        A_c=np.array([r[6] for r in rows], np.float32),
        mu=np.array([r[2] for r in rows]),
        n_f=np.array([r[3] for r in rows]),
        noise=np.array([r[4] for r in rows]),
        T_K=11.6,
        params_json=json.dumps(params),
        solver="THF (+ heterostrain) + single-site DMFT, NCA (triqs_xca, order 1) on Matsubara frequencies; mean field lmf; "
        "spectra by analytic continuation of G_loc",
    )
    nus = np.array([r[0] for r in rows])
    return {
        "name": name,
        "theta": theta,
        "eps": eps,
        "w0w1": w0w1,
        "xi_nm": 10.0,
        "T_K": 11.6,
        "strain_percent": strain,
        "n_points": len(rows),
        "n_dropped": len(bad),
        "nu_min": float(nus.min()),
        "nu_max": float(nus.max()),
        "nu_step": float(np.round(np.median(np.diff(nus)), 2)),
        "run": run_dir.name,
        "set": kind,
    }


if __name__ == "__main__":
    runs, spec_root, pdir = (Path(a) for a in sys.argv[1:4])
    idx = []
    for d in sorted(runs.iterdir()):
        m = NAME_GRID.match(d.name) if d.is_dir() else None
        if m and min(abs(float(m["strain"]) - x) for x in STRAINS) < 1e-9:
            idx.append(export(d, spec_root, pdir))
    idx.sort(key=lambda r: (r["strain_percent"], r["eps"], r["theta"], r["w0w1"]))
    with open(OUT / "index.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(idx[0]))
        wr.writeheader()
        wr.writerows(idx)
    print(len(idx), "cascades,", sum(r["n_points"] for r in idx), "fillings,", sum(r["n_dropped"] for r in idx), "dropped")
