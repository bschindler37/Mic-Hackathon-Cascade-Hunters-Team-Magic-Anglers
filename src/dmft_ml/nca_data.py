"""NCA cascades shipped in the repo (``task3/nca_344/``), in the layout of the organisers' IPT files.

    import dmft_ml
    from dmft_ml import nca_data
    nca_data.nca_index()                       # list of dicts: name, theta, eps, w0w1, strain_percent, n_points, ...
    c = nca_data.load_nca("th1.05_w0.8_xi10_eps6_s0.15")   # TheoryCascade: w, nu, Af, Ac, meta

Differences from the IPT grid: the energy grid is +-100 meV in steps of 0.5 meV; strained cascades cover nu = -4..4 and are
not particle-hole symmetric (never mirrored); fillings that did not converge or whose analytic continuation was too noisy
are left out (``meta["params"]["nu_dropped"]``). See ``task3/nca_344/README.md``.
"""

import csv
import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[2] / "task3" / "nca_344"
_NUM = ("theta", "eps", "w0w1", "xi_nm", "T_K", "strain_percent", "nu_min", "nu_max", "nu_step")
_INT = ("n_points", "n_dropped")


def nca_index():
    with open(DIR / "index.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r.update({k: float(r[k]) for k in _NUM})
        r.update({k: int(r[k]) for k in _INT})
    return rows


def load_nca(name, mirror=True):
    """NCA cascade as a ``cascade_hunters`` TheoryCascade. ``mirror`` adds nu < 0 by particle-hole symmetry for
    unstrained cascades only (A(w, -nu) = A(-w, nu)); strained cascades already hold both signs."""
    from cascade_hunters._pseudoexp import TheoryCascade
    from cascade_hunters.io import mirrored

    r = np.load(DIR / f"{name}.npz")
    params = json.loads(str(r["params_json"]))
    meta = {
        "name": name,
        "params": params,
        "T": float(r["T_K"]),
        "solver": str(r["solver"]),
        "mu": r["mu"],
        "n_f": r["n_f"],
        "noise": r["noise"],
        "nu_exact": r["nu"],
        "strain_percent": params["point"]["strain_percent"],
    }
    c = TheoryCascade(
        r["w"], np.round(r["nu"], 2), r["A_f"].astype(float), r["A_c"].astype(float), meta
    )
    return mirrored(c) if mirror and meta["strain_percent"] == 0 else c
