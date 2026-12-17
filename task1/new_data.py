"""Loaders for the Xiao 2026, Yu 2022 and Zhang 2026 data and for their theory counterparts (CT-QMC #4, NCA).

The Xiao and Yu data are not openly licensed (shared by their authors for the hackathon) and are not part of this
repository; they come with the organisers' dataset. Cite the papers
(J. Xiao et al., Nature 653, 68 (2026); U. Zondiner et al., Nature 582, 203 (2020); J. Yu et al., Nat. Phys. 18, 825 (2022),
acknowledge the Feldman group, Stanford).

The files are read from the active dataset (`dmft_ml` points `cascade_hunters` at `data/cascade-hunters`).
"""

from __future__ import annotations

import dmft_ml  # noqa: F401  (before cascade_hunters)
import cascade_hunters as ch
import numpy as np
from scipy.interpolate import CubicSpline

from dmft_ml import nca_data
from dmft_ml import placement as P

A_GRAPHENE = 0.246  # nm


def new_dir():
    d = ch.io.data_dir() / "experiment"
    if not ((d / "xiao2026").is_dir() and (d / "yu2022").is_dir()):
        raise FileNotFoundError("xiao2026 / yu2022 not found: download the dataset (scripts/get_data.py)")
    return d


def load(ds, panel):
    return dict(np.load(new_dir() / ds / f"{panel}.npz"))


def xiao_map(panel, emax=140.0, dnu=0.05, refine=0.5):
    """Xiao Fig. 4a (flat-band momentum) / 4b (Gamma) as (E, nu, M[E, nu]) on a rectangular grid.

    The bias gates the sample (nu changes by 1.6 over +-140 mV within one gate step), so every bias row is interpolated from its own
    filling axis onto a common one; only fillings measured at every |E| <= emax are kept. Native steps: 2 mV, 0.11 in nu. The bias
    axis is refined with a cubic spline: the line tracking allows 1.5 meV of upward movement per column, less than the native 2 mV.
    """
    z = load("xiao2026", panel)
    s = np.abs(z["bias"]) <= emax
    E, n2, M = z["bias"][s], z["nu_2d"][s], z["didv"][s]
    nu = np.arange(np.ceil(n2[:, 0].max() / dnu), np.floor(n2[:, -1].min() / dnu) + 1) * dnu
    R = np.array([np.interp(nu, n, m) for n, m in zip(n2, M)])
    if refine:
        Ef = np.arange(E[0], E[-1] + 1e-9, refine)
        E, R = Ef, CubicSpline(E, R, axis=0)(Ef)
    return E, nu, R


def qmc4(k):
    """CT-QMC #4 (THF, 0.15 % strain, 11.6 K): (nu, w, A) at momentum 'K' or 'G', on a uniform 0.25 meV grid."""
    d = np.loadtxt(ch.io.data_dir() / f"theory/qmc/cascade_plot_4/aw_tot_{k}.dat")
    nu, w = np.unique(d[:, 0]), np.unique(d[:, 1])
    A = np.abs(d[np.lexsort((d[:, 1], d[:, 0])), 2].reshape(len(nu), len(w)))  # stored negative (like Im G)
    wu = np.arange(-200.0, 200.0 + 1e-9, 0.25)
    return nu - 12.0, wu, np.array([np.interp(wu, w, a) for a in A])


def qmc4_view(k, emax=100.0):
    nu, w, A = qmc4(k)
    M = P.broaden(A, w, 6.0, 1.0, 0.5)  # as placement.theory_view, but with a free energy range
    s = np.abs(w) <= emax
    return w[s], nu, M[:, s].T


def nca_view(name):
    return P.cascade_view(nca_data.load_nca(name))


def cells_per_cm2(theta):
    """Density of one electron per moire cell (nu = 1) in cm^-2."""
    L = A_GRAPHENE / (2 * np.sin(np.deg2rad(theta) / 2))
    return 1e14 / (np.sqrt(3) / 2 * L**2)
