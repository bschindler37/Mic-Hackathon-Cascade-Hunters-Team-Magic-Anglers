"""Real-axis spectra of the NCA cascades from the stored Matsubara G_loc (used by task3/nca_solver/).

Every column ``gloc_diag[:, i]`` of a ``nu_*.npz`` file of ``run_cascade.py`` is continued with ``continue_smooth_auto``
(scheme ``SCHEME``) and the 12 spectra are summed: A_f (orbitals 8-11), A_c (0-7), A_tot. A filling is left out of the
dataset if the solver did not converge or the continuation noise exceeds ``NOISE_MAX`` (max over the 12 columns).
"""

import numpy as np

from dmft_ml.dmft import continuation as C

SCHEME = {"factor": 10.0, "floor": 1e-7, "eta": 0.5}
NOISE_MAX = 1e-5
W_OUT = np.arange(-150.0, 150.0 + 1e-9, 0.5)


def continue_filling(npz_path, scheme=None):
    """Recompute the spectra of one filling. Returns dict(nu, converged, noise, w, A_tot, A_cols)."""
    s = dict(SCHEME if scheme is None else scheme)
    z = np.load(npz_path, allow_pickle=True)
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
                wn, g[:, i], grid=grid, static=0.0, factor=s["factor"], floor=s["floor"]
            )
            A[:, i] = pe.spectral(W_OUT, eta=s["eta"])
            noise = max(noise, float(pe.info["noise"]))
            done.append(i)
    return {
        "nu": float(z["nu"]),
        "converged": bool(z["converged"]),
        "noise": noise,
        "A_tot": A.sum(1),
        "A_f": A[:, 8:].sum(1),
        "A_c": A[:, :8].sum(1),
    }
