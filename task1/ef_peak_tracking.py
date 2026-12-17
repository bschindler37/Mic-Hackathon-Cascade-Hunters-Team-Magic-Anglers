"""Task 1, step 2: track the sharp cascade lines in the real STM maps (not the strongest peak).

Motivation: in the real maps the strongest peak is a broad flat band 10-40 meV away from E_F, so the organisers' ridge
(argmax) never sees the cascade, and resets / pinned windows came out "not identifiable" (position-feature pilot).
The maps do show thin dispersing lines that cross E_F near the integers, as in theory, riding on that background.

Method (identical for theory and experiment):
1. Column-normalise the map over |E| <= E_MAX (each column divided by its mean).
2. High-pass in energy: subtract a Gaussian-smoothed copy (BG_SIGMA meV). This removes the broad flat bands and backgrounds
   and keeps structures narrower than about BG_SIGMA.
3. Light smoothing (SM_E meV in energy, SM_NU in filling) against noise, then all local maxima per column with prominence
   >= PROM x (robust noise of the high-passed map). Each detected peak = (nu, E, prominence).
4. Features per filling column: does a sharp peak lie within TOL meV of E_F (bias 0)? Energy of the sharp peak closest to E_F.

Run:  uv run python task1/ef_peak_tracking.py
Out:  task1/figures/ef_peak_tracking.png (detected peaks on top of the maps), numbers on stdout,
      data/task1/ef_peak_tracking.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import dmft_ml
import cascade_hunters as ch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks

from dmft_ml import placement as P

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import new_data as ND

CACHE = dmft_ml.DATA_DIR / "task1"
FIGS = HERE / "figures"

E_MAX = 45.0  # meV, energy window (Oh 1c stops at +-40)
BG_SIGMA = 6.0  # meV, background removed by the high-pass
SM_E = 0.8  # meV, smoothing in energy before peak finding
SM_NU = 0.02  # filling units, smoothing along nu (real maps are noisy column to column)
PROM = 4.0  # prominence threshold in units of the robust noise of the high-passed map
TOL = 3.0  # meV, "at E_F"

SOURCES = [  # label, loader, kind
    ("CT-QMC #2 (θ 1.05, ε 6)", lambda: P.load_qmc_view(2), "theory"),
    ("IPT θ 1.06 ε 10", lambda: P.load_node_view("th1.06_xi10_eps10"), "theory"),
    ("Wong 2020 Fig. 1c", lambda: P.exp_view(ch.load_experiment("wong2020", "fig1c_low_res")), "exp"),
    ("Wong 2020 Fig. 1c high-res", lambda: P.exp_view(ch.load_experiment("wong2020", "fig1c_high_res")), "exp"),
    ("Wong 2020 Fig. 3a", lambda: P.exp_view(ch.load_experiment("wong2020", "fig3a")), "exp"),
    ("Choi 2021 Fig. 4a", lambda: P.exp_view(ch.load_experiment("choi2021natphys", "fig4a")), "exp"),
    ("Oh 2021 Fig. 1c", lambda: P.exp_view(ch.load_experiment("oh2021", "fig1c")), "exp"),
    ("Xiao 2026 Fig. 4a (QTM, flat-band k)", lambda: ND.xiao_map("fig4a", 60), "exp"),
]
THEORY = [  # more theory for line_tracking_theory.png
    SOURCES[0],
    ("CT-QMC #3 (strain 0.15 %)", lambda: P.load_qmc_view(3), "theory"),
    ("CT-QMC #4 at K (strain 0.15 %)", lambda: ND.qmc4_view("K"), "theory"),
    SOURCES[1],
]


def prepare(E, nu, M):
    o = np.argsort(nu)
    nu, M = nu[o], M[:, o]
    s = np.abs(E) <= E_MAX
    E, M = E[s], M[s]
    Mn = M / M.mean(axis=0, keepdims=True)
    dE = E[1] - E[0]
    hp = Mn - gaussian_filter1d(Mn, BG_SIGMA / dE, axis=0, mode="nearest")
    dnu = np.median(np.diff(nu))
    hp = gaussian_filter(hp, (SM_E / dE, max(SM_NU / dnu, 1e-3)), mode="nearest")
    return E, nu, Mn, hp


def robust_noise(hp):
    d = np.diff(hp, axis=0)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def detect(E, nu, hp):
    sig = robust_noise(hp)
    pk = []
    for j in range(len(nu)):
        idx, pr = find_peaks(hp[:, j], prominence=PROM * sig)
        for i, p in zip(idx, pr["prominences"]):
            pk.append((nu[j], E[i], p / sig))
    return np.array(pk).reshape(-1, 3), sig


def ef_features(E, nu, pk):
    """Per column: nearest sharp peak to E_F and whether it is within TOL."""
    near = np.full(len(nu), np.nan)
    for j, n in enumerate(nu):
        e = pk[pk[:, 0] == n, 1]
        if len(e):
            near[j] = e[np.argmin(np.abs(e))]
    at_ef = np.abs(near) <= TOL
    return near, at_ef


def ef_windows(nu, at_ef, min_len=0.1):
    """Runs of columns with a sharp peak within TOL of E_F, as (start, end) in nu; runs shorter than min_len are dropped."""
    out, i = [], 0
    while i < len(nu):
        if at_ef[i]:
            j = i
            while j + 1 < len(nu) and at_ef[j + 1]:
                j += 1
            if nu[j] - nu[i] >= min_len:
                out.append((float(nu[i]), float(nu[j])))
            i = j + 1
        else:
            i += 1
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    res = {}
    n = len(SOURCES)
    fig, axs = plt.subplots(3, n, figsize=(3.3 * n, 10.5), layout="constrained", sharey="row")
    for c, (lab, load, kind) in enumerate(SOURCES):
        E, nu, Mn, hp = prepare(*load())
        pk, sig = detect(E, nu, hp)
        near, at_ef = ef_features(E, nu, pk)
        wins = ef_windows(nu, at_ef)
        res[lab] = dict(
            kind=kind,
            noise=float(sig),
            n_peaks=int(len(pk)),
            frac_at_ef=float(np.mean(at_ef)),
            nu=nu.tolist(),
            near=[None if not np.isfinite(x) else float(x) for x in near],
            windows=wins,
        )
        print(
            f"{lab:28s} columns {len(nu):4d}  sharp peaks {len(pk):6d}  columns with a sharp peak within {TOL} meV of E_F: {np.mean(at_ef):.2f}"
        )
        print("    E_F windows (nu, >= 0.1 long):", ", ".join(f"{a:+.2f}..{b:+.2f}" for a, b in wins))
        ax = axs[0, c]
        ax.pcolormesh(nu, E, Mn, shading="auto", cmap="magma", vmin=np.percentile(Mn, 2), vmax=np.percentile(Mn, 99.5))
        ax.set_title(lab, fontsize=9)
        ax = axs[1, c]
        ax.pcolormesh(nu, E, hp, shading="auto", cmap="Greys", vmin=0, vmax=2 * np.percentile(hp, 99.5))
        if len(pk):
            ax.scatter(pk[:, 0], pk[:, 1], s=3, c="C1", lw=0)
        ax.axhspan(-TOL, TOL, color="C0", alpha=0.15, lw=0)
        ax = axs[2, c]
        ax.plot(nu, near, ".", ms=2.5, color="k")
        for a, b in wins:
            ax.axvspan(a, b, color="C0", alpha=0.25, lw=0)
        ax.set_ylim(-20, 20)
        ax.set_xlabel("ν (paper calibration)")
        for a in axs[:, c]:
            a.axhline(0, color="c", lw=0.5)
    axs[0, 0].set_ylabel("E (meV)\ncolumn-normalised map")
    axs[1, 0].set_ylabel("E (meV)\nhigh-passed, sharp peaks (orange)")
    axs[2, 0].set_ylabel("E (meV)\nsharp peak closest to E_F")
    fig.savefig(FIGS / "ef_peak_tracking.png", dpi=130)
    (CACHE / "ef_peak_tracking.json").write_text(json.dumps(res))
    print(f"figure: {FIGS / 'ef_peak_tracking.png'}")


if __name__ == "__main__":
    main()
