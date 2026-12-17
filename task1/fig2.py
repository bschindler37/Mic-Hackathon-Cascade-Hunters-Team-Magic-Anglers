"""Figure 2 of the report: the cascade in CT-QMC and in the measurements.

a, b  CT-QMC without strain (cascade_plot_2) and with strain 0.15 % (cascade_plot_3): dI/dV maps, arrows = line at constant energy
c     Wong 2020 Fig. 3a, measured
d     speed of the drop -dE/dnu: lower edge of the remote bands in Wong 3a, line at the Gamma point of CT-QMC (cascade_plot_4); peaks = jumps
e     filling of the jumps on the electron side from chemical-potential measurements (Xiao, Yu, Zhang) and from theory (CT-QMC with strain, IPT)

Run:  uv run python task1/figures.py        (draws Figures 1 and 2 into task1/figures/)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

import dmft_ml  # noqa: F401  (before cascade_hunters)

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figures"
sys.path.insert(0, str(HERE))
import compressibility as K
import ef_peak_tracking as T
import new_data as ND
import xiao_vs_qmc as X

from dmft_ml import placement as P

BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
SRC = {l: f for l, f, _ in T.SOURCES}


def gamma_line(view, lo, hi, sm):
    E, nu, M = view
    s = (nu >= -3.9) & (nu <= 3.8)
    nu, M = nu[s], gaussian_filter1d(M[:, s], sm / (E[1] - E[0]), axis=0)
    st = max(1, int(round(0.5 / (E[1] - E[0]))))
    e = gaussian_filter1d(X.ridge(E[::st], nu, M[::st], lo, hi), 0.05 / np.median(np.diff(nu)))
    d, r, h = X.resets(nu, e)
    return nu, d, r, h


def band_edge(view, lo, hi, sm=1.5):
    """Lower edge of the remote bands above E_F (steepest rise of log dI/dV), traced like the Gamma line; it follows the chemical potential."""
    E, nu, M = view
    s = (nu >= -3.9) & (nu <= 3.85)
    nu = nu[s]
    L = gaussian_filter1d(np.log(np.clip(M[:, s], 0.05, None)), sm / (E[1] - E[0]), axis=0)
    e = gaussian_filter1d(X.ridge(E, nu, np.clip(np.gradient(L, E, axis=0), 0, None), lo, hi), 0.05 / np.median(np.diff(nu)))
    d, r, h = X.resets(nu, e)
    return nu, d, r, h


def figure2():
    """Figure 2: CT-QMC without / with strain and Wong 3a (a-c), speed of the drop (d), jump fillings of five measurements and four theories (e)."""
    fig = plt.figure(figsize=(7.0, 2.6))
    tops = [fig.add_axes([0.065 + 0.190 * i, 0.60, 0.178, 0.335]) for i in range(3)]
    axe, axf = fig.add_axes([0.065, 0.125, 0.558, 0.285]), fig.add_axes([0.792, 0.125, 0.200, 0.81])
    w3a = SRC["Wong 2020 Fig. 3a"]()
    maps = [("a  CT-QMC, no strain", P.load_qmc_view(2)), ("b  with strain 0.15 %", P.load_qmc_view(3)), ("c  Wong 3a, measured", w3a)]
    for i, (lab, v) in enumerate(maps):
        E, nu, Mn, _ = T.prepare(*v)
        ax = tops[i]
        s = (nu >= -4) & (nu <= 4)
        w = np.abs(E) <= 30
        Z = Mn[w][:, s]
        ax.pcolormesh(nu[s], E[w], Z, shading="auto", cmap="magma", vmin=np.percentile(Z, 2), vmax=np.percentile(Z, 99.5), rasterized=True)
        ax.axhline(0, color="c", lw=0.5)
        ax.set_title(lab, loc="left", pad=3)
        ax.set(xticks=(-3, -2, -1, 0, 1, 2, 3), ylim=(-30, 30), yticks=(-20, 0, 20))
        ax.set_xlabel("filling ν", labelpad=1)
        ax.tick_params(length=2.5, pad=2)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("energy (meV)", labelpad=1)
        if i:  # the constant-energy line
            for x, y, dy in ((-2.0, {1: 10, 2: 13.5}[i], 13), (2.3, {1: -9.5, 2: -14}[i], -13)):
                ax.annotate(
                    "", (x, y), (x, y + dy), arrowprops=dict(arrowstyle="-|>", color="w", lw=1.0, mutation_scale=7, shrinkA=0, shrinkB=0)
                )
    ax = axe
    for lab, g, c in (
        ("Wong 3a", band_edge(w3a, lambda n: 54 - 8.5 * n, lambda n: 82 - 8.5 * n), BLUE),
        ("CT-QMC, strain", gamma_line(ND.qmc4_view("G"), lambda n: 50 - 6.9 * (n + 4), lambda n: 78 - 6.9 * (n + 4), 1.0), ORANGE),
    ):
        nu, d, r, h = g
        print(lab, "jumps at", np.round(r, 2), "speed", np.round(h, 1))
        qmc_jumps = [x for x in r if x > 0.5]  # the last of the two is CT-QMC; its files hold no mu(nu), the Gamma-point line follows mu
        ax.plot(nu, d, color=c, lw=1.4, label=lab)
        ax.plot(r, h, "o", ms=4, color=c, mec="w", mew=0.6)
    ax.axhline(0, color="#c2c2c2", lw=0.6, zorder=0)
    ax.set(xticks=range(-3, 4), xlim=(-3.3, 3.8), ylim=(-30, 50), yticks=(-20, 0, 20, 40))
    ax.set_xlabel("filling ν", labelpad=1)
    ax.set_ylabel("−dE/dν (meV)", labelpad=1)
    ax.tick_params(length=2.5, pad=2)
    ax.set_title("d  Drop speed; peaks are jumps", loc="left", pad=3)
    ax.legend(
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.985),
        ncol=2,
        columnspacing=0.9,
        handlelength=1.1,
        handletextpad=0.5,
        borderaxespad=0,
        borderpad=0.1,
    )
    ex, th = K.measured(), K.theory()
    rows = [
        ("Xiao μ(ν), 0.98°", ex["Xiao 0.98°"], 1),
        ("Xiao μ(ν), 1.13°", ex["Xiao 1.13°"], 1),
        ("Yu dμ/dn, 1.7 K", ex["Yu Fig. 1c (1.7 K)"], 1),
        ("Yu dμ/dn, 1.09°", ex["Yu 1.09° (B ≤ 0.3 T)"], 1),
        ("Zhang μ(ν), 1.06°", ex["Zhang 1.06° (4.6 K)"], 1),
        ("CT-QMC, strain", None, 0),
        ("IPT ε 6", th["IPT θ 1.06 ε 6"], 0),
        ("IPT ε 10", th["IPT θ 1.06 ε 10"], 0),
    ]
    ax = axf
    for i, (lab, y, e) in enumerate(rows):
        r = qmc_jumps if y is None else [v[0] for n, v in K.maxima(y).items() if n > 0]
        print(lab, "jumps at", np.round(r, 2))
        ax.plot(r, [-i] * len(r), "o" if e else "s", ms=5, color=BLUE if e else ORANGE, mec="w", mew=0.5)
    for n in (1, 2, 3):
        ax.axvline(n, color="#c2c2c2", lw=0.7, zorder=0)
    ax.plot([], [], "o", ms=5, color=BLUE, label="experiment")
    ax.plot([], [], "s", ms=5, color=ORANGE, label="theory")
    ax.legend(
        frameon=True,
        facecolor="w",
        edgecolor="none",
        framealpha=1,
        loc="upper center",
        ncol=2,
        borderaxespad=0.0,
        handletextpad=0.0,
        columnspacing=0.8,
        borderpad=0.2,
    )
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.set(xlim=(0.6, 3.7), ylim=(-len(rows) + 0.4, 1.4), xticks=(1, 2, 3))
    ax.set_xlabel("filling ν of the jump", labelpad=1)
    ax.tick_params(length=2.5, pad=2)
    ax.set_title("e  Jumps, electron side", loc="left", pad=3)
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"fig2_compare.{ext}", dpi=300)
    plt.close(fig)
