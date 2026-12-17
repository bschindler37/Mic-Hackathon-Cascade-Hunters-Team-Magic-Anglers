"""Task 1: the cascade in the chemical potential. Measured mu(nu) and dmu/dn of five devices (Xiao 2026: 0.98 and 1.13 deg; Yu 2022: 1.7 K
trace, 1.09 deg map at low field; Zhang 2026: 1.06 deg) next to mu(nu) of the theory (IPT), and the resets of the tunnelling maps.

dmu/dn is given in meV per electron per moire cell everywhere (measured dmu/dn [meV cm^2] times the density of one electron per cell).
A reset = maximum of dmu/dnu (the new flavour fills from the band edge); where a line is pinned at E_F, mu moves slowly (minimum).

Absolute values of theory and experiment are NOT comparable: the theory mu contains the uniform Hartree energy of the added charge (a nearly
linear rise of ~55 meV per nu at eps 6), which a compressibility measurement counts as geometric capacitance. Only positions and the
modulation around the mean are compared.

Run:  uv run python task1/compressibility.py   (after xiao_vs_qmc.py's functions; no files needed)
Out:  task1/figures/compressibility.png, table on stdout
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import new_data as ND
import cascade_hunters as ch

GRID = np.arange(-4.3, 4.3001, 0.02)
WEAK = 4.0  # meV per electron per cell: measured maxima less prominent than this are drawn hollow (the 0.98 deg curve wiggles by 2-3)
SM = 0.08  # nu, smoothing before the maxima are read off
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def on_grid(nu, y):
    o = np.argsort(nu)
    nu, y = nu[o], y[o]
    g = np.isfinite(y)
    return np.interp(GRID, nu[g], y[g], left=np.nan, right=np.nan)


def smooth(y, s=SM):
    out = np.full_like(y, np.nan)
    g = np.isfinite(y)
    out[g] = gaussian_filter1d(y[g], s / 0.02)
    return out


def measured():
    out = {}
    for p, l in (("mu_0p98deg", "Xiao 0.98°"), ("mu_1p13deg", "Xiao 1.13°")):
        z = ND.load("xiao2026", p)
        out[l] = smooth(np.gradient(smooth(on_grid(z["nu"], z["mu_meV"]), 0.03), 0.02))
    z = ND.load("yu2022", "fig1c")
    s = z["source_row"] <= 1570
    out["Yu Fig. 1c (1.7 K)"] = smooth(on_grid(z["nu"][s], z["dmu_dn"][s] * ND.cells_per_cm2(1.06)))
    z = ND.load("yu2022", "ext_data_fig4")
    b = z["B_T"] <= 0.3
    with np.errstate(all="ignore"):
        m = np.nanmedian(np.where(z["in_figure"][b], z["dmu_dn"][b], np.nan), axis=0)
    out["Yu 1.09° (B ≤ 0.3 T)"] = smooth(on_grid(z["nu"], m * ND.cells_per_cm2(1.09)))
    z = ND.load("zhang2026", "fig2c_mu")
    i = int(np.argmin(z["T_K"]))
    out["Zhang 1.06° (4.6 K)"] = smooth(np.gradient(on_grid(z["nu"], z["mu_meV"][i]), 0.02))
    return out


def theory():
    out = {}
    for n, l in (("th1.06_xi10_eps6", "IPT θ 1.06 ε 6"), ("th1.06_xi10_eps10", "IPT θ 1.06 ε 10")):
        z = np.load(ch.io.data_dir() / f"theory/ipt/{n}.npz")
        nu = np.r_[-z["nu"][::-1][:-1], z["nu"]]  # particle-hole symmetric
        out[l] = smooth(np.gradient(on_grid(nu, np.r_[-z["mu"][::-1][:-1], z["mu"]]), 0.02))
    return out


def maxima(y):
    """Resets next to nu = +-1, +-2, +-3: the most prominent maximum of dmu/dnu within [n - 0.35, n + 0.6] (mirrored for holes)."""
    g = np.isfinite(y)
    i, p = find_peaks(y[g], prominence=0.8)
    x, pr = GRID[g][i], p["prominences"]
    res = {}
    for n in (-3, -2, -1, 1, 2, 3):
        a = np.abs(x) - abs(n)
        m = (np.sign(x) == np.sign(n)) & (a >= -0.35) & (a <= 0.6)
        if m.any():
            k = np.flatnonzero(m)[np.argmax(pr[m])]
            res[n] = (float(x[k]), float(pr[k]))
    return res


def main():
    ex, th = measured(), theory()
    fig, axs = plt.subplots(2, 2, figsize=(16, 11), layout="constrained")
    ax = axs[0, 0]
    for (p, l), c in zip((("mu_0p98deg", "Xiao 0.98°"), ("mu_1p13deg", "Xiao 1.13°")), C):
        z = ND.load("xiao2026", p)
        ax.plot(z["nu"], z["mu_meV"], color=c, lw=2, label=l)
    z = ND.load("zhang2026", "fig2c_mu")
    ax.plot(z["nu"], z["mu_meV"][int(np.argmin(z["T_K"]))], color=C[2], lw=2, label="Zhang 1.06° (4.6 K)")
    ax.set(ylabel="μ (meV)", title="Measured chemical potential", xlim=(-4.3, 4.3), ylim=(-55, 55))
    ax.legend(frameon=False)

    def stack(ax, d, step, title, clip):
        ticks = []
        for i, (l, y) in enumerate(d.items()):
            off = -i * step
            ax.axhline(off, color="#c2c2c2", lw=0.8)
            s = np.abs(GRID) <= 3.85
            yy = np.where(np.abs(GRID) <= 3.85, y, np.nan)
            mid = np.nanmedian(yy) if clip is None else 0.0
            ax.plot(GRID, np.clip(yy - mid, -np.inf, 0.95 * step) + off, color=C[0], lw=1.8)
            for n, (x, pr) in maxima(y).items():
                ax.plot(
                    x,
                    np.interp(x, GRID[s], yy[s]) - mid + off,
                    "o",
                    ms=8,
                    color=C[1] if pr >= WEAK else "w",
                    mec="w" if pr >= WEAK else C[1],
                    mew=1.5,
                )
            ax.text(-4.25, off + 0.62 * step, l, fontsize=9, color="#191919")
            ticks.append(off)
        ax.set(title=title, xlim=(-4.3, 4.3), ylim=(ticks[-1] - 0.45 * step, step))

    stack(axs[0, 1], ex, 30, "Measured dμ/dν (zero line per curve; peaks at ν = 0 cut off)", 0)
    axs[0, 1].set_ylabel("dμ/dν (meV per electron per cell), curves shifted by 30")
    stack(axs[1, 0], th, 160, "Theory dμ/dν (median subtracted: it contains the uniform Hartree rise)", None)
    axs[1, 0].set_ylabel("dμ/dν − median (meV per electron per cell), curves shifted by 160")

    # reset positions, all together
    import xiao_vs_qmc as X

    weak = {(l, n) for l, y in ex.items() for n, v in maxima(y).items() if v[1] < WEAK}
    rows = [(l, {n: v[0] for n, v in maxima(y).items()}, "exp") for l, y in ex.items()]

    def gamma(view, lo, hi, sm):
        E, nu, M = view
        s = (nu >= -3.9) & (nu <= 3.8)
        nu, M = nu[s], gaussian_filter1d(M[:, s], sm / (E[1] - E[0]), axis=0)
        st = max(1, int(round(0.5 / (E[1] - E[0]))))
        e = gaussian_filter1d(X.ridge(E[::st], nu, M[::st], lo, hi), 0.05 / np.median(np.diff(nu)))
        _, r, _ = X.resets(nu, e)
        return {n: float(r[np.argmin(np.abs(r - n * 1.1))]) for n in (-3, -2, -1, 1, 2, 3) if np.min(np.abs(r - n * 1.1)) < 0.45}

    rows.append(
        (
            "Xiao Fig. 4b, Γ line",
            gamma(ND.xiao_map("fig4b", 130), lambda n: 80 - 10.5 * (n + 3.2), lambda n: 130 - 8 * (n + 3.2), 2.5),
            "exp",
        )
    )
    rows.append(
        (
            "CT-QMC #4, Γ line (strain 0.15 %)",
            gamma(ND.qmc4_view("G"), lambda n: 50 - 6.9 * (n + 4), lambda n: 78 - 6.9 * (n + 4), 1.0),
            "th",
        )
    )
    rows += [(l, {n: v[0] for n, v in maxima(y).items()}, "th") for l, y in th.items()]
    ax = axs[1, 1]
    for i, (l, r, k) in enumerate(rows):
        c = C[0] if k == "exp" else C[1]
        for n, x in r.items():
            w = (l, n) in weak
            ax.plot(x, -i, "o" if k == "exp" else "s", ms=9, color="w" if w else c, mec=c if w else "w", mew=1.5 if w else 1)
    for n in range(-3, 4):
        ax.axvline(n, color="#c2c2c2", lw=0.8, zorder=0)
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.plot([], [], "o", ms=9, color=C[0], label="experiment")
    ax.plot([], [], "o", ms=9, color="w", mec=C[0], mew=1.5, label="weak maximum")
    ax.plot([], [], "s", ms=9, color=C[1], label="theory")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax.set(title="Reset positions (missing marker: no clear maximum)", xlim=(-4.3, 4.3), ylim=(-len(rows) + 0.4, 1.3))
    for a in axs.ravel():
        a.set_xlabel("filling ν")
        a.set_xticks(range(-4, 5))
        if a is not axs[1, 1]:
            a.grid(axis="x", color="#e7e7e7", lw=0.8)
    fig.savefig(HERE / "figures/compressibility.png", dpi=110)
    print(f"{'reset near nu =':36s}" + "".join(f"{n:>8d}" for n in (-3, -2, -1, 1, 2, 3)))
    for l, r, _ in rows:
        print(f"{l:36s}" + "".join(f"{r[n]:+8.2f}" if n in r else "       -" for n in (-3, -2, -1, 1, 2, 3)))
    print("\nprominence of the maxima (meV per electron per cell)")
    for l, y in {**ex, **th}.items():
        m = maxima(y)
        print(f"{l:36s}" + "".join(f"{m[n][1]:8.1f}" if n in m else "       -" for n in (-3, -2, -1, 1, 2, 3)))


if __name__ == "__main__":
    main()
