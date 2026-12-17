"""Task 1: momentum-resolved comparison. Xiao 2026 Fig. 4a / 4b (QTM at the flat-band momentum / at Gamma, 4 K) next to CT-QMC #4
(THF, 0.15 % strain, 11.6 K) at K / Gamma.

Left: flat-band momentum, with the lines of `line_tracking.py` followed up to +-50 meV (25 in the STM figure: here both maps show the
cascade lines that far out). The experiment sits "in the flat-band momentum region", the theory exactly at K.
Right: Gamma. The line furthest from E_F on the empty side is traced (continuous ridge), and its energy minus a straight line in nu is
plotted: the remaining wiggle is the sawtooth of the cascade as a dispersive state sees it.

Run:  uv run python task1/xiao_vs_qmc.py
Out:  task1/figures/xiao_vs_qmc.png, numbers on stdout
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
import ef_peak_tracking as T
import line_tracking as LT
import new_data as ND

COL = dict(cascade="C3", persistent="C2", branch="C4", flat="C0", other="0.6")
BLUE, ORANGE = "#257de0", "#f47230"


def wide_lines(view):
    # higher prominence thresholds than in the STM figure (12 / 4 instead of 4 / 2 x noise), same for both maps: the spline-refined bias
    # axis of Xiao makes the noise estimate too small, and far from E_F weak noise ripples were followed as lines
    old = T.E_MAX, LT.E_WIN, LT.PROM_HIGH, LT.PROM_LOW
    T.E_MAX, LT.E_WIN, LT.PROM_HIGH, LT.PROM_LOW = 60.0, 50.0, 12.0, 4.0
    try:
        return LT.analyse(view)
    finally:
        T.E_MAX, LT.E_WIN, LT.PROM_HIGH, LT.PROM_LOW = old


def ridge(E, nu, M, lo, hi, pen=0.15):
    """Continuous ridge (Viterbi): maximise column-normalised intensity minus pen * |dE| per column, for lo(nu) <= E <= hi(nu)."""
    C = np.where((E[:, None] >= lo(nu)) & (E[:, None] <= hi(nu)), M, np.nan)
    C = C / np.nanmax(C, axis=0)
    C = np.where(np.isfinite(C), C, -1e3)
    D = pen * np.abs(E[:, None] - E[None, :])
    S, back = C[:, 0], []
    for j in range(1, len(nu)):
        tot = S[None, :] - D
        b = tot.argmax(1)
        back.append(b)
        S = tot[np.arange(len(E)), b] + C[:, j]
    i = [int(S.argmax())]
    for b in back[::-1]:
        i.append(int(b[i[-1]]))
    return E[np.array(i[::-1])]


def resets(nu, e, lo=-3.7, hi=3.7, smooth=0.1, prom=3.0):
    """Fillings where the line drops fastest (a reset of the cascade): maxima of -dE/dnu."""
    d = -np.gradient(gaussian_filter1d(e, smooth / np.median(np.diff(nu))), nu)
    s = (nu >= lo) & (nu <= hi)
    i, p = find_peaks(d[s], prominence=prom)
    return d, nu[s][i], d[s][i]


def main():
    fig, axs = plt.subplots(2, 4, figsize=(19, 10), layout="constrained")
    for c, (lab, view) in enumerate(
        [
            ("Xiao 2026 Fig. 4a: flat-band momentum, 4 K", ND.xiao_map("fig4a", 60)),
            ("CT-QMC #4 at K: strain 0.15 %, 11.6 K", ND.qmc4_view("K")),
        ]
    ):
        E, nu, Mn, hp, res = wide_lines(view)
        print(f"\n== {lab}")
        for r in sorted(res, key=lambda r: r["nu0"]):
            if r["cls"] != "other":
                print(f"   {r['cls']:10s} nu {r['nu0']:+.2f}..{r['nu1']:+.2f}  E {r['E0']:+6.1f} -> {r['E1']:+6.1f}")
        ax = axs[0, c]
        ax.pcolormesh(nu, E, Mn, shading="auto", cmap="magma", vmin=np.percentile(Mn, 2), vmax=np.percentile(Mn, 99.5), rasterized=True)
        ax.set_title(lab, fontsize=10)
        ax = axs[1, c]
        ax.pcolormesh(nu, E, hp, shading="auto", cmap="Greys", vmin=0, vmax=2 * np.percentile(hp, 99.5), rasterized=True)
        for r in res:
            a = np.array(r["pts"])
            ax.plot(a[:, 0], a[:, 1], color=COL[r["cls"]], lw=1.5 if r["cls"] != "other" else 0.6)
        for a in axs[:, c]:
            a.set(xlim=(-3.65, 4), ylim=(-50, 50))
            a.axhline(0, color="c", lw=0.5)
        axs[1, c].set_xlabel("filling ν")
    for k in ("cascade", "persistent", "branch", "other"):
        axs[1, 1].plot(
            [],
            [],
            color=COL[k],
            label=dict(cascade="crosses E_F", persistent="stays at E_F > 1 in ν", branch="never at E_F", other="short piece")[k],
        )
    axs[1, 1].legend(fontsize=8, loc="lower left")
    axs[0, 0].set_ylabel("E (meV)\nmap / column mean")
    axs[1, 0].set_ylabel("E (meV)\ntracked lines")

    gam = [
        ("Xiao 2026 Fig. 4b: Γ, 4 K", ND.xiao_map("fig4b", 130), lambda n: 80 - 10.5 * (n + 3.2), lambda n: 130 - 8 * (n + 3.2), BLUE, 130),
        (
            "CT-QMC #4 at Γ: strain 0.15 %, 11.6 K",
            ND.qmc4_view("G"),
            lambda n: 50 - 6.9 * (n + 4),
            lambda n: 78 - 6.9 * (n + 4),
            ORANGE,
            90,
        ),
    ]
    for c, (lab, (E, nu, M), lo, hi, col, emax) in enumerate(gam):
        s = (nu >= -3.9) & (nu <= 3.8)
        nu, M = nu[s], gaussian_filter1d(M[:, s], (2.5 if c == 0 else 1.0) / (E[1] - E[0]), axis=0)  # Xiao: 2 mV bias steps
        step = max(1, int(round(0.5 / (E[1] - E[0]))))
        E, M = E[::step], M[::step]
        e = ridge(E, nu, M, lo, hi)
        ax = axs[0, 2 + c]
        Mn = M / M.mean(0)
        ax.pcolormesh(nu, E, Mn, shading="auto", cmap="magma", vmin=np.percentile(Mn, 2), vmax=np.percentile(Mn, 99.5), rasterized=True)
        ax.plot(nu, e, color="c", lw=1, ls="--")
        ax.set(title=lab, ylim=(-emax, emax), xlim=(-3.65, 4))
        ax.title.set_fontsize(10)
        ax.axhline(0, color="c", lw=0.5)
        e = gaussian_filter1d(e, 0.05 / np.median(np.diff(nu)))
        f = np.polyfit(nu, e, 1)
        d, rn, rh = resets(nu, e)
        print(f"\n== {lab}\n   mean slope {f[0]:+.1f} meV per nu; E(nu=0) {np.interp(0, nu, e):+.1f} meV")
        print("   fastest drop at nu =", ", ".join(f"{a:+.2f} ({b:.0f} meV/nu)" for a, b in zip(rn, rh)))
        r = e - np.polyval(f, nu)
        axs[1, 2].plot(nu, r, color=col, lw=2, label=lab.split(":")[0])
        axs[1, 3].plot(nu, d, color=col, lw=2, label=lab.split(":")[0])
        axs[1, 3].plot(rn, rh, "o", ms=8, color=col, mec="w", mew=1.5)
        print(
            f"   wiggle around the straight line: rms {r.std():.1f} meV, electron side (0.3..3.7) "
            f"{r[(nu > 0.3) & (nu < 3.7)].std():.1f}, hole side {r[(nu < -0.3) & (nu > -3.7)].std():.1f}"
        )
    for a, yl in ((axs[1, 2], "E_Γ minus straight line (meV)"), (axs[1, 3], "−dE_Γ/dν (meV per ν)\npeaks = resets")):
        a.set(xlabel="filling ν", ylabel=yl, xlim=(-3.65, 4))
        a.legend(fontsize=9, frameon=False)
        a.grid(color="#e7e7e7", lw=0.6)
        a.axhline(0, color="#c2c2c2", lw=0.8)
        a.set_xticks(range(-3, 5))
    axs[0, 2].set_ylabel("E (meV)\n(dashed: traced line; note the different E ranges)")
    fig.savefig(HERE / "figures/xiao_vs_qmc.png", dpi=110)


if __name__ == "__main__":
    main()
