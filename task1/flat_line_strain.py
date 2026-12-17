"""Does the energy of the flat line away from E_F measure the heterostrain, separately from eps?

The tunnelling maps show a line that stays at a fixed energy while the cascade runs through E_F: above E_F on the hole side, below E_F on the
electron side. CT-QMC (#3, not #2) has it only with strain. A few unstrained NCA cascades (3-4 of 11) also give a maximum in the search range, from cascade
lines far from E_F (hollow points at strain 0): a maximum alone does not prove strain. Its energy: maximum of the filling-averaged, high-passed map (preparation of
`ef_peak_tracking.py`) at 5..32 meV, averaged over nu -2.6..-0.8 (holes, E > 0) and 0.8..3.4 (electrons, E < 0). Read off for all NCA
cascades with strain >= 0.05 % and fitted with E = a * strain + b * eps + c; then inverted for the experiments.

Run:  uv run python task1/flat_line_strain.py
Out:  task1/figures/flat_line_strain.png, numbers on stdout
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ef_peak_tracking as T
import new_data as ND
from dmft_ml import nca_data
from dmft_ml import placement as P

SIDES = {"hole side": (-2.6, -0.8, 1), "electron side": (0.8, 3.4, -1)}
E_LO, E_HI = 5.0, 34.0
# Wong 3a, Oh 1c: heterostrain_percent in meta.json. Wong 1c: its device is Device B of Oh et al. 2021, who report 0.1 %
# (literature value); not necessarily the same spot on the sample.
REPORTED = {"Wong 2020 Fig. 3a": 0.2, "Oh 2021 Fig. 1c": 0.4, "Wong 2020 Fig. 1c": 0.1, "Wong 2020 Fig. 1c high-res": 0.1}


def flat_energy(view):
    """|E| of the flat line per side; nan if the maximum sits at the edge of the search range (no peak) or the side is not covered."""
    E, nu, _, hp = T.prepare(*view)
    out = {}
    for k, (a, b, sg) in SIDES.items():
        c = (nu >= a) & (nu <= b)
        if c.sum() < 5 or np.ptp(nu[c]) < 0.8 * (b - a):
            out[k] = np.nan
            continue
        m = hp[:, c].mean(1)
        s = np.flatnonzero((sg * E >= E_LO) & (sg * E <= E_HI))
        i = s[np.argmax(m[s])]
        peak = 0 < i < len(E) - 1 and m[i] >= m[i - 1] and m[i] >= m[i + 1]
        out[k] = float(abs(E[i])) if peak else np.nan
    return out


def main():
    rows = []
    for r in nca_data.nca_index():
        e = flat_energy(ND.nca_view(r["name"]))
        rows.append((r["strain_percent"], r["eps"], r["w0w1"], r["theta"], e["hole side"], e["electron side"], r["name"]))
    A = np.array([r[:6] for r in rows], float)
    exp = {l: flat_energy(v()) for l, v, k in T.SOURCES if k == "exp"}
    qmc = {"CT-QMC #3": flat_energy(P.load_qmc_view(3)), "CT-QMC #2": flat_energy(P.load_qmc_view(2))}
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", sharey=True)
    for j, k in enumerate(SIDES):
        y = A[:, 4 + j]
        ok = np.isfinite(y) & (A[:, 0] >= 0.05)
        print(
            f"\n== {k}: {ok.sum()} of {(A[:, 0] >= 0.05).sum()} strained cascades with a peak; "
            f"{np.isfinite(y[A[:, 0] < 0.05]).sum()} of {(A[:, 0] < 0.05).sum()} unstrained"
        )
        X = np.c_[A[ok, 0], A[ok, 1] - 6, np.ones(ok.sum())]
        co = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        for _ in range(5):  # drop misread peaks (other line taken), keep the count visible
            res = y[ok] - X @ co
            g = np.abs(res) < max(3 * 1.4826 * np.median(np.abs(res)), 2)
            co = np.linalg.lstsq(X[g], y[ok][g], rcond=None)[0]
        rms = np.sqrt(np.mean((y[ok][g] - X[g] @ co) ** 2))
        print(
            f"   |E| = {co[2]:.1f} + {co[0]:.1f} * strain[%] + {co[1]:+.2f} * (eps - 6); rms {rms:.1f} meV; {(~g).sum()} outliers dropped"
        )
        for i in np.flatnonzero(ok)[~g]:
            print("     outlier", rows[i][6], y[i])
        ax = axs[j]
        sc = ax.scatter(A[ok, 0], y[ok], c=A[ok, 1], cmap="Blues", vmin=0, vmax=12, s=70, edgecolor="#191919", lw=0.6, zorder=3)
        x = np.linspace(0.0, 0.47, 50)
        for e, ls in ((4, ":"), (6, "-"), (12, "--")):
            ax.plot(x, co[2] + co[0] * x + co[1] * (e - 6), ls, color="#666666", lw=1.3, label=f"NCA fit, ε = {e}")
        ax.plot(0.15, qmc["CT-QMC #3"][k], "s", ms=10, color="#191919", mec="w", label="CT-QMC #3", zorder=4)
        un = np.isfinite(y) & (A[:, 0] < 0.05)
        ax.scatter(
            A[un, 0],
            y[un],
            s=60,
            facecolor="w",
            edgecolor="#191919",
            lw=1,
            zorder=3,
            clip_on=False,
            label="NCA without strain (other line)",
        )
        last = -9.0
        for l, e in sorted(exp.items(), key=lambda t: t[1][k] if np.isfinite(t[1][k]) else 99):
            if np.isfinite(e[k]):
                last = max(e[k], last + 1.15)
                s = [(e[k] - co[2] - co[1] * (q - 6)) / co[0] for q in (4, 12)]
                rep = REPORTED.get(l)
                print(
                    f"   {l:40s} |E| {e[k]:5.1f} meV -> strain {min(s):.2f}..{max(s):.2f} % for eps 4..12"
                    + (f"   (reported {rep} %)" if rep else "")
                )
                ax.axhline(e[k], color="#f47230", lw=0.8, alpha=0.6, zorder=1)
                if rep:
                    ax.plot(rep, e[k], "*", ms=17, color="#f47230", mec="w", zorder=5)
                ax.text(
                    0.485,
                    last,
                    l.replace(" 2020", "").replace(" 2021", "").replace(" 2026", "").replace(" (QTM, flat-band k)", ""),
                    fontsize=8,
                    va="center",
                    color="#191919",
                    bbox=dict(fc="w", ec="none", pad=0.5),
                )
        ax.plot([], [], "*", ms=14, color="#f47230", label="experiment at its reported strain")
        ax.set(title=k, xlabel="heterostrain (%)", xlim=(0, 0.6), ylim=(0, 42))
        ax.grid(color="#e7e7e7", lw=0.6)
    axs[0].set_ylabel("energy of the flat line, |E| (meV)")
    axs[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.colorbar(sc, ax=axs, label="ε of the NCA cascade")
    fig.savefig(HERE / "figures/flat_line_strain.png", dpi=110)
    print("\nCT-QMC:", qmc)


if __name__ == "__main__":
    main()
