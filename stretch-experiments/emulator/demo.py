"""Emulator of the NCA cascades over (theta, eps, w0/w1, strain): build it from the 344 cascades, predict, time it, plot.

    uv run python stretch-experiments/emulator/demo.py

Prints the agreement with a computed cascade at a grid node (exact by construction), the prediction time, and writes
stretch-experiments/emulator/demo.png: a computed cascade, the emulated cascade at the same node, and emulated cascades
between the nodes (Wong 3a fit point theta 1.05, eps 9.5, w0/w1 0.8 at strain 0 / 0.2 / 0.4 %).
"""

import time
from pathlib import Path

import numpy as np

import dmft_ml  # noqa: F401
from dmft_ml import nca_grid as G

OUT = Path(__file__).resolve().parent


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dmft_ml import placement as P

    t0 = time.perf_counter()
    bank = G.load_npz_bank()
    em = G.NcaGridEmulator(bank).fit()
    print(f"emulator built from {len(bank.names)} cascades in {time.perf_counter() - t0:.1f} s")

    i = bank.names.index("th1.06_e10_w0.7_s0.2")
    node = tuple(bank.params[i])
    c = em.predict(*node)
    err = max(np.abs(c.Af - bank.Af[i]).max(), np.abs(c.Ac - bank.Ac[i]).max()) / bank.Af[i].max()
    print(f"at the node {node}: max deviation from the computed cascade {err:.1e} (relative to the peak)")

    pts = [(1.05, 9.5, 0.8, s) for s in (0.0, 0.2, 0.4)]
    t0 = time.perf_counter()
    for _ in range(20):
        for p in pts:
            em.predict(*p)
    dt = (time.perf_counter() - t0) / (20 * len(pts))
    print(f"one prediction: {1e3 * dt:.1f} ms")

    truth = G.EmulatedCascade(bank.w, G.NU_FULL, bank.Af[i].astype(float), bank.Ac[i].astype(float))
    maps = [("computed, θ 1.06°, ε 10, w0/w1 0.7, 0.2 %", truth), ("emulated at the same node", c)]
    maps += [(f"emulated, θ 1.05°, ε 9.5, w0/w1 0.8, {p[3]:g} %", em.predict(*p)) for p in pts]
    fig, ax = plt.subplots(1, len(maps), figsize=(3.0 * len(maps), 2.8), sharey=True, constrained_layout=True)
    for a, (title, cc) in zip(ax, maps, strict=True):
        E, nu, M = P.cascade_view(cc)
        k = np.abs(E) <= 60
        a.imshow(M[k], origin="lower", aspect="auto", extent=[nu[0], nu[-1], E[k][0], E[k][-1]], cmap="inferno",
                 vmin=0, vmax=np.percentile(M[k], 99.5))  # fmt: skip
        a.set_title(title, fontsize=8, loc="left")
        a.set_xlabel(r"filling $\nu$")
    ax[0].set_ylabel("energy (meV)")
    fig.savefig(OUT / "demo.png", dpi=170)
    print("->", OUT / "demo.png")


if __name__ == "__main__":
    main()
