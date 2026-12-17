"""Task 1, first step: pinned windows and resets in IPT (86 grid cascades) vs CT-QMC.

Question: the organisers state that IPT gives narrower pinned windows and earlier resets than CT-QMC. Check that with numbers,
and see how the window features depend on (theta, eps, w0/w1) on the IPT grid.

Definitions (electron side nu >= 0; IPT is exactly particle-hole mirrored, CT-QMC #2/#3 are symmetric):
- All theory goes through the same STM-like broadening as the placement work (`placement.theory_view`: 6 K, 1 mV lock-in,
  0.5 meV, A_f + 0.15 A_c for IPT).
- ridge(nu) = energy of the strongest peak within |E| <= 60 meV (organisers' `cascade_hunters.features.ridge`).
- pinned(nu) = |ridge| <= tol (organisers' definition, tol = 4 meV by default; 2 and 6 meV as a sensitivity check).
- In every integer filling interval (ν 0–1, 1–2, 2–3, 3–4) the peak *re-pins* (jumps back to E_F), stays pinned, then *de-pins* and drifts away.
  The window of an interval is the longest pinned run whose centre lies in it. Edges are midpoints between the last
  unpinned and the first pinned column (sub-grid), so the resolution is half the filling step (0.05 for IPT).
  pin_on  = re-pin filling (the "reset" back to E_F), pin_off = de-pin filling, width = pin_off - pin_on,
  depth = most negative ridge energy between pin_off and the next re-pin (the sawtooth amplitude, a branch energy).
- The organisers' `resets()` (any ridge jump > 8 meV) is NOT used: on IPT it also fires inside the steep drift.

Run:  uv run python task1/pinned_windows.py
Out:  data/task1/pinned_windows.json, task1/figures/*.png, summary table on stdout.
"""

from __future__ import annotations

import json
from pathlib import Path

import dmft_ml
import cascade_hunters as ch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cascade_hunters import features as F

from dmft_ml import placement as P

HERE = Path(__file__).resolve().parent
CACHE = dmft_ml.DATA_DIR / "task1"
FIGS = HERE / "figures"
K = (0, 1, 2, 3)  # index of the filling interval [k, k+1); shown as "ν k–k+1" everywhere in the output
IV = {k: f"ν {k}–{k + 1}" for k in K}
NAN = float("nan")


# ------------------------------------------------------------------------------------------------ features
def electron_side(E, nu, M):
    s = nu >= -1e-9
    o = np.argsort(nu[s])
    return E, nu[s][o], M[:, s][:, o]


def hole_side(E, nu, M):
    """Mirror the nu <= 0 side onto nu >= 0: A(w, -nu) -> A(-w, nu). E grid is symmetric."""
    s = nu <= 1e-9
    nn, MM = -nu[s], M[::-1, s]
    o = np.argsort(nn)
    return E, nn[o], MM[:, o]


def subsample(E, nu, M, step=0.1):
    """Nearest columns to an IPT-like 0.1 grid, to check that the finer CT-QMC grid does not drive the result."""
    tgt = np.arange(0, nu.max() + 1e-9, step)
    idx = np.unique([np.argmin(np.abs(nu - t)) for t in tgt])
    return E, nu[idx], M[:, idx]


def window_features(E, nu, M, tol=4.0):
    r = F.ridge(M, E)
    p = np.abs(r) <= tol
    # runs of pinned columns -> (i0, i1) inclusive
    runs, i = [], 0
    while i < len(p):
        if p[i]:
            j = i
            while j + 1 < len(p) and p[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    def lo_edge(i0):
        return nu[i0] if i0 == 0 else 0.5 * (nu[i0 - 1] + nu[i0])

    def hi_edge(i1):
        return nu[i1] if i1 == len(nu) - 1 else 0.5 * (nu[i1] + nu[i1 + 1])

    def gap_at(i0, i1):  # a solver gap (missing fillings) next to an edge makes it uncertain
        d = np.diff(nu)
        left = d[i0 - 1] if i0 > 0 else 0
        right = d[i1] if i1 < len(d) else 0
        return bool(max(left, right) > 0.15)

    out = {}
    wins = [(lo_edge(a), hi_edge(b), a, b) for a, b in runs]
    for k in K:
        cand = [w for w in wins if k <= 0.5 * (w[0] + w[1]) < k + 1]
        if not cand:
            out[k] = dict(pin_on=NAN, pin_off=NAN, width=NAN, depth=NAN, gap=False)
            continue
        on, off, a, b = max(cand, key=lambda w: w[1] - w[0])
        nxt = [w for w in wins if w[0] > off + 1e-9]
        stop = nxt[0][0] if nxt else nu.max() + 1e-9
        drift = (nu > off) & (nu < stop)
        depth = float(r[drift].min()) if drift.any() else NAN
        out[k] = dict(pin_on=float(on), pin_off=float(off), width=float(off - on), depth=depth, gap=gap_at(a, b))
    return out, r


# ------------------------------------------------------------------------------------------------ sources
def ipt_all(tol):
    rows = []
    for d in ch.theory_index():
        E, nu, M = electron_side(*P.load_node_view(d["name"]))
        f, _ = window_features(E, nu, M, tol)
        rows.append(dict(name=d["name"], theta=d["theta"], eps=d["eps"], w0w1=d["w0w1"], feats=f))
    return rows


def qmc_all(tol):
    out = {}
    for k, lab in ((2, "QMC2 11.6K"), (3, "QMC3 strain"), (6, "QMC6 46K")):
        view = P.load_qmc_view(k)
        out[lab] = window_features(*electron_side(*view), tol)[0]
        out[lab + " 0.1grid"] = window_features(*subsample(*electron_side(*view)), tol)[0]
        if k in (2, 3):
            out[lab + " hole"] = window_features(*hole_side(*view), tol)[0]
    return out


# ------------------------------------------------------------------------------------------------ analysis
def arr(rows, k, key):
    return np.array([r["feats"][k][key] for r in rows])


def sensitivity(rows, key):
    """Linear fit of a feature on (theta, eps, w0/w1); returns change per grid-wide range of each parameter."""
    th = np.array([r["theta"] for r in rows])
    ep = np.array([r["eps"] for r in rows])
    w = np.array([r["w0w1"] for r in rows])
    res = {}
    for k in K:
        y = arr(rows, k, key)
        ok = np.isfinite(y)
        X = np.c_[np.ones(ok.sum()), th[ok], ep[ok], w[ok]]
        c, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
        resid = y[ok] - X @ c
        res[k] = dict(
            d_theta=float(c[1] * 0.10),  # over 1.00-1.10 deg
            d_eps=float(c[2] * 6.0),  # over eps 4-10
            d_w=float(c[3] * 0.2),  # over w0/w1 0.7-0.9
            rms=float(resid.std()),
            spread=float(np.nanstd(y)),
            n=int(ok.sum()),
        )
    return res


def fmt(x, nd=2):
    return "  nan" if not np.isfinite(x) else f"{x:5.{nd}f}"


def table(label, f, keys=("pin_on", "pin_off", "width", "depth")):
    cells = []
    for k in K:
        v = f[k]
        cells.append(" ".join(fmt(v[x], 0 if x == "depth" else 2) for x in keys) + ("*" if v["gap"] else " "))
    return f"{label:28s} | " + " | ".join(cells)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    result = {}
    for tol in (2.0, 4.0, 6.0):
        ipt = ipt_all(tol)
        qmc = qmc_all(tol)
        result[str(tol)] = dict(ipt=ipt, qmc=qmc, sens={x: sensitivity(ipt, x) for x in ("pin_on", "width", "depth")})
    (CACHE / "pinned_windows.json").write_text(json.dumps(result, indent=1))

    R = result["4.0"]
    ipt, qmc = R["ipt"], R["qmc"]
    by = {r["name"]: r for r in ipt}
    hdr = "per filling interval: pin_on pin_off width depth(meV)   (* = solver gap next to the window)"
    print(f"\n=== tol 4 meV. {hdr}")
    print(f"{'':28s} | " + " | ".join(f"{IV[k]}: on  off  wid  dep" for k in K))
    for lab, f in qmc.items():
        print(table(lab, f))
    for n in ("th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.06_xi10_eps8", "th1.06_xi10_eps10"):
        print(table("IPT " + n, by[n]["feats"]))
    # grid statistics
    for key in ("pin_on", "width", "depth"):
        print(f"\nIPT grid, {key}: median [min, max] per filling interval")
        for k in K:
            y = arr(ipt, k, key)
            print(f"  {IV[k]}: {np.nanmedian(y):6.2f} [{np.nanmin(y):6.2f}, {np.nanmax(y):6.2f}]  n={np.isfinite(y).sum()}")
    for key in ("pin_on", "width", "depth"):
        print(f"\nIPT sensitivity of {key} (linear fit; change over the full grid range of each parameter; rms residual)")
        for k, s in R["sens"][key].items():
            print(
                f"  {IV[k]}: theta {s['d_theta']:+6.2f}  eps {s['d_eps']:+6.2f}  w0/w1 {s['d_w']:+6.2f}"
                f"   rms {s['rms']:.2f}  spread {s['spread']:.2f}"
            )
    # tolerance sensitivity for the main comparison
    print("\nTolerance check, mean width over ν 1–4 (ν 0–1 is affected by the CNP structure):")
    for tol in ("2.0", "4.0", "6.0"):
        Rt = result[tol]
        bt = {r["name"]: r for r in Rt["ipt"]}
        q = np.nanmean([Rt["qmc"]["QMC2 11.6K"][k]["width"] for k in (1, 2, 3)])
        i6 = np.nanmean([bt["th1.06_xi10_eps6"]["feats"][k]["width"] for k in (1, 2, 3)])
        i10 = np.nanmean([bt["th1.06_xi10_eps10"]["feats"][k]["width"] for k in (1, 2, 3)])
        g = np.nanmedian([np.nanmean([r["feats"][k]["width"] for k in (1, 2, 3)]) for r in Rt["ipt"]])
        gmax = np.nanmax([np.nanmean([r["feats"][k]["width"] for k in (1, 2, 3)]) for r in Rt["ipt"]])
        print(f"  tol {tol}: QMC2 {q:.2f}   IPT th1.06 eps6 {i6:.2f}   eps10 {i10:.2f}   grid median {g:.2f}  grid max {gmax:.2f}")

    make_figures(result)


TITLE = dict(pin_on="re-pin filling", width="window width", depth="drift depth")
YLAB = dict(pin_on="re-pin filling ν", width="window width (in ν)", depth="drift depth (meV)")


def make_figures(result):
    R = result["4.0"]
    # 1) ridge curves: CT-QMC #2 vs its IPT twins
    fig, ax = plt.subplots(figsize=(9, 4))
    srcs = [
        ("CT-QMC #2 (θ 1.05, ε 6)", *electron_side(*P.load_qmc_view(2)), "k", "-"),
        ("IPT θ 1.06 ε 6", *electron_side(*P.load_node_view("th1.06_xi10_eps6")), "C3", "-"),
        ("IPT θ 1.06 ε 10", *electron_side(*P.load_node_view("th1.06_xi10_eps10")), "C0", "--"),
    ]
    for lab, E, nu, M, c, ls in srcs:
        f, r = window_features(E, nu, M)
        ax.plot(nu, r, ls, color=c, lw=1.3, marker="." if len(nu) < 60 else None, label=lab)
        for k in K:
            if np.isfinite(f[k]["pin_on"]):
                ax.axvspan(f[k]["pin_on"], f[k]["pin_off"], color=c, alpha=0.08)
    ax.axhspan(-4, 4, color="0.5", alpha=0.15, lw=0)
    ax.set(xlabel="filling ν", ylabel="ridge energy (meV)", title="Peak position vs filling; shaded: pinned windows (|ridge| ≤ 4 meV)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ridge_qmc_vs_ipt.png", dpi=150)

    # 2) window features vs eps over the IPT grid, CT-QMC #2 as a star at its eps.
    #    The nu 3-4 interval is left out: the IPT data stop at nu 3.7-4.0 and there is no next re-pin.
    ipt, q = R["ipt"], R["qmc"]["QMC2 11.6K"]
    KS = (0, 1, 2)
    fig, axs = plt.subplots(3, len(KS), figsize=(11, 8.5), sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.06, hspace=0.04)
    for j, key in enumerate(("pin_on", "width", "depth")):
        for c, k in enumerate(KS):
            ax = axs[j, c]
            for w, mk in ((0.7, "v"), (0.8, "o"), (0.9, "^")):
                rs = [r for r in ipt if abs(r["w0w1"] - w) < 1e-6]
                sc = ax.scatter(
                    [r["eps"] + 0.15 * (w - 0.8) / 0.1 for r in rs],
                    [r["feats"][k][key] for r in rs],
                    c=[r["theta"] for r in rs],
                    cmap="viridis",
                    vmin=1.0,
                    vmax=1.1,
                    marker=mk,
                    s=16,
                )
            ax.scatter([6.0], [q[k][key]], marker="*", s=200, c="red", edgecolors="k", linewidths=0.6, zorder=5)
            if j == 0:
                ax.set_title(f"ν = {k}–{k + 1}", fontsize=12)
            if c == 0:
                ax.set_ylabel(YLAB[key])
            if j == 2:
                ax.set_xlabel("ε")
    fig.colorbar(sc, ax=axs, label="θ (deg)", shrink=0.6)
    fig.suptitle(
        "IPT grid (markers: w0/w1 0.7 ▽, 0.8 ○, 0.9 △; colour: θ) vs CT-QMC #2 (red star, θ 1.05°, ε 6)",
        fontsize=10,
    )
    fig.savefig(FIGS / "window_features_vs_eps.png", dpi=150)
    print(f"\nfigures: {FIGS}/ridge_qmc_vs_ipt.png, {FIGS}/window_features_vs_eps.png")


if __name__ == "__main__":
    main()
