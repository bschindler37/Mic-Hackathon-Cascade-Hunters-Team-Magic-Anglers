"""Task 3 with the twist angle preset: theta of each measured map is taken from the paper, the feature matcher fits
eps, w0/w1 and strain.

    uv run python task3/fit_fixed_theta.py [--wide]
    uv run python task3/fit_fixed_theta.py compare [D6] [--wide]   # best cascade next to the measured map

Why: the feature distance of the measured maps is flat in theta (best D per theta varies by 0.01-0.03 over 1.00-1.10),
so theta is not fitted. It is set to the value the papers get from the moire period in topography, clipped to the range
of the NCA grid (1.00-1.10; Oh 1c at 1.13 is fitted at 1.10). This is not a blind fit of theta.

Templates: NCA cascades from ``NcaGridEmulator`` (bank: all 86 grid nodes at strain 0 / 0.1 / 0.2 / 0.4 %) at the preset
theta on the mesh eps 4-10 (step 0.5) x w0/w1 0.7 / 0.8 / 0.9 x strain 0 / 0.1 / 0.2 / 0.4 %, real-instrument broadening.
Matcher: task2/ (frozen model), every template with its own calibration fit, pieces from ``place.py``. Calibration
ranges: tight (``nca_grid.TIGHT``), ``--wide`` for ``nca_grid.REAL``.
Two distances are stored: the six feature families (D6) and D6 with the splitting at neutrality as seventh term (Ds).

Output: task3/results/fixed_theta[_wide]/{result.json, profiles.png} (``compare``: compare_<D>.png, summary_<D>.json);
templates cached in data/task3/.
"""

import json
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

_ARGS = list(sys.argv[1:])
WIDE = "--wide" in sys.argv
sys.argv = [sys.argv[0], "--nca"]  # flags of place.py, read at import (also in the worker processes)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import place as T  # noqa: E402
from dmft_ml import nca_grid as G  # noqa: E402
from dmft_ml.calib_match import Config  # noqa: E402

FIG = T.RESULTS / ("fixed_theta" + ("_wide" if WIDE else ""))
EPS = np.arange(4.0, 10.01, 0.5)
W0W1 = (0.7, 0.8, 0.9)
STRAIN = (0.0, 0.1, 0.2, 0.4)
REPORTED_STRAIN = {"Wong 1c": 0.1, "Wong 3a": 0.2, "Choi 4a": None, "Oh 1c": 0.4}  # %, from the papers
NEAR = 0.02  # templates within this distance of the best are listed as "near-best" (no statistical meaning)


def main():
    import cascade_hunters as ch
    from dmft_ml import placement as P

    FIG.mkdir(parents=True, exist_ok=True)
    T.CACHE.mkdir(parents=True, exist_ok=True)
    thetas = sorted({float(np.clip(p[3], *T.TH_LIM)) for p in T.PANELS})
    pts = [(th, float(e), w, s) for th in thetas for e in EPS for w in W0W1 for s in STRAIN]
    f = T.CACHE / "templates_fixed_theta.pkl"
    if not f.exists():
        with get_context("spawn").Pool(8) as pool:
            f.write_bytes(pickle.dumps(pool.map(T.template, pts, chunksize=4)))
    feats = pickle.loads(f.read_bytes())
    s = T.setup()
    cfg = Config(**(G.REAL if WIDE else G.TIGHT))
    M = s["M"]
    M.GRID = np.array([[a, b, d, e, 0.0] for a in cfg.coarse_vcnp for b in cfg.coarse_dv for d in cfg.coarse_cnl for e in cfg.coarse_de0])
    M.LIM = 1.2 * np.array(cfg.ranges, float)
    M.STEP = np.array(cfg.refine_step, float)
    res = {}
    for ds, panel, lab, th_paper in T.PANELS:
        th = float(np.clip(th_paper, *T.TH_LIM))
        sel = [i for i, p in enumerate(pts) if abs(p[0] - th) < 1e-9]
        index = [dict(name="th%.2f_e%g_w%g_s%g" % pts[i], theta=th, eps=pts[i][1], w0w1=pts[i][2], strain=pts[i][3]) for i in sel]
        m = T.matcher_for([feats[i] for i in sel], index)
        didv, bias, gate = T.load_panel(ds, panel)
        o = s["L"].pack_obs(s["X"].extract_obs(didv, bias, gate))
        fits, _, _ = m.fit_pool(o, everything=True)
        D6 = np.array([fits[c]["D"] for c in range(len(sel))])
        meas = T.measured_split(*P.exp_view(ch.load_experiment(ds, panel)))
        ts = np.array([feats[i].get("split", np.nan) for i in sel])
        Ds = (D6 + T.SPLIT_W * T.split_cost(meas, ts)) / (1 + T.SPLIT_W)
        rows = [index[c] | dict(D6=float(D6[c]), Ds=float(Ds[c]), split=float(ts[c]), p=fits[c]["p"].tolist()) for c in range(len(sel))]
        out = dict(theta_paper=th_paper, theta_used=th, strain_reported=REPORTED_STRAIN[lab], split_measured=meas, templates=rows)
        for key, D in (("D6", D6), ("Ds", Ds)):
            b = int(np.argmin(D))
            near = [c for c in range(len(sel)) if D[c] <= D[b] + NEAR]
            lim = M.LIM
            out[key] = dict(
                best=rows[b], D=float(D[b]), n_near=len(near),
                eps_near=[float(min(rows[c]["eps"] for c in near)), float(max(rows[c]["eps"] for c in near))],
                w_near=sorted({rows[c]["w0w1"] for c in near}), strain_near=sorted({rows[c]["strain"] for c in near}),
                at_limit=[n for n, v, l_ in zip(M.NAMES, fits[b]["p"], lim, strict=True) if abs(abs(v) - l_) < 1e-6],
                profile_eps={f"{e:g}": float(min(D[c] for c in range(len(sel)) if rows[c]["eps"] == e)) for e in EPS},
                profile_strain={f"{x:g}": float(min(D[c] for c in range(len(sel)) if rows[c]["strain"] == x)) for x in STRAIN},
                profile_w={f"{x:g}": float(min(D[c] for c in range(len(sel)) if rows[c]["w0w1"] == x)) for x in W0W1},
            )  # fmt: skip
            r = out[key]
            print(f"{lab} [{key}] theta {th:.2f} (paper {th_paper}): eps {r['best']['eps']:g} (near-best {r['eps_near'][0]:g}-{r['eps_near'][1]:g}), "
                  f"w0/w1 {r['best']['w0w1']} (near-best {r['w_near']}), strain {r['best']['strain']} % (near-best {r['strain_near']}, "
                  f"reported {REPORTED_STRAIN[lab]}), D {r['D']:.3f}, splitting {r['best']['split']:.1f} against {meas[0]:.1f} meV, "
                  f"{r['n_near']} of {len(sel)} near-best, calibration at limit {r['at_limit']}", flush=True)  # fmt: skip
        res[lab] = out
    (FIG / "result.json").write_text(json.dumps(res, indent=1, default=float))
    figure(res)


def figure(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(len(res), 3, figsize=(9.6, 2.2 * len(res)), sharey="row", constrained_layout=True)
    for i, (lab, r) in enumerate(res.items()):
        for j, (k, xl) in enumerate((("profile_eps", r"$\varepsilon$"), ("profile_strain", "strain (%)"), ("profile_w", r"$w_0/w_1$"))):
            a = ax[i, j]
            for key, col, name in (("D6", T.BLUE, "six feature families"), ("Ds", T.ORANGE, "with splitting at neutrality")):
                x = [float(v) for v in r[key][k]]
                a.plot(x, list(r[key][k].values()), "o-", color=col, ms=3.5, lw=1.4, label=name)
            if k == "profile_strain" and r["strain_reported"] is not None:
                a.axvline(r["strain_reported"], color=T.INK2, ls="--", lw=1)
                a.annotate("reported", (r["strain_reported"], 1), xycoords=("data", "axes fraction"), xytext=(3, -10), textcoords="offset points", fontsize=7, color=T.INK2)  # fmt: skip
            a.set_xlabel(xl)
            a.spines[["top", "right"]].set_visible(False)
            if j == 0:
                a.set_ylabel("best distance")
                a.set_title(f"{lab}, theta = {r['theta_used']:.2f} (paper {r['theta_paper']})", loc="left", fontsize=9)
    ax[0, 2].legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "profiles.png", dpi=160)


def compare(key="Ds"):
    """Measured map, best cascade (distance ``key``) with its fitted calibration, and the peaks of both."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d

    res = json.loads((FIG / "result.json").read_text())
    s = T.setup()
    L = s["L"]
    fig, ax = plt.subplots(len(res), 3, figsize=(13.0, 2.9 * len(res)), constrained_layout=True)
    summary = {}
    for i, (ds, panel, lab, _) in enumerate(T.PANELS):
        r = res[lab]
        b = r[key]["best"]
        p = np.array(b["p"])
        didv, bias, gate = T.load_panel(ds, panel)
        k = np.abs(bias) <= 60
        V = bias[k]
        Mm = gaussian_filter1d(np.clip(didv, 0, None), 1.5 / (bias[1] - bias[0]), axis=0, mode="nearest")[k]
        Mm = Mm / (Mm.mean(0, keepdims=True) + 1e-12)
        xb = (b["theta"], b["eps"], b["w0w1"], b["strain"])
        Tm = T.view_of(T.cascade(xb), p, V, gate)
        rr = float(np.corrcoef(Mm.ravel(), Tm.ravel())[0, 1])
        nu = gate / 9.5
        ext = [nu[0], nu[-1], V[0], V[-1]]
        vm = np.percentile(Mm, 99.5)
        ax[i, 0].imshow(Mm, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=vm)
        rep = "not reported" if r["strain_reported"] is None else f"{r['strain_reported']:g} %"
        ax[i, 0].set_title(
            f"{lab}: measured\npaper: {r['theta_paper']}°, strain {rep}, splitting {r['split_measured'][0]:.1f} meV",
            loc="left",
            fontsize=8.5,
        )
        ax[i, 1].imshow(Tm, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=np.percentile(Tm, 99.5))
        ax[i, 1].set_title(f"best NCA cascade at {b['theta']:.2f}° (preset): $\\varepsilon$ = {b['eps']:g}, $w_0/w_1$ = {b['w0w1']}\n"
                           f"strain {b['strain']:g} %, splitting {b['split']:.1f} meV, pixel correlation {rr:.2f}", loc="left", fontsize=8.5)  # fmt: skip
        o = L.pack_obs(s["X"].extract_obs(didv, bias, gate))
        B = T.matcher_for([T.template(xb)], [dict(name="emu", theta=b["theta"], eps=b["eps"], w0w1=b["w0w1"])]).B
        req = o.req.astype(bool)
        a = ax[i, 2]
        a.imshow(Mm, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=vm, alpha=0.35)
        a.scatter(o.gate[o.col[req]] / 9.5, o.E[req], s=7, color=T.BLUE, lw=0, label="measured peak", zorder=3)
        gx, gy, dE = [], [], []
        for j, g in enumerate(o.gate):
            nuj = L.gate_nu(g, p)
            n = int(np.floor((nuj + 4.0) / 0.1 + 0.5))
            if 0 <= n <= 80:
                te = np.array([B.E[0, n, q] + p[3] + p[4] * nuj for q in range(B.n[0, n]) if B.rel[0, n, q]])
                gx += [g / 9.5] * int((np.abs(te) <= V[-1]).sum())
                gy += list(te[np.abs(te) <= V[-1]])
                dE += [float(np.abs(te - o.E[q]).min()) for q in range(o.ptr[j], o.ptr[j + 1]) if o.req[q] and len(te)]
        dE = np.array(dE)
        a.scatter(gx, gy, s=13, facecolors="none", edgecolors=T.ORANGE, lw=0.8, label="cascade peak", zorder=4)
        a.set_ylim(V[0], V[-1])
        a.set_title(f"peaks: distance {r[key]['D']:.2f}, {np.mean(dE <= 3):.0%} of measured peaks within 3 meV\n"
                    f"of a cascade peak (median {np.median(dE):.1f} meV)", loc="left", fontsize=8.5)  # fmt: skip
        if i == 0:
            a.legend(
                loc="lower left",
                fontsize=7,
                handletextpad=0.2,
                borderpad=0.2,
                facecolor="white",
                framealpha=0.8,
                frameon=True,
                edgecolor="none",
            )
        for a in ax[i]:
            a.set_xlabel(r"nominal filling $\nu$")
        ax[i, 0].set_ylabel("bias (mV)")
        summary[lab] = dict(theta_used=b["theta"], eps=b["eps"], w0w1=b["w0w1"], strain=b["strain"], D=r[key]["D"], pixel_corr=rr,
                            split=b["split"], split_measured=r["split_measured"][0], peak_dev_median=float(np.median(dE)),
                            peaks_within_3meV=float(np.mean(dE <= 3)), eps_near=r[key]["eps_near"], strain_near=r[key]["strain_near"],
                            w_near=r[key]["w_near"], calibration=dict(zip(s["M"].NAMES, p.tolist(), strict=True)))  # fmt: skip
    fig.savefig(FIG / f"compare_{key}.png", dpi=160)
    (FIG / f"summary_{key}.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    if "compare" in _ARGS:
        compare("D6" if "D6" in _ARGS else "Ds")
    else:
        main()
