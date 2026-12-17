"""Task 3: place the measured STM maps on the theory grid with the calibrated feature matcher and refine between the nodes
with the exact-on-grid emulator. Blind: only the spectra enter; the twist angle of the papers is used in the plots only.

    uv run python task3/place.py [--nca] [--split] [--tol f]            # fit (about 10 min, 8 processes), then figures
    uv run python task3/place.py [--nca] [--split] [--tol f] figures    # figures from the stored fit

Steps for each panel:
1. columns are averaged onto a 0.1 filling grid (nominal calibration of the panel), the spacing the detector was built for;
2. feature distance D to all 86 grid cascades (NCA: 344 with strain), each with its own calibration fit (wide ranges for real
   maps, nca_grid.REAL);
3. for each w0/w1: pattern search in (theta, eps) from the best node, templates from the emulator, calibration refitted;
4. yardstick: the same distance for the 60 dev pseudo-experiments (their own templates and calibration ranges).
Templates of steps 2-3 are emulated cascades (identical to the grid cascades at the nodes) with real-instrument broadening
(6 K, 1 mV, 0.5 meV). Feature code and weights: task2/ (frozen model, trained on pseudo-experiments).

Output: task3/results/place_{ipt,nca}[_split][_tol<f>]/{grid,landscape,compare,yardstick}.png, result.json, summary.json;
caches (templates, observations) in data/task3/.

Flags (read at import, so scripts that import this module set them through sys.argv):
  --nca    templates from the NCA emulator (``nca_grid.NcaGridEmulator`` on the 344 cascades of task3/nca_344: 86 grid nodes x
           strain 0 / 0.1 / 0.2 / 0.4 %) instead of the IPT emulator; points are (theta, eps, w0/w1, strain)
  --split  the splitting of the two peaks at charge neutrality as a seventh term of the distance:
           D = (D6 + SPLIT_W * split_cost) / (1 + SPLIT_W), D6 = distance of the six feature families
  --tol f  factor on all tolerances of the distance
"""

import csv
import json
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dmft_ml  # noqa: E402
from dmft_ml import nca_grid as G  # noqa: E402
from dmft_ml.calib_match import Config  # noqa: E402

CACHE = dmft_ml.DATA_DIR / "task3"
T2 = dmft_ml.REPO_ROOT / "task2"  # frozen feature matcher
sys.path.insert(0, str(T2))
RESULTS = HERE / "results"
TOL = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 1.0  # factor on all tolerances of the distance
NCA = "--nca" in sys.argv  # NCA templates with strain instead of IPT
SPLIT = "--split" in sys.argv  # splitting at neutrality as seventh term of the distance
FIG = RESULTS / ("place" + ("_nca" if NCA else "_ipt") + ("_split" if SPLIT else "") + ("" if TOL == 1 else f"_tol{TOL:g}"))
PANELS = [("wong2020", "fig1c_low_res", "Wong 1c", 1.06), ("wong2020", "fig3a", "Wong 3a", 1.05),
          ("choi2021natphys", "fig4a", "Choi 4a", 1.06), ("oh2021", "fig1c", "Oh 1c", 1.13)]  # fmt: skip
BROAD = (6.0, 1.0, 0.5)  # T (K), V_mod (mV), sigma_E (meV) of the real instruments, as nca_grid.REAL
TH_LIM, EP_LIM = (1.00, 1.10), (4.0, 10.0)
STEPS = ((0.01, 0.5), (0.005, 0.25))
SPLIT_W = 0.2  # weight of the splitting term against the six families (each family cost is in [0, 1])
SPLIT_REL = 0.1  # model tolerance of the splitting, relative to the measured value, added in quadrature to its sd
SPLIT_ZMAX = 3.0  # the cost reaches 1 at z = 3
SPLIT_BOOT = dict(seed=11, n=40, cal=(0.04, 0.0093))  # measurement sd of the splitting: bootstrap draws
_S = {}


# ------------------------------------------------------------------------------------------------ splitting at neutrality
def measured_split(E, nu, M):
    """[value, sd] of the splitting of the two neutrality peaks of a measured map (``placement.exp_view`` output): nominal
    filling axis, sd from ``placement.bootstrap_observables`` (CNP jitter 0.04, lever arm 0.93 %, 40 draws, seed 11)."""
    from dmft_ml import placement as P

    b = SPLIT_BOOT
    nom, sd, _ = P.bootstrap_observables(E, nu, M, np.random.default_rng(b["seed"]), b["n"], b["cal"], P.e_hi_for(E), "nominal")
    return [float(nom["cnp_split"]), float(sd["cnp_split"])]


def template_split(c):
    """Splitting at neutrality of a (emulated) cascade, read like the measured one: nominal filling axis (CNP column at nu = 0), Af + 0.15 Ac, STM broadening."""
    from dmft_ml import placement as P

    return float(P.observables(*P.cascade_view(c), nu0=0.0)["cnp_split"])


def split_cost(meas, ts):
    """Pseudo-Huber cost in [0, 1] of the template splitting(s) ts against meas = [value, sd]:
    z = |ts - value| / sqrt(sd^2 + (SPLIT_REL value)^2), cost = min(1, (sqrt(1 + z^2) - 1) / (sqrt(1 + ZMAX^2) - 1)).
    No splitting found in the template: cost 0.5 (neither evidence for nor against it)."""
    m, sd = meas
    z = np.abs(np.asarray(ts, float) - m) / np.hypot(sd, SPLIT_REL * m)
    c = np.minimum(1.0, (np.sqrt(1 + z**2) - 1) / (np.sqrt(1 + SPLIT_ZMAX**2) - 1))
    return np.where(np.isfinite(c), c, 0.5)


def combine(D6, cost):
    return (np.asarray(D6, float) + SPLIT_W * np.asarray(cost, float)) / (1 + SPLIT_W)


# ------------------------------------------------------------------------------------------------ pieces
def setup():
    """Per process: feature modules with the wide calibration ranges, the emulator, the frozen model."""
    if "em" in _S:
        return _S
    import extract as X
    import loss as L
    import matcher as M
    from dmft_ml.emulator import AutoEmulator, load_bank

    cfg = Config(**G.REAL)
    M.GRID = np.array([[a, b, d, e, 0.0] for a in cfg.coarse_vcnp for b in cfg.coarse_dv for d in cfg.coarse_cnl for e in cfg.coarse_de0])
    M.LIM = 1.2 * np.array(cfg.ranges, float)
    M.STEP = np.array(cfg.refine_step, float)
    model = M.load_model(T2 / "model.json")
    model["floors"] = model["floors"] * TOL
    if NCA:
        em = G.NcaGridEmulator(G.load_npz_bank()).fit()
    else:
        em = AutoEmulator(method="gp", combine="pixel", exact=True).fit(bank=load_bank())
    _S.update(X=X, L=L, M=M, model=model, em=em)
    return _S


def cascade(x):
    """Emulated cascade at x = (theta, eps, w0/w1) for IPT, (theta, eps, w0/w1, strain) for NCA (strain 0 if left out)."""
    if NCA:
        return setup()["em"].predict(float(x[0]), float(x[1]), float(x[2]), float(x[3]) if len(x) > 3 else 0.0)
    return setup()["em"].predict(float(x[0]), float(x[1]), float(x[2]), full_nu=True)


def template(x):
    """Feature bundle of the emulated cascade at x (see ``cascade``), as extract.extract_template, plus its splitting."""
    X = setup()["X"]  # also puts the task 1 detector on the path
    from cascade_hunters._pseudoexp import broaden
    from extract_branches import extract_branches

    c = cascade(x)
    k = np.abs(c.w) <= 90
    Lb = broaden(c.Af + 0.15 * c.Ac, c.w, *BROAD)[:, k].T
    b = extract_branches(dict(source_id=str(x), modality="ipt", E_meV=c.w[k], nu=c.nu, M=Lb, bias_sign="E < 0 occupied", units=X.UNITS,
                              method="A&C", orientation_checked=True), X.TCFG)  # fmt: skip
    return X.compact(b) | dict(near=np.abs(X.NU_GRID[:, None] - c.nu[None]).argmin(1), split=template_split(c))


def load_panel(ds, panel):
    """(didv, bias, gate) with gate = 9.5 x nominal filling on a 0.1 grid (finer maps are averaged)."""
    import panels as F

    didv, bias, gate = F.load_panel(ds, panel)
    nu = gate / 9.5
    if np.median(np.diff(nu)) < 0.08:
        g = np.round(np.arange(-4, 4.0001, 0.1), 3)
        idx = np.abs(nu[:, None] - g[None]).argmin(1)
        keep = [j for j in range(len(g)) if (idx == j).any()]
        didv = np.stack([didv[:, idx == j].mean(1) for j in keep], 1)
        nu = g[keep]
    return didv, bias, 9.5 * nu


def matcher_for(feats, index):
    s = setup()
    return s["M"].FeatureMatcher(s["model"], templates=(index, s["L"].pack_bank(feats)))


def refine_job(a):
    """Pattern search in (theta, eps) at fixed w0/w1, emulated templates, calibration refitted from the previous best."""
    f, w0w1, th0, ep0, p0, strain, meas = (tuple(a) + (0.0, None))[:7]
    s = setup()
    o = s["L"].pack_obs(f)
    cache = {}

    def score(th, ep, starts):
        key = (round(th, 4), round(ep, 3))
        if key not in cache:
            tp = template((th, ep, w0w1, strain) if NCA else (th, ep, w0w1))
            m = matcher_for([tp], [dict(name="emu", theta=th, eps=ep, w0w1=w0w1)])
            r = m.fit(o, 0, starts)
            d6 = float(r["D"])
            sc = float(split_cost(meas, tp["split"])) if SPLIT else 0.0
            cache[key] = (float(combine(d6, sc)) if SPLIT else d6, r["p"].copy(), r["cost"].copy(), r["unk"].copy(), d6, tp["split"], sc)
        return cache[key]

    th, ep = th0, ep0
    best = score(th, ep, [p0])
    path = [(th, ep, best[0])]
    for dth, dep in STEPS:
        moved = True
        while moved:
            moved = False
            for da, db in ((dth, 0), (-dth, 0), (0, dep), (0, -dep)):
                t2, e2 = round(th + da, 4), round(ep + db, 3)
                if not (TH_LIM[0] - 1e-9 <= t2 <= TH_LIM[1] + 1e-9 and EP_LIM[0] - 1e-9 <= e2 <= EP_LIM[1] + 1e-9):
                    continue
                r = score(t2, e2, [best[1], p0])
                if r[0] < best[0] - 1e-9:
                    best, th, ep, moved = r, t2, e2, True
                    path.append((th, ep, r[0]))
    return dict(w0w1=w0w1, strain=strain, theta=th, eps=ep, D=best[0], D6=best[4], split=best[5], split_cost=best[6], p=best[1].tolist(),
                cost=best[2].tolist(), unk=best[3].tolist(), start=(th0, ep0), D_start=path[0][2], path=path, n_eval=len(cache))  # fmt: skip


def dev_job(i):
    """Yardstick: best and second-best distance of one dev pseudo-experiment with the standard task 2 matcher."""
    import cascade_hunters as ch
    import importlib

    if "std" not in _S:
        mine = sys.modules.pop("matcher", None)  # a second copy of the module, with the task 2 calibration ranges
        M = importlib.import_module("matcher")
        sys.modules.pop("matcher")
        if mine is not None:
            sys.modules["matcher"] = mine
        model = M.load_model(T2 / "model.json")
        model["floors"] = model["floors"] * TOL
        _S["std"] = M.FeatureMatcher(model)
    pe = ch.load_pseudo(i, "dev")
    o = _S["std"].predict(pe["didv"], pe["bias"], pe["gate"])
    D = sorted(v["D"] for v in o["fits"].values())
    return dict(id=i, best=float(D[0]), second=float(D[1]), cascade=o["cascade"])


# ------------------------------------------------------------------------------------------------ fit
def fit():
    import cascade_hunters as ch

    from dmft_ml import placement as P

    CACHE.mkdir(parents=True, exist_ok=True)
    if NCA:
        names = [r["run"] for r in csv.DictReader(open(G.NPZ_DIR / "index.csv")) if r["set"] == "grid"]
        pts = sorted({G.parse_name(n) for n in names if min(abs(G.parse_name(n)[3] - x) for x in G.STRAINS) < 1e-9})
        index = [dict(name="th%.2f_e%g_w%g_s%g" % q, theta=q[0], eps=q[1], w0w1=q[2], strain=q[3]) for q in pts]
    else:
        index = [dict(r) for r in ch.theory_index()]
        pts = [(r["theta"], r["eps"], r["w0w1"]) for r in index]
    with get_context("spawn").Pool(8) as pool:
        f = CACHE / ("templates_real" + ("_nca" if NCA else "") + ".pkl")
        if not f.exists():
            f.write_bytes(pickle.dumps(pool.map(template, pts, chunksize=4)))
        feats = pickle.loads(f.read_bytes())
        dev = pool.map(dev_job, ch.pseudo_ids("dev"), chunksize=4)
        s = setup()
        m = matcher_for(feats, index)
        ans = ch.dev_answers()
        res = dict(dev=[d | dict(level=ans[d["id"]]["level"], correct=d["cascade"] == ans[d["id"]]["cascade"]) for d in dev], panels={})
        jobs, obs = [], {}
        for ds, panel, lab, th_paper in PANELS:
            didv, bias, gate = load_panel(ds, panel)
            fo = s["X"].extract_obs(didv, bias, gate)
            o = s["L"].pack_obs(fo)
            fits, _, _ = m.fit_pool(o, everything=True)
            D6 = np.array([fits[c]["D"] for c in range(len(index))])
            meas = measured_split(*P.exp_view(ch.load_experiment(ds, panel))) if SPLIT else None
            ts = np.array([feats[c].get("split", np.nan) for c in range(len(index))])
            sc = split_cost(meas, ts) if SPLIT else np.zeros(len(index))
            D = combine(D6, sc) if SPLIT else D6
            grid = [dict(name=index[c]["name"], theta=pts[c][0], eps=pts[c][1], w0w1=pts[c][2], strain=float(pts[c][3]) if NCA else 0.0,
                         D=float(D[c]), D6=float(D6[c]), split=float(ts[c]), split_cost=float(sc[c]), p=fits[c]["p"].tolist(),
                         cost=fits[c]["cost"].tolist(), unk=fits[c]["unk"].tolist()) for c in range(len(index))]  # fmt: skip
            res["panels"][lab] = dict(dataset=ds, panel=panel, theta_paper=th_paper, grid=grid, n_columns=int(len(gate)),
                                      n_required=int(o.req.sum()), n_peaks=int(len(o.E)), split_measured=meas)  # fmt: skip
            obs[lab] = fo
            for w in (0.7, 0.8, 0.9):  # NCA: refinement in (theta, eps) at the strain of the best node of this w0/w1 plane
                c = min((c for c in range(len(index)) if abs(pts[c][2] - w) < 1e-9), key=lambda c: D[c])
                jobs.append((lab, (fo, w, pts[c][0], pts[c][1], fits[c]["p"], float(pts[c][3]) if NCA else 0.0, meas)))
            print(lab, "grid best", index[int(np.argmin(D))]["name"], round(float(D.min()), 3), flush=True)
        out = pool.map(refine_job, [j[1] for j in jobs], chunksize=1)
    for (lab, _), r in zip(jobs, out, strict=True):
        res["panels"][lab].setdefault("refined", []).append(r)
    for lab, r in res["panels"].items():
        b = min(r["refined"], key=lambda q: q["D"])
        r["best"] = b
        lim = 1.2 * np.array(Config(**G.REAL).ranges)
        r["at_bound"] = [n for n, v, l_ in zip(s["M"].NAMES, b["p"], lim, strict=True) if abs(abs(v) - l_) < 1e-6]
        print(f"{lab}: theta {b['theta']:.3f} (paper {r['theta_paper']}), eps {b['eps']:.2f}, w0/w1 {b['w0w1']}, D {b['D']:.3f}, "
              f"calibration at limit: {r['at_bound']}", flush=True)  # fmt: skip
    (CACHE / "obs.pkl").write_bytes(pickle.dumps(obs))
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# ------------------------------------------------------------------------------------------------ figures
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2 = "#191919", "#666666"
PCOL = {"Wong 1c": BLUE, "Wong 3a": ORANGE, "Choi 4a": AQUA, "Oh 1c": MAGENTA}
PMARK = {"Wong 1c": "o", "Wong 3a": "s", "Choi 4a": "D", "Oh 1c": "^"}
FAM = ["energy", "presence", "crossings", "dispersion", "coexistence", "windows, resets"]


def view_of(c, p, bias, gate):
    """Broadened cascade rendered on (bias, gate) with calibration p, column-normalised (the task 2 pixel view)."""
    from cascade_hunters._pseudoexp import broaden
    from dmft_ml.calib_match import SMOOTH, _render
    from scipy.ndimage import gaussian_filter1d

    k = np.abs(c.w) <= 90
    w = c.w[k]
    dw = float(w[1] - w[0])
    B = gaussian_filter1d(broaden(c.Af + 0.15 * c.Ac, c.w, *BROAD)[:, k], SMOOTH / dw, axis=1, mode="nearest")
    out = np.empty((len(bias), len(gate)))
    _render(
        np.ascontiguousarray(B),
        -4.0,
        0.1,
        float(w[0]),
        dw,
        np.asarray(gate, float),
        np.asarray(bias, float),
        np.asarray(p, float),
        False,
        out,
    )
    return out


def figures(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.ndimage import gaussian_filter1d

    s = setup()
    L = s["L"]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False})  # fmt: skip
    FIG.mkdir(parents=True, exist_ok=True)
    labs = list(res["panels"])
    ths, eps, ws = np.round(np.arange(1.0, 1.1001, 0.02), 2), np.arange(4, 10.01, 1.0), (0.7, 0.8, 0.9)
    dev = res["dev"]
    d_ok = np.array([d["best"] for d in dev if d["correct"]])
    d_2nd = np.array([d["second"] for d in dev if d["correct"]])

    # ---------------- 1. the grid with the measured maps in it
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True, constrained_layout=True)
    for a, w in zip(ax, ws, strict=True):
        nodes = [(g["theta"], g["eps"]) for g in res["panels"][labs[0]]["grid"] if abs(g["w0w1"] - w) < 1e-9]
        a.scatter(*zip(*nodes, strict=True), s=14, color="#cfcfcf", zorder=1, lw=0)
        for lab in labs:
            r = res["panels"][lab]
            q = next(x for x in r["refined"] if abs(x["w0w1"] - w) < 1e-9)
            top = abs(q["w0w1"] - r["best"]["w0w1"]) < 1e-9
            a.plot([q["start"][0], q["theta"]], [q["start"][1], q["eps"]], color=PCOL[lab], lw=1.0, alpha=0.9 if top else 0.35, zorder=2)
            a.scatter(
                [q["start"][0]], [q["start"][1]], s=26, facecolors="none", edgecolors=PCOL[lab], lw=1.0, alpha=1 if top else 0.4, zorder=3
            )
            a.scatter([q["theta"]], [q["eps"]], s=95 if top else 40, marker=PMARK[lab], color=PCOL[lab], edgecolors="white", lw=1.0,
                      alpha=1 if top else 0.4, zorder=4)  # fmt: skip
            if top:
                a.annotate(
                    f"{lab}: $D$ = {q['D']:.2f}",
                    (q["theta"], q["eps"]),
                    xytext=(8, -12 - 9 * labs.index(lab)),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5),
                )
            a.plot([r["theta_paper"]] * 2, [10.45, 10.75], color=PCOL[lab], lw=2.2, clip_on=False, zorder=5)
        a.set_title(f"$w_0/w_1$ = {w}", loc="left", fontsize=9)
        a.set_xlabel(r"twist angle $\theta$ (°)")
        a.set_xlim(0.985, 1.14), a.set_ylim(3.5, 10.8)
        a.set_xticks(list(ths) + [1.13])
    ax[0].set_ylabel(r"dielectric constant $\varepsilon$")
    h = [plt.Line2D([], [], color=PCOL[k], marker=PMARK[k], ms=7, lw=0, label=k) for k in labs]
    h += [plt.Line2D([], [], color=INK2, marker="o", mfc="none", ms=5, lw=0, label="best grid node"),
          plt.Line2D([], [], color=INK2, marker="o", ms=7, lw=0, label="after emulator refinement (large: best $w_0/w_1$)"),
          plt.Line2D([], [], color=INK2, marker="|", ms=8, mew=2.2, lw=0, label=r"$\theta$ of the paper (top edge)"),
          plt.Line2D([], [], color="#cfcfcf", marker="o", ms=4, lw=0, label="IPT grid node")]  # fmt: skip
    fig.legend(handles=h, loc="outside upper center", ncol=4, fontsize=7.5, columnspacing=1.4, handletextpad=0.4)
    fig.suptitle("")
    fig.savefig(FIG / "grid.png", dpi=200)
    plt.close(fig)

    # ---------------- 2. distance landscape of every panel over the grid
    cmap = LinearSegmentedColormap.from_list("b", ["#0e3d7e", "#257de0", "#9dc8f7", "#f4f8fd"])
    allD = np.array([g["D"] for lab in labs for g in res["panels"][lab]["grid"]])
    vmin, vmax = float(np.floor(allD.min() * 20) / 20), float(np.ceil(np.percentile(allD, 98) * 20) / 20)
    fig, ax = plt.subplots(len(labs), 3, figsize=(8.2, 2.25 * len(labs)), sharex=True, sharey=True, constrained_layout=True)
    for i, lab in enumerate(labs):
        r = res["panels"][lab]
        for j, w in enumerate(ws):
            Z = np.full((len(eps), len(ths)), np.nan)
            for g in r["grid"]:
                if abs(g["w0w1"] - w) < 1e-9:
                    Z[int(round(g["eps"] - 4)), int(round((g["theta"] - 1.0) / 0.02))] = g["D"]
            a = ax[i, j]
            im = a.pcolormesh(ths, eps, Z, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="white", lw=1.5)
            q = next(x for x in r["refined"] if abs(x["w0w1"] - w) < 1e-9)
            top = abs(q["w0w1"] - r["best"]["w0w1"]) < 1e-9
            a.scatter([q["theta"]], [q["eps"]], s=70 if top else 30, marker="*", color=ORANGE, edgecolors="white", lw=0.6, zorder=4)
            a.axvline(r["theta_paper"], color=INK, lw=0.8, ls=(0, (3, 2))) if r["theta_paper"] <= 1.11 else None
            a.set_title(
                f"{lab}, $w_0/w_1$ = {w}: $D$ = {np.nanmin(Z):.2f} / {q['D']:.2f}" + ("  (best)" if top else ""), loc="left", fontsize=7.5
            )
            a.set_xticks(ths), a.set_yticks(eps)
            a.tick_params(length=0)
            for sp in a.spines.values():
                sp.set_visible(False)
    for a in ax[-1]:
        a.set_xlabel(r"$\theta$ (°)")
    for a in ax[:, 0]:
        a.set_ylabel(r"$\varepsilon$")
    cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cb.set_label("feature distance $D$")
    fig.suptitle(
        f"Distance to every grid cascade (title: best node / after refinement; star: refined point; dashed: $\\theta$ of the paper).\n"
        f"Pseudo-experiments: correct cascade median {np.median(d_ok):.2f}, best wrong cascade median {np.median(d_2nd):.2f}",
        fontsize=8.5,
        x=0.01,
        ha="left",
    )
    cb.outline.set_visible(False)
    fig.savefig(FIG / "landscape.png", dpi=170)
    plt.close(fig)

    # ---------------- 3. matched cascade against the measured map, panel by panel
    obs = pickle.loads((CACHE / "obs.pkl").read_bytes())
    fig, ax = plt.subplots(
        len(labs), 4, figsize=(12.5, 2.9 * len(labs)), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1, 0.85])
    )
    summary = {}
    for i, lab in enumerate(labs):
        r = res["panels"][lab]
        b = r["best"]
        p = np.array(b["p"])
        didv, bias, gate = load_panel(r["dataset"], r["panel"])
        k = np.abs(bias) <= 60
        V = bias[k]
        Mm = gaussian_filter1d(np.clip(didv, 0, None), 1.5 / (bias[1] - bias[0]), axis=0, mode="nearest")[k]
        Mm = Mm / (Mm.mean(0, keepdims=True) + 1e-12)
        xb = (b["theta"], b["eps"], b["w0w1"], b.get("strain", 0.0))
        c = cascade(xb)
        T = view_of(c, p, V, gate)
        rr = float(np.corrcoef(Mm.ravel(), T.ravel())[0, 1])
        nu = gate / 9.5
        ext = [nu[0], nu[-1], V[0], V[-1]]
        vm = np.percentile(Mm, 99.5)
        ax[i, 0].imshow(Mm, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=vm)
        ax[i, 0].set_title(f"{lab}: measured (paper $\\theta$ = {r['theta_paper']}°)", loc="left", fontsize=8.5)
        ax[i, 1].imshow(T, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=np.percentile(T, 99.5))
        ax[i, 1].set_title(f"best cascade: {b['theta']:.3f}°, $\\varepsilon$ = {b['eps']:g}, $w_0/w_1$ = {b['w0w1']}\npixel correlation {rr:.2f}",
                           loc="left", fontsize=8.5)  # fmt: skip
        # peaks: measured against the template read on the measured columns
        o = L.pack_obs(obs[lab])
        mt = matcher_for([template(xb)], [dict(name="emu", theta=b["theta"], eps=b["eps"], w0w1=b["w0w1"])])
        B = mt.B
        req = o.req.astype(bool)
        a = ax[i, 2]
        a.imshow(Mm, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=vm, alpha=0.35)
        a.scatter(o.gate[o.col[req]] / 9.5, o.E[req], s=7, color=BLUE, lw=0, label="measured peak", zorder=3)
        gx, gy, dE = [], [], []
        for j, g in enumerate(o.gate):
            nuj = L.gate_nu(g, p)
            n = int(np.floor((nuj + 4.0) / 0.1 + 0.5))
            if 0 <= n <= 80:
                for q in range(B.n[0, n]):
                    e = B.E[0, n, q] + p[3] + p[4] * nuj
                    if B.rel[0, n, q] and abs(e) <= V[-1]:
                        gx.append(g / 9.5), gy.append(e)
                te = np.array([B.E[0, n, q] + p[3] + p[4] * nuj for q in range(B.n[0, n]) if B.rel[0, n, q]])
                for a_ in range(o.ptr[j], o.ptr[j + 1]):
                    if o.req[a_] and len(te):
                        dE.append(float(np.abs(te - o.E[a_]).min()))
        dE = np.array(dE)
        a.scatter(gx, gy, s=13, facecolors="none", edgecolors=ORANGE, lw=0.8, label="cascade peak", zorder=4)
        a.set_ylim(V[0], V[-1])
        a.set_title(
            f"peaks: $D$ = {b['D']:.2f}; nearest cascade peak: median {np.median(dE):.1f} meV,\n"
            f"{np.mean(dE <= 3):.0%} of measured peaks within 3 meV",
            loc="left",
            fontsize=8.5,
        )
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
        for a in ax[i, :3]:
            a.set_xlabel(r"nominal filling $\nu$")
        ax[i, 0].set_ylabel("bias (mV)")
        # family costs against the yardstick
        a = ax[i, 3]
        cost, unk = np.array(b["cost"]), np.array(b["unk"])
        y = np.arange(6)[::-1]
        a.barh(y, cost, height=0.6, color=BLUE)
        for yy, cc, uu in zip(y, cost, unk, strict=True):
            a.text(cc + 0.02, yy, f"{cc:.2f}" + (f"  ({uu:.0%} not comparable)" if uu > 0.3 else ""), va="center", fontsize=7, color=INK2)
        a.set_yticks(y, FAM, fontsize=7.5)
        a.tick_params(axis="y", length=0)
        a.set_xlim(0, 1.25), a.set_xticks([0, 0.5, 1])
        a.set_xlabel("cost per family (0 = agree, 1 = no agreement)")
        a.set_title("where the distance comes from", loc="left", fontsize=8.5)
        summary[lab] = dict(dE_median=float(np.median(dE)), within_3meV=float(np.mean(dE <= 3)), theta=b["theta"], eps=b["eps"], w0w1=b["w0w1"], D=b["D"], pixel_r=rr, theta_paper=r["theta_paper"], cost=b["cost"],
                            unknown=b["unk"], calibration=dict(zip(s["M"].NAMES, b["p"], strict=True)), at_bound=r["at_bound"],
                            D_grid_best=min(g["D"] for g in r["grid"]), D_by_w={str(q["w0w1"]): q["D"] for q in r["refined"]},
                            D_grid_range=[float(np.min([g["D"] for g in r["grid"]])), float(np.max([g["D"] for g in r["grid"]]))])  # fmt: skip
    fig.savefig(FIG / "compare.png", dpi=150)
    plt.close(fig)

    # ---------------- 4. yardstick: how far are the best fits from a real match
    fig, a = plt.subplots(figsize=(7.2, 2.5), constrained_layout=True)
    rng = np.random.default_rng(0)
    a.scatter(d_ok, 2 + rng.uniform(-0.18, 0.18, len(d_ok)), s=12, color=INK2, alpha=0.6, lw=0)
    a.scatter(d_2nd, 1 + rng.uniform(-0.18, 0.18, len(d_2nd)), s=12, color=INK2, alpha=0.6, lw=0)
    for lab in labs:
        a.scatter([summary[lab]["D"]], [0], s=90, marker=PMARK[lab], color=PCOL[lab], edgecolors="white", lw=1, zorder=3, label=lab)
    a.set_yticks(
        [2, 1, 0],
        ["dev pseudo-experiments:\ncorrect cascade", "dev pseudo-experiments:\nbest wrong cascade", "measured maps:\nbest cascade"],
    )
    a.tick_params(axis="y", length=0)
    a.set_ylim(-0.6, 2.6), a.set_xlim(0, None)
    a.set_xlabel("feature distance $D$ after the calibration fit")
    a.legend(loc="lower left", ncol=4, fontsize=7.5, handletextpad=0.2, columnspacing=1.0)
    fig.savefig(FIG / "yardstick.png", dpi=200)
    plt.close(fig)

    summary["dev"] = dict(n=len(dev), n_correct=int(sum(d["correct"] for d in dev)), D_correct_median=float(np.median(d_ok)),
                          D_correct_max=float(d_ok.max()), D_wrong_median=float(np.median(d_2nd)), D_wrong_min=float(d_2nd.min()))  # fmt: skip
    (FIG / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    if "figures" in sys.argv[1:]:
        figures(json.loads((FIG / "result.json").read_text()))
    else:
        figures(json.loads(json.dumps(fit(), default=float)))
