"""Task 3 figures and table of the report.

    uv run python task3/figures.py ipt      # data: blind IPT fit, theta profiles (8 processes, heavy)
    uv run python task3/figures.py nca      # data: NCA fit with preset theta, theta profile (heavy)
    uv run python task3/figures.py plot     # figures from the two caches (light)
    uv run python task3/figures.py summary  # t3_maps and t3_profiles: one representative map, profiles of all four
    uv run python task3/figures.py narrow   # t3_profiles_narrow: theta and strain profiles stacked, 1.8 x 2.5 in
    uv run python task3/figures.py table    # final parameters as LaTeX table and figure (from numbers.json, written by ``plot``)

Inputs (run ``place.py --split``, ``place.py --nca --split`` and ``fit_fixed_theta.py`` first):
task3/results/place_ipt_split/result.json (blind feature fit on the IPT grid, distance with the splitting term),
task3/results/place_nca_split/result.json (the same on the NCA bank: 86 nodes x strain 0 / 0.1 / 0.2 / 0.4 %),
task3/results/fixed_theta/result.json (NCA, theta preset from the papers, distance with the splitting term).
Caches: data/task3/report_{ipt,nca}.pkl.
Output: task3/figures_report/t3_{ipt_fail,theta_flat,nca_fixed,strain,maps,profiles,profiles_narrow,params}.{png,pdf},
t3_params.tex, numbers.json.

Figures:
  t3_ipt_fail    measured maps and the best IPT cascade of the blind fit (theta, eps, w0/w1 free)
  t3_theta_flat  best feature distance against theta: dev pseudo-experiments (sharp minimum at the true theta) and the
                 measured maps with IPT and NCA templates (flat)
  t3_nca_fixed   measured maps, best strained NCA cascade at the preset theta, detected features of both (grey)
  t3_strain      best distance against strain at the preset theta, reported strain marked
"""

import json
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

STAGE = sys.argv[1] if len(sys.argv) > 1 else "plot"
sys.argv = [sys.argv[0]] + (["--nca"] if STAGE == "nca" else [])  # flags of place.py, read at import
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import place as T  # noqa: E402

RES = T.RESULTS
OUT = HERE / "figures_report"
CMAP = "inferno"
SHORT = {"Wong 1c": "Wong 1c", "Wong 3a": "Wong 3a", "Choi 4a": "Choi 4a", "Oh 1c": "Oh 1c"}


def measured(ds, panel):
    from scipy.ndimage import gaussian_filter1d

    didv, bias, gate = T.load_panel(ds, panel)
    k = np.abs(bias) <= 60
    Mm = gaussian_filter1d(np.clip(didv, 0, None), 1.5 / (bias[1] - bias[0]), axis=0, mode="nearest")[k]
    return didv, bias, gate, bias[k], Mm / (Mm.mean(0, keepdims=True) + 1e-12)


def theta_profile(grid):
    th = np.array([g["theta"] for g in grid])
    D = np.array([g["D"] for g in grid])
    return {float(t): float(D[th == t].min()) for t in sorted(set(th))}


def dev_profile(i):
    """Best distance per grid theta of one dev pseudo-experiment (standard task 2 matcher, every template fitted)."""
    import importlib

    import cascade_hunters as ch

    s = T.setup()
    if "std" not in T._S:
        mine = sys.modules.pop("matcher", None)  # a second copy of the module, with the task 2 calibration ranges
        M = importlib.import_module("matcher")
        sys.modules.pop("matcher")
        if mine is not None:
            sys.modules["matcher"] = mine
        T._S["std"] = M.FeatureMatcher(M.load_model(T.T2 / "model.json"))
        T._S["index"] = [dict(r) for r in ch.theory_index()]
    pe = ch.load_pseudo(i, "dev")
    fits, _, _ = T._S["std"].fit_pool(s["L"].pack_obs(s["X"].extract_obs(pe["didv"], pe["bias"], pe["gate"])), everything=True)
    th = np.array([T._S["index"][c]["theta"] for c in fits])
    D = np.array([fits[c]["D"] for c in fits])
    return dict(id=i, prof={float(t): float(D[th == t].min()) for t in sorted(set(th))})


def data_ipt():
    import cascade_hunters as ch

    res = json.loads((RES / "place_ipt_split" / "result.json").read_text())  # blind, distance with the splitting term
    out = dict(panels={})
    for ds, panel, lab, th_paper in T.PANELS:
        r = res["panels"][lab]
        b = r["best"]
        _, _, gate, V, Mm = measured(ds, panel)
        Tm = T.view_of(T.cascade((b["theta"], b["eps"], b["w0w1"])), np.array(b["p"]), V, gate)
        out["panels"][lab] = dict(theta_paper=th_paper, theta=b["theta"], eps=b["eps"], w0w1=b["w0w1"], D=b["D"], V=V, nu=gate / 9.5,
                                  Mm=Mm, Tm=Tm, corr=float(np.corrcoef(Mm.ravel(), Tm.ravel())[0, 1]), prof=theta_profile(r["grid"]),
                                  D6=b["D6"], split=b["split"], at_bound=r["at_bound"])  # fmt: skip
        print(lab, "IPT", b["theta"], b["eps"], b["w0w1"], round(b["D"], 3), round(out["panels"][lab]["corr"], 2), flush=True)
    f = T.CACHE / "report_ipt.pkl"
    if f.exists():  # the profiles of the pseudo-experiments do not depend on the fit of the maps
        out["dev"] = pickle.loads(f.read_bytes())["dev"]
    else:
        ans = ch.dev_answers()
        with get_context("spawn").Pool(8) as pool:
            dev = pool.map(dev_profile, ch.pseudo_ids("dev"), chunksize=2)
        out["dev"] = [d | dict(theta_true=float(ans[d["id"]]["theta"]), level=ans[d["id"]]["level"]) for d in dev]
    T.CACHE.mkdir(parents=True, exist_ok=True)
    (T.CACHE / "report_ipt.pkl").write_bytes(pickle.dumps(out))


def data_nca():
    res = json.loads((RES / "fixed_theta" / "result.json").read_text())
    blind = json.loads((RES / "place_nca_split" / "result.json").read_text())
    s = T.setup()
    L = s["L"]
    out = dict(panels={})
    for ds, panel, lab, th_paper in T.PANELS:
        r = res[lab]
        b = r["Ds"]["best"]
        p = np.array(b["p"])
        didv, bias, gate, V, Mm = measured(ds, panel)
        xb = (b["theta"], b["eps"], b["w0w1"], b["strain"])
        Tm = T.view_of(T.cascade(xb), p, V, gate)
        o = L.pack_obs(s["X"].extract_obs(didv, bias, gate))
        B = T.matcher_for([T.template(xb)], [dict(name="emu", theta=b["theta"], eps=b["eps"], w0w1=b["w0w1"])]).B
        req = o.req.astype(bool)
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
        out["panels"][lab] = dict(
            theta_paper=th_paper, theta=b["theta"], eps=b["eps"], w0w1=b["w0w1"], strain=b["strain"], D=r["Ds"]["D"], D6=b["D6"],
            strain_reported=r["strain_reported"], split=b["split"], split_measured=r["split_measured"][0], V=V, nu=gate / 9.5, Mm=Mm, Tm=Tm,
            corr=float(np.corrcoef(Mm.ravel(), Tm.ravel())[0, 1]), px=o.gate[o.col[req]] / 9.5, py=o.E[req], gx=np.array(gx), gy=np.array(gy),
            within3=float(np.mean(dE <= 3)), dev_median=float(np.median(dE)), eps_near=r["Ds"]["eps_near"],
            prof_strain=r["Ds"]["profile_strain"], prof_strain6=r["D6"]["profile_strain"], prof_eps=r["Ds"]["profile_eps"],
            prof=theta_profile(blind["panels"][lab]["grid"]), blind=blind["panels"][lab]["best"])  # fmt: skip
        print(lab, "NCA", xb, round(r["Ds"]["D"], 3), round(out["panels"][lab]["corr"], 2), flush=True)
    out["dev"] = blind["dev"]
    T.CACHE.mkdir(parents=True, exist_ok=True)
    (T.CACHE / "report_nca.pkl").write_bytes(pickle.dumps(out))


# ------------------------------------------------------------------------------------------------ figures
def show(a, P, key, cmap=CMAP, alpha=1.0):
    M = P[key]
    a.imshow(M, origin="lower", aspect="auto", extent=[P["nu"][0], P["nu"][-1], P["V"][0], P["V"][-1]], cmap=cmap, vmin=0,
             vmax=np.percentile(M, 99.5), alpha=alpha, interpolation="nearest")  # fmt: skip


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})  # fmt: skip
    I = pickle.loads((T.CACHE / "report_ipt.pkl").read_bytes())
    N = pickle.loads((T.CACHE / "report_nca.pkl").read_bytes())
    labs = [p[2] for p in T.PANELS]
    OUT.mkdir(parents=True, exist_ok=True)
    W = 7.1

    def save(fig, name):
        fig.savefig(OUT / f"{name}.png", dpi=220)
        fig.savefig(OUT / f"{name}.pdf")
        plt.close(fig)

    # ---------------- 1. blind fit on the IPT grid
    fig, ax = plt.subplots(2, 4, figsize=(W, 3.1), sharex="col", sharey="col", constrained_layout=True)
    for j, lab in enumerate(labs):
        P = I["panels"][lab]
        show(ax[0, j], P, "Mm")
        show(ax[1, j], P, "Tm")
        ax[0, j].set_title(f"{lab}, measured ({P['theta_paper']}°)", loc="left")
        ax[1, j].set_title(f"IPT {P['theta']:.2f}°, $\\varepsilon$ {P['eps']:g}, $w_0/w_1$ {P['w0w1']}\n"
                           f"distance {P['D']:.2f}, corr. {P['corr']:.2f}", loc="left")  # fmt: skip
        ax[1, j].set_xlabel(r"filling $\nu$")
    for i in range(2):
        ax[i, 0].set_ylabel("bias (mV)")
    save(fig, "t3_ipt_fail")

    # ---------------- 2. distance against theta
    fig, ax = plt.subplots(1, 5, figsize=(W, 1.75), sharey=True, constrained_layout=True)
    a = ax[0]
    dth = np.round(np.arange(-0.10, 0.1001, 0.02), 2)
    rows = np.full((len(I["dev"]), len(dth)), np.nan)
    for i, d in enumerate(I["dev"]):
        for t, v in d["prof"].items():
            rows[i, int(np.argmin(np.abs(dth - (t - d["theta_true"]))))] = v
    med = np.nanmedian(rows, 0)
    a.fill_between(dth, np.nanpercentile(rows, 25, 0), np.nanpercentile(rows, 75, 0), color=T.INK2, alpha=0.25, lw=0)
    a.plot(dth, med, "o-", color=T.INK, ms=2.5, lw=1.1)
    a.set_title("60 pseudo-exp.\n(dev set, IPT)", loc="left")
    a.set_xlabel(r"$\theta - \theta_{\rm true}$ (°)")
    a.set_ylabel(r"best distance at fixed $\theta$")
    a.set_xticks([-0.1, 0, 0.1])
    for j, lab in enumerate(labs):
        a = ax[j + 1]
        for src, col, name in ((I, T.BLUE, "IPT"), (N, T.ORANGE, "NCA")):
            pr = src["panels"][lab]["prof"]
            a.plot(list(pr), list(pr.values()), "o-", color=col, ms=2.5, lw=1.1, label=name)
        tp = I["panels"][lab]["theta_paper"]
        if tp <= 1.10:
            a.axvline(tp, color=T.INK2, ls="--", lw=0.7)
        a.set_title(f"{lab}\n(paper {tp}°)", loc="left")
        a.set_xlabel(r"$\theta$ (°)")
        a.set_xticks([1.0, 1.05, 1.1])
    ax[1].legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.4)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.set_ylim(0, 0.85)
    save(fig, "t3_theta_flat")

    # ---------------- 3. strained NCA at the preset theta
    fig, ax = plt.subplots(3, 4, figsize=(W, 4.7), sharex="col", sharey="col", constrained_layout=True)
    for j, lab in enumerate(labs):
        P = N["panels"][lab]
        show(ax[0, j], P, "Mm")
        show(ax[1, j], P, "Tm")
        rep = "n/a" if P["strain_reported"] is None else f"{P['strain_reported']:g} %"
        ax[0, j].set_title(f"{lab}, measured ({P['theta_paper']}°)\nstrain {rep}, split {P['split_measured']:.0f} meV", loc="left")
        ax[1, j].set_title(f"NCA {P['theta']:.2f}°"
                           + f", $\\varepsilon$ {P['eps']:g}, $w_0/w_1$ {P['w0w1']}\nstrain {P['strain']:g} %, split {P['split']:.0f} meV", loc="left")  # fmt: skip
        a = ax[2, j]
        show(a, P, "Mm", cmap="Greys", alpha=0.45)
        a.scatter(P["gx"], P["gy"], s=5, facecolors="none", edgecolors=T.ORANGE, lw=0.5, label="NCA peak", zorder=3)
        a.scatter(P["px"], P["py"], s=2.5, color=T.BLUE, lw=0, label="measured peak", zorder=4)
        a.set_ylim(P["V"][0], P["V"][-1])
        a.set_title(f"features: distance {P['D']:.2f}\n{P['within3']:.0%} of peaks within 3 meV", loc="left")
        a.set_xlabel(r"filling $\nu$")
    ax[2, 0].legend(loc="lower left", fontsize=6, handletextpad=0.1, borderpad=0.2, facecolor="white", framealpha=0.85, edgecolor="none")
    for i in range(3):
        ax[i, 0].set_ylabel("bias (mV)")
    save(fig, "t3_nca_fixed")

    # ---------------- 4. distance against strain at the preset theta
    fig, ax = plt.subplots(1, 4, figsize=(W, 1.75), sharey=True, constrained_layout=True)
    for j, lab in enumerate(labs):
        P = N["panels"][lab]
        a = ax[j]
        for key, col, name in (("prof_strain6", T.BLUE, "six feature families"), ("prof_strain", T.ORANGE, "with splitting at neutrality")):
            a.plot([float(x) for x in P[key]], list(P[key].values()), "o-", color=col, ms=2.5, lw=1.1, label=name)
        if P["strain_reported"] is not None:
            a.axvline(P["strain_reported"], color=T.INK2, ls="--", lw=0.7)
            a.annotate("reported", (P["strain_reported"], 1), xycoords=("data", "axes fraction"), xytext=(-2, -1), textcoords="offset points",
                       fontsize=6, color=T.INK2, ha="right", va="top", rotation=90)  # fmt: skip
        a.set_title(f"{lab}, NCA at {P['theta']:.2f}°", loc="left")
        a.set_xlabel("heterostrain (%)")
        a.set_xticks([0, 0.1, 0.2, 0.4])
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("best distance")
    h, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=6.5, loc="outside upper right", ncol=2, handlelength=1.4)
    save(fig, "t3_strain")

    num = dict(
        ipt={lab: {k: v for k, v in I["panels"][lab].items() if k not in ("V", "nu", "Mm", "Tm")} for lab in labs},
        nca={lab: {k: v for k, v in N["panels"][lab].items() if k not in ("V", "nu", "Mm", "Tm", "px", "py", "gx", "gy", "blind")} for lab in labs},
        dev_theta_profile=dict(dtheta=dth.tolist(), median=med.tolist(), q25=np.nanpercentile(rows, 25, 0).tolist(), q75=np.nanpercentile(rows, 75, 0).tolist()),
    )  # fmt: skip
    (OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float))
    for lab in labs:
        pi, pn = I["panels"][lab]["prof"], N["panels"][lab]["prof"]
        print(
            f"{lab}: theta spread of best distance IPT {max(pi.values()) - min(pi.values()):.3f}, NCA {max(pn.values()) - min(pn.values()):.3f}"
        )
    print(
        "dev: median distance at true theta %.3f, at +-0.02 %.3f / %.3f, at +-0.04 %.3f / %.3f" % (med[5], med[4], med[6], med[3], med[7])
    )


REP = "Wong 3a"  # the map shown in the summary figure
COLS = {"Wong 1c": T.BLUE, "Wong 3a": T.ORANGE, "Choi 4a": T.AQUA, "Oh 1c": T.MAGENTA}


def summary():
    """Two figures for the report. t3_maps: one representative map (measured, IPT, NCA, features). t3_profiles:
    for all four maps the distance (six feature families plus the splitting at neutrality) against theta and against strain;
    triangles = theta of the papers, stars = reported strain."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})  # fmt: skip
    I = pickle.loads((T.CACHE / "report_ipt.pkl").read_bytes())
    N = pickle.loads((T.CACHE / "report_nca.pkl").read_bytes())
    labs = [p[2] for p in T.PANELS]
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.45), constrained_layout=True)
    Pi, Pn = I["panels"][REP], N["panels"][REP]
    show(ax[0], Pn, "Mm")
    ax[0].set_title(f"(a) {REP}, measured\n{Pn['theta_paper']}°, strain {Pn['strain_reported']:g} %", loc="left")
    show(ax[1], Pi, "Tm")
    ax[1].set_title(f"(b) IPT, free fit\n{Pi['theta']:.3f}°, $\\varepsilon$ {Pi['eps']:g}, $w_0/w_1$ {Pi['w0w1']}", loc="left")
    show(ax[2], Pn, "Tm")
    ax[2].set_title(
        f"(c) NCA, $\\theta$ preset\n$\\varepsilon$ {Pn['eps']:g}, $w_0/w_1$ {Pn['w0w1']}, strain {Pn['strain']:g} %", loc="left"
    )
    a = ax[3]
    show(a, Pn, "Mm", cmap="Greys", alpha=0.45)
    a.scatter(Pn["gx"], Pn["gy"], s=4, facecolors="none", edgecolors=T.ORANGE, lw=0.45, label="NCA", zorder=3)
    a.scatter(Pn["px"], Pn["py"], s=2.2, color=T.BLUE, lw=0, label="measured", zorder=4)
    a.set_ylim(Pn["V"][0], Pn["V"][-1])
    a.set_title(f"(d) detected peaks\n{Pn['within3']:.0%} within 3 meV", loc="left")
    a.legend(
        loc="lower left",
        fontsize=5.5,
        ncol=2,
        handletextpad=0.1,
        columnspacing=0.5,
        borderpad=0.15,
        borderaxespad=0.2,
        facecolor="white",
        framealpha=0.85,
        edgecolor="none",
    )
    for j, a in enumerate(ax):
        a.set_xlabel(r"filling $\nu$", labelpad=1)
        if j:
            a.set_yticklabels([])
    ax[0].set_ylabel("bias (mV)", labelpad=1)
    fig.savefig(OUT / "t3_maps.png", dpi=220)
    fig.savefig(OUT / "t3_maps.pdf")
    plt.close(fig)
    # second figure: (a) pseudo-experiments, (b) theta, (c) strain
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(4.9, 1.65), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    dth = np.round(np.arange(-0.10, 0.1001, 0.02), 2)
    rows = np.full((len(I["dev"]), len(dth)), np.nan)
    for i, d in enumerate(I["dev"]):
        for t, v in d["prof"].items():
            rows[i, int(np.argmin(np.abs(dth - (t - d["theta_true"]))))] = v
    a0.fill_between(dth, np.nanpercentile(rows, 25, 0), np.nanpercentile(rows, 75, 0), color=T.INK2, alpha=0.25, lw=0)
    a0.plot(dth, np.nanmedian(rows, 0), "o-", color=T.INK, ms=2.3, lw=1.0)
    a0.set_title("(a) pseudo-experiments", loc="left")
    a0.set_xlabel(r"$\theta - \theta_{\rm true}$ (°)", labelpad=1)
    a0.set_ylabel("best distance", labelpad=1)
    a0.set_xticks([-0.1, 0, 0.1])
    a0.set_ylim(0, 0.8)
    for lab in labs:
        for src, ls, mk in ((N, "-", "o"), (I, "--", "s")):
            pr = src["panels"][lab]["prof"]
            a1.plot(
                list(pr),
                list(pr.values()),
                ls=ls,
                marker=mk,
                color=COLS[lab],
                ms=2.3,
                lw=1.0,
                mfc=COLS[lab] if src is N else "white",
                mew=0.6,
            )
        tp = N["panels"][lab]["theta_paper"]
        a1.plot(
            [min(tp, 1.10) + {"Wong 1c": -0.002, "Choi 4a": 0.002}.get(lab, 0.0)],
            [0.03],
            marker="^" if tp <= 1.10 else ">",
            color=COLS[lab],
            ms=4,
            clip_on=False,
            zorder=5,
        )
        ps = N["panels"][lab]["prof_strain"]
        a2.plot([float(x) for x in ps], list(ps.values()), "o-", color=COLS[lab], ms=2.3, lw=1.0, label=lab)
        sr = N["panels"][lab]["strain_reported"]
        if sr is not None:
            a2.plot([sr], [ps[f"{sr:g}"]], marker="*", color=COLS[lab], ms=8, mec=T.INK, mew=0.5, zorder=5)
    a1.set_title("(b) measured maps", loc="left")
    a1.set_xlabel(r"$\theta$ (°)", labelpad=1)
    a1.set_xticks([1.0, 1.05, 1.1])
    a1.plot([], [], "-", color=T.INK2, lw=1.0, label="NCA")
    a1.plot([], [], "--", color=T.INK2, lw=1.0, label="IPT")
    a1.legend(frameon=False, fontsize=6, loc="center", bbox_to_anchor=(0.5, 0.42), ncol=2, handlelength=1.6, columnspacing=0.8)
    a1.set_ylim(0, 0.8)
    a1.set_yticklabels([])
    a2.set_title("(c) NCA, $\\theta$ preset", loc="left")
    a2.set_xlabel("heterostrain (%)", labelpad=1)
    a2.set_xticks([0, 0.1, 0.2, 0.4])
    a2.legend(frameon=False, fontsize=5.5, loc="upper center", ncol=2, handlelength=1.0, columnspacing=0.6, handletextpad=0.3)
    lo = min(min(N["panels"][lab]["prof_strain"].values()) for lab in labs)
    a2.set_ylim(lo - 0.01, lo + 0.19)
    for a in (a0, a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "t3_profiles.png", dpi=220)
    fig.savefig(OUT / "t3_profiles.pdf")
    for lab in labs:
        pi, pn = I["panels"][lab]["prof"], N["panels"][lab]["prof"]
        print(
            f"{lab}: theta spread IPT {max(pi.values()) - min(pi.values()):.3f}, NCA {max(pn.values()) - min(pn.values()):.3f}; IPT {I['panels'][lab]['theta']:.3f} "
            f"eps {I['panels'][lab]['eps']} w {I['panels'][lab]['w0w1']} D {I['panels'][lab]['D']:.3f} split {I['panels'][lab]['split']:.1f} corr {I['panels'][lab]['corr']:.2f} at limit {I['panels'][lab]['at_bound']}"
        )


def narrow():
    """t3_profiles_narrow: the two profiles of the measured maps stacked in a narrow column (1.8 x 2.5 in). (a) best distance
    against theta, NCA solid, IPT dashed, triangles = theta of the papers; (b) against strain for NCA at preset theta,
    stars = reported strain. Same data, markers and colours as t3_profiles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42})  # fmt: skip
    I = pickle.loads((T.CACHE / "report_ipt.pkl").read_bytes())
    N = pickle.loads((T.CACHE / "report_nca.pkl").read_bytes())
    labs = [p[2] for p in T.PANELS]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(1.8, 2.5), constrained_layout=True)
    for lab in labs:
        for src, ls, mk in ((N, "-", "o"), (I, "--", "s")):
            pr = src["panels"][lab]["prof"]
            a1.plot(
                list(pr),
                list(pr.values()),
                ls=ls,
                marker=mk,
                color=COLS[lab],
                ms=3,
                lw=1.2,
                mfc=COLS[lab] if src is N else "white",
                mew=0.7,
            )
        tp = N["panels"][lab]["theta_paper"]
        a1.plot([min(tp, 1.10) + {"Wong 1c": -0.002, "Choi 4a": 0.002}.get(lab, 0.0)], [0.03], marker="^" if tp <= 1.10 else ">", color=COLS[lab],
                ms=5, clip_on=False, zorder=5)  # fmt: skip
        ps = N["panels"][lab]["prof_strain"]
        a2.plot([float(x) for x in ps], list(ps.values()), "o-", color=COLS[lab], ms=3, lw=1.2, label=lab)
        sr = N["panels"][lab]["strain_reported"]
        if sr is not None:
            a2.plot([sr], [ps[f"{sr:g}"]], marker="*", color=COLS[lab], ms=9, mec=T.INK, mew=0.5, zorder=5)
    h1 = [a1.plot([], [], "-", color=T.INK2, lw=1.2, label="NCA")[0], a1.plot([], [], "--", color=T.INK2, lw=1.2, label="IPT")[0]]
    a1.legend(
        handles=h1,
        frameon=False,
        fontsize=7,
        loc="center",
        bbox_to_anchor=(0.5, 0.38),
        ncol=2,
        handlelength=1.6,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    a1.set_xlabel(r"$\theta$ (°)", labelpad=1)
    a1.set_xticks([1.0, 1.05, 1.1])
    a1.set_xticks([1.02, 1.04, 1.06, 1.08], minor=True)
    a1.set_ylim(0, 0.8)
    a2.set_xlabel("heterostrain (%)", labelpad=1)
    a2.set_xticks([0, 0.1, 0.2, 0.4])
    lo = min(min(N["panels"][lab]["prof_strain"].values()) for lab in labs)
    a2.set_ylim(lo - 0.012, lo + 0.2)
    a2.legend(
        frameon=False, fontsize=7, loc="upper center", ncol=2, handlelength=0.9, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1
    )
    for a, tag in ((a1, "(a)"), (a2, "(b)")):
        a.set_ylabel("best distance", labelpad=2)
        a.spines[["top", "right"]].set_visible(False)
        a.text(0.0, 1.03, tag, transform=a.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "t3_profiles_narrow.png", dpi=300)
    fig.savefig(OUT / "t3_profiles_narrow.pdf")


def table():
    """Final parameters of both fits: LaTeX table (t3_params.tex, booktabs) and the same as a figure (t3_params.png/pdf)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num = json.loads((OUT / "numbers.json").read_text())
    labs = [p[2] for p in T.PANELS]
    rows_def = [
        (r"$\theta$ (°)", lambda i, n: f"{i['theta_paper']:g}", lambda i, n: f"{i['theta']:.3f}".rstrip("0"), lambda i, n: f"{n['theta']:.2f} (preset)"),
        (r"$\varepsilon$", lambda i, n: "", lambda i, n: f"{i['eps']:g}", lambda i, n: f"{n['eps']:g}" + ("" if n["eps_near"][0] == n["eps_near"][1] else f" ({n['eps_near'][0]:g}-{n['eps_near'][1]:g})")),
        (r"$w_0/w_1$", lambda i, n: "", lambda i, n: f"{i['w0w1']:g}", lambda i, n: f"{n['w0w1']:g}"),
        ("strain (%)", lambda i, n: "n/a" if n["strain_reported"] is None else f"{n['strain_reported']:g}", lambda i, n: "0 (fixed)", lambda i, n: f"{n['strain']:g}"),
        ("splitting (meV)", lambda i, n: f"{n['split_measured']:.1f}", lambda i, n: f"{i['split']:.1f}", lambda i, n: f"{n['split']:.1f}"),
        ("feature distance", lambda i, n: "", lambda i, n: f"{i['D']:.2f}", lambda i, n: f"{n['D']:.2f}"),
        ("pixel correlation", lambda i, n: "", lambda i, n: f"{i['corr']:.2f}", lambda i, n: f"{n['corr']:.2f}"),
    ]  # fmt: skip
    cells = {lab: [[f(num["ipt"][lab], num["nca"][lab]) for f in r[1:]] for r in rows_def] for lab in labs}
    # LaTeX: one block of three columns per map
    tex = ["\\begin{tabular}{l" + "ccc" * len(labs) + "}", "\\toprule",
           " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for lab in labs) + r" \\",
           "".join(f"\\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(len(labs))),
           " & " + " & ".join(["paper & IPT & NCA"] * len(labs)) + r" \\", "\\midrule"]  # fmt: skip
    for k, r in enumerate(rows_def):
        tex.append(
            r[0].replace("°", r"$^\circ$").replace("%", r"\%")
            + " & "
            + " & ".join(
                " & ".join(c.replace("-", "--") if "(" in c and "preset" not in c and "fixed" not in c else c for c in cells[lab][k])
                for lab in labs
            )
            + r" \\"
        )
    tex += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "t3_params.tex").write_text("\n".join(tex).replace("(preset)", "").replace("(fixed)", "") + "\n")
    # figure: maps as column groups
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    fig, a = plt.subplots(figsize=(7.1, 1.95), constrained_layout=True)
    a.axis("off")
    x0, wl, wc = 0.0, 0.17, (1 - 0.17) / (3 * len(labs))
    ys = np.linspace(0.74, 0.04, len(rows_def))
    for j, lab in enumerate(labs):
        xl = wl + 3 * j * wc
        a.text(xl + 1.5 * wc, 0.99, lab, ha="center", va="top", fontweight="bold", fontsize=7.5)
        a.plot([xl + 0.004, xl + 3 * wc - 0.004], [0.915, 0.915], color=T.INK2, lw=0.5)
        for q, (name, col) in enumerate((("paper", T.INK2), ("IPT", T.BLUE), ("NCA", T.ORANGE))):
            a.text(xl + (q + 0.5) * wc, 0.89, name, ha="center", va="top", color=col, fontsize=7)
            for k, y in enumerate(ys):
                a.text(xl + (q + 0.5) * wc, y, cells[lab][k][q].replace(" (preset)", "*").replace(" (fixed)", "*").replace(" (", "\n(") if q < 2 or k != 1
                       else cells[lab][k][q].replace(" (", "\n("), ha="center", va="center", fontsize=6.6, color=T.INK, linespacing=0.95)  # fmt: skip
    for k, y in enumerate(ys):
        a.text(x0, y, rows_def[k][0], ha="left", va="center", fontsize=7)
        if k:
            a.plot([0, 1], [(ys[k - 1] + y) / 2] * 2, color="#dddddd", lw=0.4)
    a.plot([0, 1], [0.80, 0.80], color=T.INK, lw=0.6)
    a.set_xlim(0, 1), a.set_ylim(-0.04, 1)
    fig.savefig(OUT / "t3_params.png", dpi=220)
    fig.savefig(OUT / "t3_params.pdf")
    print((OUT / "t3_params.tex").read_text())


if __name__ == "__main__":
    {"ipt": data_ipt, "nca": data_nca, "plot": plot, "table": table, "summary": summary, "narrow": narrow}[STAGE]()
