"""Figures and numbers of the feature matcher: one dev map is followed through the matcher (feature kinds, ranking, decision).

    uv run python task1/make_figures.py

Needs data/task2/templates.pkl (built on first use, about 30 s) and the frozen model task2/model.json.
Writes figures/*.pdf and figures/numbers.json next to this file. `figures.py` uses it for Figure 1.
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dmft_ml  # noqa: F401  (before cascade_hunters)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "task2"))
import cascade_hunters as ch
import extract as X
import loss as L
from matcher import GRID, NAMES, FeatureMatcher, load_model

from dmft_ml import position_features as PF

OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
PID = "pe_0741"  # hard, profile "miscalibrated"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID_C = "#191919", "#666666", "#dddddd"
PURPLE = "#7a3ec2"
FAM_COL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
FAM = ["energy", "presence", "crossings", "dispersion", "coexistence", "windows, jumps"]
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def templates():
    f = X.DATA / "templates.pkl"
    if not f.exists():
        X.DATA.mkdir(parents=True, exist_ok=True)
        idx = ch.theory_index()
        feats = [X.extract_template(r["name"]) for r in idx]
        f.write_bytes(pickle.dumps(dict(index=idx, feats=feats)))
    T = pickle.loads(f.read_bytes())
    return T["index"], L.pack_bank(T["feats"])


def nu_of(o, p):
    return np.array([L.gate_nu(g, p) for g in o.gate])


def template_points(o, B, c, p):
    """Template peaks read on the observed columns, in measured coordinates (gate, bias)."""
    g, v, req = [], [], []
    for j, nu in enumerate(nu_of(o, p)):
        i = int(np.floor((nu + 4.0) / 0.1 + 0.5))
        if i < 0 or i > 80:
            continue
        for k in range(B.n[c, i]):
            e = B.E[c, i, k] + p[3] + p[4] * nu
            if abs(e) <= 60:
                g.append(o.gate[j]), v.append(e), req.append(bool(B.rel[c, i, k]))
    return np.array(g), np.array(v), np.array(req)


def obs_events(o, p):
    """Events of the measured branches at calibration p, as in loss.evaluate."""
    NU = nu_of(o, p)
    Xc = o.E - (p[3] + p[4] * NU[o.col])
    nj = len(o.gate)
    eo, no = np.zeros((2, 3, L.NEV, 5)), np.zeros((2, 3), np.int64)
    h, u, se = np.empty(nj), np.empty(nj), np.empty(nj)
    rel, col = np.empty(nj, np.int64), np.empty(nj, np.int64)
    for t in range(len(o.tptr) - 1):
        idx = o.tpt[o.tptr[t] : o.tptr[t + 1]]
        for s in range(2):
            q = [a for a in (idx if s == 0 else idx[::-1]) if (NU[o.col[a]] >= 0) == (s == 0)]
            n = len(q)
            for m, a in enumerate(q):
                h[m], u[m], se[m] = abs(NU[o.col[a]]), (Xc[a] if s == 0 else -Xc[a]), o.se[a]
                rel[m], col[m] = o.good[a], o.col[a]
            if n > 1:
                L.track_events(h, u, se, rel, col, n, eo, no, s)
    # switches of the most prominent required peak inside +-20 meV
    DO = np.full(nj, -1)
    for j in range(nj):
        pm = 0.0
        for a in range(o.ptr[j], o.ptr[j + 1]):
            if o.req[a] and abs(Xc[a]) <= L.LOW and o.prom[a] > pm:
                pm, DO[j] = o.prom[a], a
    sw = []
    for j in range(nj - 1):
        a, b = DO[j], DO[j + 1]
        if a >= 0 and b >= 0 and (NU[j] >= 0) == (NU[j + 1] >= 0):
            if abs(Xc[b] - Xc[a]) > L.JUMP and o.trk[a] != o.trk[b]:
                sw.append((0.5 * (NU[j] + NU[j + 1]), Xc[a], Xc[b]))
    return NU, Xc, eo, no, sw


def main():
    pe = ch.load_pseudo(PID, "dev")
    truth = ch.dev_answers()[PID]
    index, B = templates()
    model = load_model(ROOT / "task2/model.json")
    m = FeatureMatcher(model, (index, B))
    f = X.extract_obs(pe["didv"], pe["bias"], pe["gate"])
    o = L.pack_obs(f)
    out = m.predict_features(f)
    fits = out["fits"]
    names = [r["name"] for r in index]
    c_true = names.index(truth["cascade"])
    c_best = out["best"]
    p = fits[c_best]["p"]
    p0 = np.zeros(5)
    bias, gate = np.asarray(pe["bias"], float), np.asarray(pe["gate"], float)
    M = np.clip(np.asarray(pe["didv"], float), 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    vmax = np.percentile(M[np.abs(bias) <= 60], 99.5)

    # ------------------------------------------------------------------ fig 1: peaks, nominal and fitted calibration
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.75), sharey=True, constrained_layout=True)
    ext = [gate[0], gate[-1], bias[0], bias[-1]]
    og = o.gate[o.col]
    req = o.req.astype(bool)
    for k, a in enumerate(ax):
        a.imshow(M, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=vmax, alpha=0.55 if k else 0.9)
        a.set_ylim(-60, 60)
        a.set_xlabel("gate voltage $V_g$ (V)")
    ax[0].set_ylabel("bias $V$ (mV)")
    h1 = ax[0].scatter(og[req], o.E[req], s=5, color=BLUE, lw=0)
    h2 = ax[0].scatter(og[~req], o.E[~req], s=7, facecolors="none", edgecolors=BLUE, lw=0.5)
    ax[0].set_title("(a) detected peaks", loc="left", fontsize=8)
    for a, pp, ttl in ((ax[1], p0, "(b) nominal calibration"), (ax[2], p, "(c) fitted calibration")):
        g, v, r = template_points(o, B, c_best, pp)
        a.scatter(og[req], o.E[req], s=5, color=BLUE, lw=0, label="measured")
        h3 = a.scatter(g[r], v[r], s=9, facecolors="none", edgecolors=ORANGE, lw=0.7)
        D = m.at(o, c_best, pp)[0]
        a.set_title(f"{ttl}, $D$ = {D:.2f}", loc="left", fontsize=8)
    fig.legend(
        [h1, h2, h3],
        ["measured peak, required", "measured peak, optional (ambiguous)", "template peak"],
        loc="outside upper center",
        ncol=3,
        fontsize=7,
        handletextpad=0.2,
        columnspacing=1.5,
    )
    fig.savefig(OUT / "peaks_calibration.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------ fig 2: the two maps and one slice of D
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3), constrained_layout=True)
    nu = np.linspace(-4, 4, 200)
    vg = p[0] + 9.5 * (1 + p[1]) * nu + p[2] * nu**2
    ax[0].plot(vg, 0 * nu, color=INK2, lw=1.2, ls=(0, (4, 2)), label="nominal map")
    ax[0].plot(vg, vg / 9.5 - nu, color=BLUE, lw=1.6, label="fitted map")
    ax[0].set_xlabel("gate voltage $V_g$ (V)"), ax[0].set_ylabel(r"$V_g/9.5-\nu$  (filling error)")
    ax[0].set_title("(a) gate map", loc="left", fontsize=8), ax[0].legend(fontsize=7, loc="upper left")
    ax[1].plot(nu, 0 * nu, color=INK2, lw=1.2, ls=(0, (4, 2)))
    ax[1].plot(nu, p[3] + p[4] * nu, color=BLUE, lw=1.6)
    ax[1].set_xlabel(r"filling $\nu$"), ax[1].set_ylabel(r"bias shift $V-E$ (mV)")
    ax[1].set_title("(b) bias offset", loc="left", fontsize=8)
    vs = np.linspace(-1.56, 1.56, 157)
    cost, unk, rec, nrec = np.empty(6), np.empty(6), np.empty((0, 3)), np.zeros(1, np.int64)
    mm = m.m

    def dval(c, q, soft):
        return L.evaluate(o, B, c, q, mm["floors"], mm["b"], mm["w"], mm["lam"], soft, mm["preq"], True, cost, unk, rec, nrec)

    for soft, col, lab in ((4.0, "#9dc8f7", "$s$ = 4 (first pass)"), (1.0, BLUE, "$s$ = 1 (final)")):
        d = [dval(c_best, np.array([v, *p[1:]]), soft) for v in vs]
        ax[2].plot(vs, d, color=col, lw=1.6, label=lab)
    for v in sorted({g[0] for g in GRID}):
        ax[2].axvline(v, color=GRID_C, lw=0.6, zorder=0)
    ax[2].axvline(p[0], color=INK, lw=0.6, ls=":")
    ax[2].set_xlabel(r"$V_{\rm cnp}$ (V)"), ax[2].set_ylabel("distance $D$")
    ax[2].set_title("(c) slice of $D$ through the fit", loc="left", fontsize=8), ax[2].legend(fontsize=7, loc="lower left")
    ax[2].set_ylim(0, None)
    fig.savefig(OUT / "calibration.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------ fig 3: the features, in calibrated coordinates
    NU, Xc, eo, no, sw = obs_events(o, p)
    fig, ax = plt.subplots(figsize=(7.1, 3.5), constrained_layout=True)
    sh = p[3] + p[4] * NU
    Gx = np.repeat(NU[None, :], len(bias), 0)
    Gy = bias[:, None] - sh[None, :]
    ax.pcolormesh(Gx, Gy, M, cmap="Greys", vmin=0, vmax=vmax, alpha=0.45, shading="nearest", rasterized=True)
    ax.axhspan(-L.TAU, L.TAU, color=YELLOW, alpha=0.18, lw=0)
    for t in np.unique(o.trk[o.trk >= 0]):
        k = np.flatnonzero((o.trk == t) & (o.good == 1))
        if len(k) > 1:
            k = k[np.argsort(NU[o.col[k]])]
            brk = np.flatnonzero(np.diff(o.col[k]) != 1) + 1
            for seg in np.split(k, brk):
                ax.plot(NU[o.col[seg]], Xc[seg], color=BLUE, lw=0.9)
    ax.scatter(NU[o.col[req]], Xc[req], s=5, color=BLUE, lw=0, zorder=3)
    sgn = (1, -1)
    ent = [(sgn[s] * eo[s, 0, k, 0], sgn[s] * L.TAU) for s in range(2) for k in range(no[s, 0])]
    crs = [(sgn[s] * eo[s, 1, k, 0], sgn[s] * L.LEVEL) for s in range(2) for k in range(no[s, 1])]
    if ent:
        ax.scatter(*zip(*ent, strict=True), marker="v", s=26, color=ORANGE, edgecolors="white", lw=0.6, zorder=5)
    if crs:
        ax.scatter(*zip(*crs, strict=True), marker="D", s=13, color=AQUA, edgecolors="white", lw=0.6, zorder=4)
    wins = []
    for s in range(2):
        for k in range(no[s, 2]):
            wdt, _, _, lim, h0 = eo[s, 2, k]
            if wdt > 0.05:
                wins.append((sgn[s] * h0, sgn[s] * (h0 + wdt), bool(lim)))
                ax.plot([sgn[s] * h0, sgn[s] * (h0 + wdt)], [0, 0], color=GREEN, lw=2.4, solid_capstyle="butt", zorder=4)
    for x, e0, e1 in sw:
        ax.annotate(
            "", xy=(x, e1), xytext=(x, e0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.0, shrinkA=0, shrinkB=0), zorder=6
        )

    def tag(n, xy, xytext):
        ax.annotate(
            str(n),
            xy=xy,
            xytext=xytext,
            fontsize=8,
            color="white",
            ha="center",
            va="center",
            zorder=8,
            bbox=dict(boxstyle="circle,pad=0.18", fc=INK, ec="none"),
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkB=2),
        )

    # one example of each family on the electron side
    e_pos = [(x, y) for x, y in ent if x > 0.3]
    w_pos = [w for w in wins if w[0] > 0.3]
    s_pos = [s_ for s_ in sw if s_[0] > 0.3]
    k1 = np.flatnonzero(req & (NU[o.col] > -1.6) & (NU[o.col] < -1.0) & (Xc > 15))
    if len(k1):
        a = k1[len(k1) // 2]
        tag(1, (NU[o.col[a]], Xc[a]), (NU[o.col[a]] + 0.3, Xc[a] + 8))
    k2 = np.flatnonzero(req & (NU[o.col] > -2.0) & (NU[o.col] < -1.5) & (np.abs(Xc) < 3.5))
    if len(k2):
        a = k2[len(k2) // 2]
        tag(2, (NU[o.col[a]], Xc[a]), (NU[o.col[a]] - 0.1, Xc[a] + 14))
    if e_pos:
        x, y = e_pos[len(e_pos) // 2]
        tag(3, (x, y), (x + 0.3, y + 13))
    if len(o.slopes):
        cand = [r for r in o.slopes if 0.6 < NU[o.col[r[2]]] < 3.6 and 8 < abs(Xc[r[2]]) < 22]
        if cand:
            r = cand[len(cand) // 2]
            xs, ys = NU[o.col[r]], Xc[r]
            ax.plot(xs, np.polyval(np.polyfit(xs, ys, 1), xs), color=INK, lw=2.2, alpha=0.9, zorder=6)
            tag(4, (xs[2], ys[2]), (xs[2] - 0.3, ys[2] - 11))
    if len(o.pairs):
        cand = [q for q in o.pairs if 0.5 < NU[o.col[q[0]]] < 3.5 and abs(Xc[q[1]] - Xc[q[0]]) > 9]
        if cand:
            q = cand[len(cand) // 3]
            x = NU[o.col[q[0]]]
            ax.annotate(
                "",
                xy=(x, Xc[q[1]]),
                xytext=(x, Xc[q[0]]),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=1, shrinkB=1),
                zorder=7,
            )
            tag(5, (x, 0.5 * (Xc[q[0]] + Xc[q[1]])), (x - 0.32, 0.5 * (Xc[q[0]] + Xc[q[1]]) + 2))
    if w_pos:
        w = w_pos[len(w_pos) // 2]
        tag(6, (0.5 * (w[0] + w[1]), 0), (0.5 * (w[0] + w[1]) + 0.05, -17))
    if s_pos:
        x, e0, e1 = s_pos[len(s_pos) // 2]
        tag(6, (x, 0.5 * (e0 + e1)), (x + 0.3, 0.5 * (e0 + e1) - 12))
    ax.set_xlim(-4.05, 4.05), ax.set_ylim(-45, 45)
    ax.set_xlabel(r"filling $\nu$ (fitted gate map)"), ax.set_ylabel("energy $E$ (meV), bias offset removed")
    h = [
        plt.Line2D([], [], color=BLUE, marker="o", ms=2.5, lw=0.9, label="peaks, linked into branches"),
        plt.Rectangle((0, 0), 1, 1, fc=YELLOW, alpha=0.3, label=r"$|E|\leq 4$ meV: pinned"),
        plt.Line2D([], [], color=ORANGE, marker="v", ms=5, lw=0, label="branch enters the band"),
        plt.Line2D([], [], color=AQUA, marker="D", ms=3.5, lw=0, label=r"branch crosses $\pm 6$ meV"),
        plt.Line2D([], [], color=GREEN, lw=2.4, label="pinned window"),
        plt.Line2D([], [], color=MAGENTA, marker=">", ms=4, lw=1, label="jump: strongest peak changes"),
    ]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=7, columnspacing=1.2, handletextpad=0.5)
    fig.savefig(OUT / "features.pdf", dpi=250)

    # same figure plus the CNP splitting (a task 1/3 position feature, not a matcher family) for the report
    eg = np.sort(bias[np.abs(bias) <= 60])
    j0 = np.flatnonzero(np.abs(NU) <= 0.08)
    if not len(j0):
        j0 = [int(np.argmin(np.abs(NU)))]
    o_b = np.argsort(bias)
    spec = np.mean([np.interp(eg, bias[o_b] - sh[j], M[o_b, j]) for j in j0], 0)
    ca, cb = PF.cnp_peaks(eg, np.zeros(1), spec[:, None])
    if np.isfinite(ca + cb):
        for e in (ca, cb):
            ax.plot([-0.12, 0.12], [e, e], color=PURPLE, lw=1.6, zorder=7)
        ax.annotate("", xy=(0, cb), xytext=(0, ca), arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.1, shrinkA=0, shrinkB=0), zorder=7)
        tag(7, (0.0, 0.5 * (ca + 0.5 * (ca + cb))), (-0.42, ca + 3))
        h.append(plt.Line2D([], [], color=PURPLE, marker="_", ms=6, mew=1.6, lw=1.1, label=f"CNP splitting ({cb - ca:.0f} meV)"))
        ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, fontsize=7, columnspacing=1.0, handletextpad=0.5)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"features_task1.{ext}", dpi=250)
    plt.close(fig)

    # ------------------------------------------------------------------ fig 4: ranking and decision
    ids = sorted(fits, key=lambda c: fits[c]["D"])
    Dv = np.array([fits[c]["D"] for c in ids])
    w = mm["w"]
    fig = plt.figure(figsize=(7.1, 2.9), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1])
    a0 = fig.add_subplot(gs[:, 0])
    left = np.zeros(len(ids))
    y = np.arange(len(ids))[::-1]
    for k in range(6):
        v = np.array([w[k] * fits[c]["cost"][k] for c in ids])
        a0.barh(y, v, left=left, height=0.68, color=FAM_COL[k], edgecolor="white", lw=0.8, label=FAM[k])
        left += v
    lab = [f"{index[c]['theta']:.2f}°, {index[c]['eps']:g}, {index[c]['w0w1']:g}" + ("  (truth)" if c == c_true else "") for c in ids]
    a0.set_yticks(y, lab, fontsize=7)
    a0.tick_params(axis="y", length=0)
    a0.set_xlabel(r"distance $D_c=\sum_f w_f\,\mathrm{cost}_f$ after the calibration fit")
    a0.set_title(r"(a) the 12 refined templates ($\theta$, $\varepsilon$, $w_0/w_1$)", loc="left", fontsize=8)
    a0.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=6, columnspacing=0.9, handlelength=0.9, handletextpad=0.4)
    P = np.exp(-(Dv - Dv.min()) / mm["tau"])
    P /= P.sum()
    par = np.array([[index[c]["theta"], index[c]["eps"], index[c]["w0w1"]] for c in ids])
    allv = [sorted({r[k] for r in index}) for k in ("theta", "eps", "w0w1")]
    marg = {}
    for k, (nm, sym) in enumerate((("theta", r"$\theta$ (°)"), ("eps", r"$\varepsilon$"), ("w0w1", r"$w_0/w_1$"))):
        a = fig.add_subplot(gs[k, 1])
        q = np.array([P[np.isclose(par[:, k], v)].sum() for v in allv[k]])
        marg[nm] = {f"{v:g}": float(x) for v, x in zip(allv[k], q, strict=True)}
        a.bar(range(len(q)), q, width=0.62, color=BLUE)
        a.set_xticks(range(len(q)), [f"{v:g}" for v in allv[k]], fontsize=7)
        a.set_ylim(0, 1.05), a.set_yticks([0, 1])
        a.set_ylabel(sym, fontsize=8)
        a.tick_params(axis="x", length=0)
        if k == 0:
            a.set_title(r"(b) weight per parameter value", loc="left", fontsize=8)
    fig.savefig(OUT / "decision.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------ numbers quoted in the text
    num = dict(
        id=PID,
        truth=truth,
        prediction={k: out[k] for k in ("theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma")},
        nuisance=dict(zip(NAMES, map(float, p), strict=True)),
        D_nominal=float(m.at(o, c_best, p0)[0]),
        D_fitted=float(fits[c_best]["D"]),
        ranking=[dict(name=names[c], D=float(fits[c]["D"]), cost=[float(x) for x in fits[c]["cost"]]) for c in ids],
        gap=float(Dv[1] - Dv[0]),
        marginals=marg,
        n_peaks=int(len(o.E)),
        n_required=int(req.sum()),
        n_columns=int(len(o.gate)),
        events=dict(
            entries=int(no[:, 0].sum()),
            crossings=int(no[:, 1].sum()),
            windows=int(no[:, 2].sum()),
            switches=len(sw),
            slopes=int(len(o.slopes)),
            pairs=int(len(o.pairs)),
        ),
        model=dict(
            w=[float(x) for x in w],
            tau=float(mm["tau"]),
            floors=[float(x) for x in mm["floors"]],
            n_refine=int(mm["n_refine"]),
            n_start=int(mm["n_start"]),
            softs=[float(x) for x in mm["softs"]],
            coarse_soft=float(mm["coarse_soft"]),
        ),
    )
    (OUT / "numbers.json").write_text(json.dumps(num, indent=1))
    print(
        json.dumps(
            {k: num[k] for k in ("truth", "prediction", "nuisance", "D_nominal", "D_fitted", "gap", "n_peaks", "n_required", "events")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
