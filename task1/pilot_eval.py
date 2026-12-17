"""Does the extra complexity earn its place? Known-truth tracks, degraded theory maps, omitted-sample prediction, stability."""
from itertools import product
import numpy as np
import pandas as pd
import calibration, data, peaks
from compare import broaden
from data import Spectra
from pilot_link import Link, link, predict
from threads import threads

E = np.arange(-75, 75.1, 1.0)
MAPS = ["qmc", "ipt_01", "wong_high", "wong_low", "oh_1c", "choi_4a"]
# ---------------------------------------------------------------- synthetic tracks. 'tune' shapes choose settings, 'test' shapes are never used for that
SHAPE = {"tune": {"straight": lambda x, s: -s * x, "bend": lambda x, s: 12 * np.tanh(-s * x / 12)},
         "test": {"sqrt": lambda x, s: -np.sign(x) * np.sqrt(np.abs(x)) * s * .6, "kink": lambda x, s: np.where(x < .1, -s * x, -.1 * s), "wiggle": lambda x, s: -s * x / 2 + 4 * np.sin(9 * x), "sawtooth": lambda x, s: -s * (np.mod(x + .75, .7) - .35)}}
SCEN = ["two lines", "intensity swap", "fading", "crossing", "ending + new start", "close pair", "real jump", "glitches"]


def synth(scen, shape, dnu, noise, seed):
    """Returns Spectra and list of true tracks: E(nu) with NaN where the peak does not exist."""
    r = np.random.default_rng([seed, SCEN.index(scen), int(1e4 * dnu)]); nu = np.arange(0, 1.6, dnu) - 1.6; x = nu + .8; n = len(nu); f = [g for d in SHAPE.values() for k, g in d.items() if k == shape][0]
    s = r.uniform(10, 90); a = f(x, s) + r.uniform(-3, 3); b = a - r.uniform(12, 18); ha, hb = np.full(n, 1.), np.full(n, r.uniform(.3, .8)); c0 = r.uniform(-.2, .2); T = [a, b]; H = [ha, hb]; W = [r.uniform(1.8, 3), r.uniform(2.5, 4.5)]
    if scen == "intensity swap": H[0], H[1] = .6 - .45 * np.tanh((x - c0) / .08), .6 + .45 * np.tanh((x - c0) / .08)
    if scen == "fading": H[0] = .12 + .9 * np.abs(np.tanh((x - c0) / .25))
    if scen == "crossing": T[1] = -8 * np.ones(n) + 4 * x; W = [2, 2]
    if scen == "ending + new start":                                       # one peak really ends; another starts 4-9 meV away one or two columns later
        k = int(np.argmin(np.abs(x - c0))); e = a.copy(); e[k:] = np.nan; g = a + r.choice([-1, 1]) * r.uniform(4, 9); g[:k + r.integers(1, 3)] = np.nan; T = [e, g, b - 8]; H = [ha, ha * .9, hb]; W = [2, 2.2, 3]
    if scen == "close pair": T[1] = a - 6.5; W = [2, 2]; H[1] = np.full(n, .7)
    if scen == "real jump": T[0] = np.where(x < c0, a, a + r.uniform(16, 22)); T = [np.where(x < c0, a, np.nan), np.where(x < c0, np.nan, T[0]), b - 6]; H = [ha, ha, hb]; W = [2.2, 2.2, 3]
    T = [np.where(np.abs(t) <= 58, t, np.nan) for t in T]                   # outside the detection range a peak does not count as missed
    M = .01 * (E[:, None] + 75) * np.ones(n) + sum(np.nan_to_num(h * np.exp(-.5 * ((E[:, None] - t) / w) ** 2)) for t, h, w in zip(T, H, W))
    if scen == "glitches":
        for j in r.choice(np.arange(2, n - 2), max(1, n // 25), replace=False): M[:, j] = M[:, j] * .25 + np.exp(-.5 * ((E - r.uniform(-40, 40)) / 2) ** 2)
        M[:, r.choice(np.arange(2, n - 2), max(1, n // 25), replace=False)] = np.nan
    return Spectra(scen, "toy", E, nu, M + noise * r.normal(size=M.shape), np.arange(n)), T


def label(P, T, tol=2.5):
    """True identity of each detected peak. -1 spurious, -2 two true peaks under one maximum (no single identity exists)."""
    T = np.array(T); lab = np.full(len(P), -1)
    for i, (j, e) in enumerate(zip(P.j.values, P.E.values)):
        d = np.abs(T[:, j] - e); k = np.flatnonzero(d <= tol)
        if len(k): lab[i] = k[np.nanargmin(d[k])]
    for j in np.unique(P.j):                                               # true peaks closer than 4 meV are not resolvable
        e = np.sort(T[:, j]); k = np.flatnonzero(P.j.values == j); m = (P.E.values[k][:, None] > e[:-1] - tol) & (P.E.values[k][:, None] < e[1:] + tol) & (np.diff(e) < 4); lab[k[m.any(1)]] = -2
    return lab


def steps(P, col):
    """Links made by a method: consecutive members of each branch, as (row, row, column distance)."""
    q = P[P[col] >= 0]; g = q.groupby(col); a = np.concatenate([i[:-1] for i in (v.index.values for _, v in g)] or [[]]).astype(int); b = np.concatenate([i[1:] for i in (v.index.values for _, v in g)] or [[]]).astype(int)
    return a, b, (P.j.values[b] - P.j.values[a]).astype(int)


def score(P, edges, lab, T, col):
    """Counts. A false join connects two different true peaks, or a true peak and a spurious one. Joins at merged maxima are counted apart."""
    J = P.j.values; a, b, d = steps(P, col); m = (lab[a] == -2) | (lab[b] == -2); good = (lab[a] == lab[b]) & (lab[a] >= 0); bad = ~m & ~good & ((lab[a] >= 0) | (lab[b] >= 0)); made = set(zip(a, b)); want1 = want2 = got1 = got2 = flagged = 0; Tn = np.array(T)
    unc = set(zip(edges.a[edges.status == "uncertain"], edges.b[edges.status == "uncertain"])) if col != "A" else set()
    det = P.credible.values & (lab >= 0)
    for t in range(len(T)):
        k = np.flatnonzero(det & (lab == t)); k = k[np.unique(J[k], return_index=True)[1]]
        for u, v in zip(k[:-1], k[1:]):
            if J[v] - J[u] == 1: want1 += 1; got1 += (u, v) in made; flagged += (u, v) in unc and (u, v) not in made
            elif J[v] - J[u] == 2: want2 += 1; got2 += (u, v) in made; flagged += (u, v) in unc and (u, v) not in made
    g = good & (d == 2); mid = [0.5 * (P.E.values[u] + P.E.values[v]) - Tn[lab[u], J[u] + 1] for u, v in zip(a[g], b[g])]
    frag = sum(P.loc[det & (lab == t), col].nunique() for t in range(len(T)) if (det & (lab == t)).any()); n = sum((det & (lab == t)).any() for t in range(len(T)))
    return dict(true_links=want1, found_links=got1, true_gaps=want2, found_gaps=got2, flagged=flagged, false_joins=int(bad.sum()), false_gap_joins=int((bad & (d == 2)).sum()), joins_at_merge=int(m.sum()), pieces=frag, tracks=n,
                true_points=int(np.isfinite(Tn).sum()), found_points=int(det.sum()), gap_abs_err=float(np.nansum(np.abs(mid))), gap_err_n=len(mid))


def one(scen, shape, dnu, noise, seed, cfg, ps):
    s, T = synth(scen, shape, dnu, noise, seed); pk, _ = peaks.detect(s, cfg); rows = []
    for name, p in ps.items():
        P, ed = link(pk, s.nu, cfg, p); lab = label(P, T); base = dict(scenario=scen, shape=shape, dnu=dnu, noise=noise, seed=seed, setting=name)
        rows += [base | dict(method=m) | score(P, ed, lab, T, m) for m in ("A", "B", "C")]
    return rows


def rates(t, by):
    g = t.groupby(by, sort=False)[["true_links", "found_links", "true_gaps", "found_gaps", "flagged", "false_joins", "false_gap_joins", "joins_at_merge", "pieces", "tracks", "true_points", "found_points", "gap_abs_err", "gap_err_n"]].sum()
    return g.assign(link_recall=g.found_links / g.true_links, gap_recall=g.found_gaps / g.true_gaps, unresolved=1 - (g.found_links + g.found_gaps) / (g.true_links + g.true_gaps), false_per_1000=1000 * g.false_joins / (g.found_links + g.found_gaps), pieces_per_track=g.pieces / g.tracks,
                    missed_detections=1 - g.found_points / g.true_points, gap_err_meV=g.gap_abs_err / g.gap_err_n).reset_index()


GRID = [(d, n) for d in (.016, .05, .1) for n in (.02, .08)]


def tune(cfg, seeds=4):
    """Choose settings on the 'tune' shapes only. Rule: among settings with no more false joins than A, take the best recovery of
    true links by C, averaged with equal weight over the three samplings; ties within 0.5% go to the lower order, then the shorter history.
    Slopes run from 10 to 90 meV per filling, because the IPT ridge reaches about 70; a limit of 45 would break that ridge."""
    P = {f"o{o}_s{s:g}_v{v:g}_h{h:g}": Link(order=o, sigma=s, slope=v, hist=h) for o, s, v, h in product((0, 1, 2), (.5, 1., 1.5), (25., 40., 60., 90.), (.15, .3)) if o or h < .2}
    t = pd.DataFrame([r for sc in SCEN for sh in SHAPE["tune"] for d, n in GRID for sd in range(seeds) for r in one(sc, sh, d, n, sd, cfg, P)]); a = rates(t, ["setting", "method"]); C = a[a.method == "C"].copy(); fa = a[a.method == "A"].false_joins.max()
    b = rates(t[t.method == "C"], ["setting", "dnu"]); C["recall"] = C.setting.map(1 - b.groupby("setting").unresolved.mean()).values; C["order"] = [P[k].order for k in C.setting]; C["hist"] = [P[k].hist for k in C.setting]; ok = C[C.false_joins <= fa]; ok = ok if len(ok) else C[C.false_joins == C.false_joins.min()]
    alt = {f"best order {o}": P[g.sort_values("recall").setting.iloc[-1]] for o, g in ok.groupby("order")}
    best = ok[ok.recall >= ok.recall.max() - .005].sort_values(["order", "hist", "false_joins"]).iloc[0]; return P[best.setting], C.assign(false_joins_A=fa, chosen=C.setting == best.setting), alt


def test(cfg, p, seeds=range(100, 115), alt=None):
    """Held-out shapes and seeds. `alt`: the best tuned setting of each other order, reported beside the chosen one, never swapped in."""
    return pd.DataFrame([r for sc in SCEN for sh in SHAPE["test"] for d, n in GRID for sd in seeds for r in one(sc, sh, d, n, sd, cfg, {"chosen": p} | (alt or {}))])


# ---------------------------------------------------------------- theory maps: native tracks as reference only
def reference(key, cfg, p):
    s = data.load(key).clip(4.); pk, _ = peaks.detect(s, cfg); P, ed = link(pk, s.nu, cfg, p); a, b, d = steps(P, "A"); A = set(zip(a, b)); B = set(zip(*steps(P, "B")[:2])); both = A & B
    q = P[P.credible]; i = {r: k for k, r in enumerate(q.index)}; nxt = {i[a]: i[b] for a, b in both}; from pilot_link import components
    P["ref"] = -1; P.loc[q.index, "ref"] = components(len(q), nxt.items()); n = P[P.ref >= 0].groupby("ref").size(); P.loc[~P.ref.isin(n[n >= 5].index), "ref"] = -1; return s, pk, P


def truth_curves(s, P):
    T = []
    for _, g in P[P.ref >= 0].groupby("ref"): e = np.full(len(s.nu), np.nan); e[g.j.values] = g.E.values; T.append(e)
    return T


def degrade(cfg, p, seeds=10):
    """(1) hide single detections of reference tracks; (2) add instrument broadening, noise and coarser filling."""
    rows = []
    for key in ("qmc", "ipt_01"):
        s, pk, P = reference(key, cfg, p); T = truth_curves(s, P)
        for sd in range(seeds):
            r = np.random.default_rng(sd); k = P.index[(P.ref >= 0) & P.E.abs().le(60)]; hide = r.choice(k, len(k) // 12, replace=False)
            for how in ("marked weak", "removed"):
                q = P[pk.columns].copy()
                if how == "removed": q = q.drop(index=hide)
                else: q.loc[hide, "credible"] = False
                q = q.reset_index(drop=True); R, ed = link(q, s.nu, cfg, p); lab = label(R, T); rows += [dict(map=key, test=f"hide 1 in 12, {how}", seed=sd, method=m) | score(R, ed, lab, T, m) for m in "ABC"]
            for nm, sig, snr, step in (("broadened 1.3 meV", 1.31, None, 1), ("broadened + noise", 1.31, 25, 1), ("broadened + noise, every 2nd filling", 1.31, 25, 2), ("broadened + noise, every 4th filling", 1.31, 25, 4)):
                if (snr is None and sd) or (key == "ipt_01" and step > 1): continue
                b = broaden(s, sig) if sig else s; ix = np.arange(sd % step, len(s.nu), step); w = np.abs(s.E) <= 60; amp = np.ptp(b.M[w], axis=0).mean(); M = np.array([np.interp(np.arange(-100, 100.1, 1.), b.E, b.M[:, j]) for j in ix]).T
                if snr: M = M + amp / snr / 4 * r.normal(size=M.shape)
                v = Spectra(key, "toy", np.arange(-100, 100.1, 1.), s.nu[ix], M, np.arange(len(ix))); q, _ = peaks.detect(v, cfg); R, ed = link(q, v.nu, cfg, p); TT = [t[ix] for t in T]; lab = label(R, TT)
                rows += [dict(map=key, test=nm, seed=sd, method=m) | score(R, ed, lab, TT, m) for m in "ABC"]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- is a cubic worth it?
def heldout(cfg, p):
    """Predict omitted samples of long A-tracks (A uses no prediction, so it favours no order). 'next': extrapolate one step from at
    least 6 earlier points. 'gap': interpolate across 1 or 3 omitted points from 4 on each side. Orders share the same samples."""
    rows = []
    for key in MAPS:
        s = data.load(key).clip(4.); pk, _ = peaks.detect(s, cfg); q = threads(pk, s.nu, cfg); q = q[(q.nu <= 0) & (q.nu >= -2)]
        for _, g in q.groupby("thread"):
            x, e = g.nu.values, g.E.values
            if len(x) < 9: continue
            for i in range(6, len(x)): rows += [dict(map=key, task="next point", order=o, err=abs(predict(x[:i], e[:i], x[i], p.but(hist=max(.15, 5.1 * (x[i] - x[i - 1]))), o)[0] - e[i])) for o in range(4)]
            for w in (1, 3):
                for i in range(4, len(x) - 3 - w):
                    c = i + w // 2; k = np.r_[i - 4:i, i + w:i + w + 4]; k = k[k < len(x)]
                    for o in range(4):
                        t = x[k] - x[c]; A = np.vander(t, o + 1, increasing=True); pr = np.diag(np.array([0, p.slope ** -2, p.curv ** -2, p.cubic ** -2])[:o + 1]); rows.append(dict(map=key, task=f"interior, {w} omitted", order=o, err=abs(np.linalg.solve(A.T @ A / p.sigma ** 2 + pr, A.T @ e[k])[0] / p.sigma ** 2 - e[c])))
    t = pd.DataFrame(rows); return t.groupby(["map", "task", "order"]).err.agg(n="size", mean_abs="mean", p90=lambda v: v.quantile(.9)).reset_index()


# ---------------------------------------------------------------- stability on the real maps (no accuracy without labels)
def survive(P, R, x, y, col):
    """Share of links in P whose two peaks are found again in R (same column, within 2 meV) and are linked there too."""
    a, b, d = steps(P, col); k = (P.nu.values[a] <= .001) & (P.nu.values[a] >= -2); a, b = a[k], b[k]; by = {j: g for j, g in R[R.credible].groupby("j")}
    def find(i):
        g = by.get(P.j.values[i]); m = None if g is None else (g.E - P.E.values[i]).abs(); return -1 if m is None or m.min() > 2 else m.idxmin()
    A, B = np.array([find(i) for i in a], int), np.array([find(i) for i in b], int); seen = (A >= 0) & (B >= 0); made = set(zip(*steps(R, col)[:2])); out = {u: v for u, v in made}
    kept = sum((u, v) in made for u, v in zip(A[seen], B[seen])); other = sum(u in out and out[u] != v for u, v in zip(A[seen], B[seen])); return dict(links=len(a), seen=int(seen.sum()), kept=int(kept), joined_elsewhere=int(other), broken=int(seen.sum() - kept - other))


def stability(cfg, p):
    rows = []
    for key in MAPS:
        s = data.load(key).clip(4.); pk, _ = peaks.detect(s, cfg); P, _ = link(pk, s.nu, cfg, p)
        V = {"smoothing 0.7 meV": (cfg.but(smooth_meV=.7), p, s.nu), "smoothing 2 meV": (cfg.but(smooth_meV=2.), p, s.nu), "threshold 2 sigma": (cfg.but(prom_sigma=2.), p, s.nu), "threshold 4 sigma": (cfg.but(prom_sigma=4.), p, s.nu),
             "half / double slope limit": None, "gate curvature +0.1": (cfg, p, calibration.unwarp(np.clip(s.nu, -4, 4), .1)), "gate curvature -0.1": (cfg, p, calibration.unwarp(np.clip(s.nu, -4, 4), -.1)), "gate scale +5%": (cfg, p, s.nu * 1.05)}
        for nm, v in V.items():
            for c, q, x in ([v] if v else [(cfg, p.but(slope=p.slope / 2), s.nu), (cfg, p.but(slope=p.slope * 2), s.nu)]):
                if s.kind != "stm" and nm.startswith("gate"): continue
                if np.any(np.diff(x) <= 0): x = s.nu + np.linspace(0, 1e-6, len(x)) + (x - s.nu)
                k, _ = peaks.detect(s, c); R, _ = link(k, x, c, q); rows += [dict(map=key, change=nm, method=m) | survive(P, R, s.nu, x, m) for m in "ABC"]
    return pd.DataFrame(rows).groupby(["map", "change", "method"], sort=False).sum().reset_index()
