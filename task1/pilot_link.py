"""Pilot: follow every spectral peak in energy, without using its intensity.

A  = threads.threads (v2, unchanged): nearest energy in the next column, stops at a missing detection.
B  = predict the next energy from recent points of the same track, then assign one-to-one. Both scan directions must agree.
C  = B plus bridges over ONE missing detection, when both sides predict each other and nothing else competes.

Prediction: polynomial of the recent points in actual filling, with soft limits (Gaussian priors) on slope and curvature.
One point gives "same energy, wide uncertainty", so the rule starts as a distance rule and sharpens as points accumulate.
Prominence, height and width are carried along for inspection. They never enter a cost. No integer filling or E = 0 is favoured.
A link is FIRM only if it wins clearly in both directions. Otherwise the track stops and the link is kept as 'uncertain'."""
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threads import threads


@dataclass(frozen=True)
class Link:
    order: int = 1            # 0 distance only, 1 slope, 2 slope + curvature, 3 cubic (tested, see pilot_eval.heldout)
    sigma: float = 1.0        # meV, scatter of a peak position
    slope: float = 40.0       # meV per filling, width of the slope prior
    curv: float = 200.0       # meV per filling^2
    cubic: float = 1000.0     # meV per filling^3
    hist: float = 0.15        # filling range of recent points used (at least the last two are always used)
    gate: float = 3.0         # largest accepted |observed - predicted| in predictive standard deviations
    margin: float = 4.0       # next-best complete assignment must be worse by this much (chi2 units)
    max_gap_nu: float = 0.15  # no link across a larger step (v2 rule)
    bridge_min_n: int = 3     # points needed on each side of a bridge
    bridge_steps: float = 2.5 # bridge length <= this many local steps
    bridge_nu: float = 0.21   # ... and <= this filling
    bridge_sd: float = 4.0    # meV: no bridge if the prediction itself is less certain than this

    def but(self, **k): return replace(self, **k)


def predict(x, e, x0, p, order=None):
    """Mean and sd of the smooth trend at x0, from points (x, e) ordered with the nearest to x0 LAST."""
    x, e = np.asarray(x, float), np.asarray(e, float); k = np.abs(x - x[-1]) <= p.hist; k[-2:] = True
    t, y = x[k] - x0, e[k]; o = p.order if order is None else order
    A = np.vander(t, o + 1, increasing=True); prior = np.array([0, p.slope ** -2, p.curv ** -2, p.cubic ** -2])[:o + 1]
    if o == 0:                                                     # distance only: last energy, uncertainty grows with the step
        return y[-1], np.hypot(p.sigma, p.slope * abs(t[-1]))
    C = np.linalg.inv(A.T @ A / p.sigma ** 2 + np.diag(prior)); return float((C @ A.T @ y)[0] / p.sigma ** 2), float(np.sqrt(C[0, 0]))


def assign(z2, G2):
    """Best one-to-one assignment with 'no match' always allowed. For each link also the margin to the best solution without it."""
    g = np.where(z2 < G2, G2 - z2, 0.0); a, b = linear_sum_assignment(-g); total = g[a, b].sum(); out = []
    for i, k in zip(a, b):
        if g[i, k] <= 0: continue
        h = g.copy(); h[i, k] = 0; c, d = linear_sum_assignment(-h)
        alt = [(int(u), int(v)) for u, v in zip(c, d) if h[u, v] > 0 and (u == i or v == k)]
        out.append((int(i), int(k), float(total - h[c, d].sum()), alt))
    return out


def one_way(q, x, p):
    """One scan. q: credible peaks with j, E. x: coordinate per column in scan order. Returns {(row, row): dict}, rivals."""
    E = q.E.values; J = q.j.values; by = {j: np.flatnonzero(J == j) for j in np.unique(J)}; hist = {}; links = {}; rivals = []
    order = np.argsort(x); pos = {}
    for m, j in enumerate(order):
        cur = by.get(j, np.array([], int)); old, hist = hist, {}
        if m and abs(x[j] - x[order[m - 1]]) <= p.max_gap_nu + 1e-6 and len(cur) and old:
            T = list(old); pr = [predict(*zip(*old[t]), x[j], p) for t in T]
            mu, sd = np.array([a for a, _ in pr]), np.array([b for _, b in pr]); tot = np.sqrt(sd ** 2 + p.sigma ** 2)
            z = (E[cur][None] - mu[:, None]) / tot[:, None]
            for i, k, mar, alt in assign(z ** 2, p.gate ** 2):
                r, c = T[i], cur[k]; ok = mar >= p.margin
                links[(r, c)] = dict(z=z[i, k], pred=mu[i], pred_sd=sd[i], margin=mar, clear=ok, n_hist=len(old[r]))
                if ok: hist[c] = old[r] + [(x[j], E[c])]
                else: rivals += [(T[u], cur[v]) for u, v in alt]
        for c in cur: hist.setdefault(c, [(x[j], E[c])])
    return links, rivals


def components(n, pairs):
    nxt = dict(pairs); has = set(nxt.values()); tid = np.full(n, -1); k = 0
    for i in range(n):
        if i in has: continue
        while True:
            tid[i] = k
            if i not in nxt: break
            i = nxt[i]
        k += 1
    return tid


def link(pk, nu, cfg, p=Link(), bridge=True):
    """Returns (points, edges). points: all candidates, credible or not, with branch ids 'A', 'B', 'C' (-1 = not credible).
    edges: one row per link with rows a, b (index into points), status and evidence."""
    P = pk.sort_values(["j", "E"]).reset_index(drop=True); q = P[P.credible]; row = q.index.values; x = np.asarray(nu, float)
    P["A"] = -1; P.loc[row, "A"] = threads(P, x, cfg).thread.reindex(row).values
    f, rf = one_way(q, x, p); b, rb = one_way(q, -x, p); b = {(v, u): d for (u, v), d in b.items()}; rb = [(v, u) for u, v in rb]
    ed = []; firm = [e for e in f if e in b and f[e]["clear"] and b[e]["clear"]]; fs = set(firm)
    for e in sorted(set(f) | set(b) | set(rf) | set(rb)):
        F, B = f.get(e), b.get(e)
        why = "firm" if e in fs else "rival" if F is None and B is None else "one direction" if F is None or B is None else "not unique"
        ed.append(dict(a=row[e[0]], b=row[e[1]], status="firm" if e in fs else "uncertain", why=why, z_up=F and F["z"], z_down=B and B["z"], margin_up=F and F["margin"], margin_down=B and B["margin"]))
    tB = components(len(q), firm); P["B"] = -1; P.loc[row, "B"] = tB; P["C"] = P["B"]
    if bridge:
        br = bridges(P, x, firm, {(e["a"], e["b"]) for e in ed}, row, p); ed += br
        P.loc[row, "C"] = components(len(q), firm + [(int(np.searchsorted(row, r["a"])), int(np.searchsorted(row, r["b"]))) for r in br if r["status"] == "bridge"])
    cols = ["a", "b", "status", "why", "z_up", "z_down", "margin_up", "margin_down", "mid_row", "mid_E", "mid_z"]
    return P, pd.DataFrame(ed).reindex(columns=cols).assign(**{c: lambda t, c=c: pd.to_numeric(t[c]) for c in cols[4:]})


def bridges(P, x, firm, known, row, p):
    """Join an end in column m-1 to a start in column m+1. Only the two observed energies are measurements.
    The middle column is described, never filled: 'weak maximum' (rejected candidate at the expected energy), 'no data'
    (masked column) or 'no maximum'. Only the first two become bridges: a peak absent from good data has really gone."""
    E, J = P.E.values, P.j.values; out_ = {row[a] for a, _ in firm} | {a for a, _ in known}; in_ = {row[b] for _, b in firm} | {b for _, b in known}
    tr = {t: g.index.values for t, g in P[P.B >= 0].groupby("B")}; starts, ends = {}, {}
    for r in tr.values():
        if len(r) >= 2:                                           # two points: shown as uncertain, never joined
            if r[-1] not in out_: ends.setdefault(J[r[-1]], []).append(r)
            if r[0] not in in_: starts.setdefault(J[r[0]], []).append(r)
    res = []
    for m in range(1, len(x) - 1):
        L, R = ends.get(m - 1, []), starts.get(m + 1, []); d = x[m + 1] - x[m - 1]
        near = np.diff(x[max(m - 4, 0):m + 5])
        if not L or not R or d > p.bridge_nu + 1e-6 or d > p.bridge_steps * np.median(near) + 1e-9: continue
        up = [predict(x[J[r]], E[r], x[m + 1], p) for r in L]; dn = [predict(x[J[r[::-1]]], E[r[::-1]], x[m - 1], p) for r in R]
        zu = np.array([[(E[s[0]] - u[0]) / np.hypot(u[1], p.sigma) for s in R] for u in up]); zd = np.array([[(E[r[-1]] - v[0]) / np.hypot(v[1], p.sigma) for v in dn] for r in L])
        bad = np.array([[max(u[1], v[1]) > p.bridge_sd for v in dn] for u in up]); z2 = np.where(bad, 1e9, np.maximum(zu ** 2, zd ** 2))
        for i, k, mar, alt in assign(z2, p.gate ** 2):
            a, b = L[i][-1], R[k][0]; w = (x[m] - x[m - 1]) / d; mid = (1 - w) * E[a] + w * E[b]
            sd = np.sqrt((p.sigma ** 2) * 1.5 + (p.slope * d / 4) ** 2 * (len(L[i]) < 3)); here = P.index[J == m]; c = here[np.argmin(np.abs(E[here] - mid))] if len(here) else -1
            hit = c >= 0 and abs(E[c] - mid) <= p.gate * sd; occ = hit and P.credible[c]
            mid_is = "no data" if not len(here) else "occupied by another track" if occ else "weak maximum" if hit else "no maximum"
            short = min(len(L[i]), len(R[k])) < p.bridge_min_n; ok = mar >= p.margin and not short and mid_is in ("weak maximum", "no data")
            res.append(dict(a=a, b=b, status="bridge" if ok else "uncertain", why="bridge not unique" if mar < p.margin else f"{mid_is}, too few points" if short else mid_is, z_up=zu[i, k], z_down=zd[i, k], margin_up=mar, margin_down=mar,
                            mid_row=c if hit else np.nan, mid_E=E[c] if hit else np.nan, mid_z=(E[c] - mid) / sd if hit else np.nan))
    return res
