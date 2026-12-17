"""Calibrated distance between cached cascade features: D(c, p) = sum_f w_f [cost_f + lam * u_f]. No pixels are read here.

Conventions (identical to dmft_ml.calib_match._render, checked in test_task2.py):
    gate = V_cnp + 9.5 (1 + dV_rel) nu + c_nl nu^2      -> continuous nu(gate) by the monotone inverse
    E    = bias - dE0 - gamma * nu                       -> continuous nu in the shift, nearest 0.1 node for the bank
h = |nu|, u = sign(nu) E. Side 0: nu >= 0, side 1: nu < 0.

The template is read on the observed columns ("virtual scan") and both maps then go through the SAME feature code, so the
0.1 filling quantisation enters both sides equally. Everything (sides, bands, crossings, slopes, widths, switches) is
recomputed for each p from measured peak positions.

Evidence states. A peak is REQUIRED (accepted, R >= 7/9, inside the energy margin; templates also need a prominence that the
observed column could have resolved) or OPTIONAL (ambiguous). Unmatched required peaks cost 1, optional ones 0, so an ambiguous
maximum can excuse a missing peak and never counts as evidence. Unknown comparisons cost b_f and raise u_f. Columns moved
outside |nu| <= 4.05 cost 1. The limit is common to all templates: a template-specific range would leak the generator's
column clipping."""
from typing import NamedTuple

import numpy as np
from numba import njit

FAM = ("energy", "presence", "crossings", "dispersion", "coexistence", "windows")
W0 = np.array([0.50, 0.15, 0.15, 0.10, 0.05, 0.05])
FLOORS = ("energy", "event_h", "spacing", "slope", "separation", "width", "jump")
FLOOR0 = np.array([0.6, 0.04, 0.05, 6.0, 0.8, 0.06, 2.0])
FLOOR_MIN = np.array([0.3, 0.015, 0.02, 1.5, 0.3, 0.02, 0.5])
B0 = np.full(6, 0.5)
TAU, LEVEL, LOW, JUMP = 4.0, 6.0, 20.0, 8.0
BAND_M = 0.5  # meV: peaks this close to a band edge make the count ambiguous
REQ_E, MAX_E = 56.0, 60.0
NEV = 48


class Obs(NamedTuple):
    gate: np.ndarray
    thr: np.ndarray
    ptr: np.ndarray
    E: np.ndarray
    se: np.ndarray
    req: np.ndarray
    prom: np.ndarray
    trk: np.ndarray
    good: np.ndarray  # required and on a stable parent branch
    tptr: np.ndarray  # tracks that come near zero: pointers into tpt
    tpt: np.ndarray
    col: np.ndarray
    slopes: np.ndarray  # (n, 5) peak rows of one stable branch in five neighbouring columns
    pairs: np.ndarray  # (n, 2) neighbouring required peaks inside +-20 meV (measured)


class Bank(NamedTuple):
    n: np.ndarray
    E: np.ndarray
    se: np.ndarray
    prom: np.ndarray
    rel: np.ndarray
    stab: np.ndarray
    trk: np.ndarray
    slot: np.ndarray  # (cand, track, node) -> slot or -1
    nz: np.ndarray  # tracks that come near zero
    nnz: np.ndarray


# ------------------------------------------------------------------ packing
def pack_obs(f, r_min=7 / 9 - 1e-9, weak=0.5):
    E, j = f["E"], f["j"]
    k = (np.abs(E) <= MAX_E) & (f["cred"] | (f["prom"] >= weak * f["thr"][j]))
    k = np.flatnonzero(k)
    k = k[np.lexsort((f["br"][k], E[k], j[k]))]  # any input order gives the same observation
    r = {a: f[a][k] for a in ("j", "E", "se", "prom", "cred", "R", "br", "stable")}
    nc = len(f["gate"])
    req = r["cred"] & (r["R"] >= r_min) & (np.abs(r["E"]) <= REQ_E + 1)
    good = req & r["stable"]
    ptr = np.searchsorted(r["j"], np.arange(nc + 1))
    by = {}
    for i in np.flatnonzero(r["br"] >= 0):
        by.setdefault(int(r["br"][i]), []).append(i)
    tp, tl, sl = [0], [], []
    for b in sorted(by):
        q = by[b]
        if len(q) >= 2 and min(abs(r["E"][i]) for i in q) <= 14:
            tl += q
            tp.append(len(tl))
        for m in range(2, len(q) - 2):
            w = q[m - 2 : m + 3]
            if r["j"][w[-1]] - r["j"][w[0]] == 4 and good[w].all() and abs(r["E"][q[m]]) <= 25:
                sl.append(w)
    pr = []
    for c in range(nc):
        q = [i for i in range(ptr[c], ptr[c + 1]) if req[i] and abs(r["E"][i]) <= LOW]
        pr += list(zip(q[:-1], q[1:]))
    f8 = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    i8 = lambda a: np.ascontiguousarray(a, dtype=np.int64)
    return Obs(f8(f["gate"]), f8(f["thr"]), i8(ptr), f8(r["E"]), f8(r["se"]), i8(req), f8(r["prom"]), i8(r["br"]), i8(good), i8(tp), i8(tl), i8(r["j"]),
               i8(np.array(sl).reshape(-1, 5)), i8(np.array(pr).reshape(-1, 2)))


def pack_bank(feats, r_min=7 / 9 - 1e-9, weak=0.01):
    C, N = len(feats), 81
    keep = []
    for f in feats:
        k = (np.abs(f["E"]) <= 72) & (f["cred"] | (f["prom"] >= weak))
        keep.append({a: f[a][k] for a in ("j", "E", "se", "prom", "cred", "R", "br", "stable")})
    K = max(np.bincount(r["j"]).max() for r in keep)
    B = max(r["br"].max() + 1 for r in keep)
    sh = (C, N, K)
    n, slot, nz, nnz = np.zeros((C, N), np.int64), np.full((C, B, N), -1, np.int64), np.full((C, B), -1, np.int64), np.zeros(C, np.int64)
    E, se, prom = np.zeros(sh), np.zeros(sh), np.zeros(sh)
    rel, stab, trk = np.zeros(sh, np.int64), np.zeros(sh, np.int64), np.full(sh, -1, np.int64)
    for c, (f, r) in enumerate(zip(feats, keep)):
        for i, node in enumerate(f["near"]):
            q = np.flatnonzero(r["j"] == node)
            m = len(q)
            n[c, i] = m
            E[c, i, :m], se[c, i, :m], prom[c, i, :m] = r["E"][q], r["se"][q], r["prom"][q]
            rel[c, i, :m], stab[c, i, :m], trk[c, i, :m] = r["cred"][q] & (r["R"][q] >= r_min), r["stable"][q], r["br"][q]
            for s in range(m):
                if trk[c, i, s] >= 0:
                    slot[c, trk[c, i, s], i] = s
        for b in np.unique(r["br"][r["br"] >= 0]):
            if np.abs(r["E"][r["br"] == b]).min() <= 9:
                nz[c, nnz[c]] = b
                nnz[c] += 1
    return Bank(n, E, se, prom, rel, stab, trk, slot, nz, nnz)


# ------------------------------------------------------------------ numerics
@njit(cache=True)
def rho(z):
    return min(1.0, (np.sqrt(1.0 + z * z) - 1.0) / (np.sqrt(10.0) - 1.0))


@njit(cache=True)
def gate_nu(g, p):
    dv, a, c = 9.5 * (1.0 + p[1]), p[2], p[0] - g
    if abs(a) < 1e-9:
        return -c / dv
    return (-dv + np.sqrt(max(dv * dv - 4 * a * c, 0.0))) / (2 * a)


@njit(cache=True)
def align(C, ua, na, ub, nb, mt):
    """Order-preserving one-to-one assignment with dummies. Pair cost (ua + ub) C, unmatched cost u. C > 1.5 forbids a pair.
    With rho capped at 1 an optimal assignment of required peaks only uses the convex part of rho, where crossing pairs cannot
    win. With optional peaks an unordered assignment could be cheaper if several peaks sat within one scale; order is kept."""
    D = np.empty((na + 1, nb + 1))
    D[0, 0] = 0.0
    for i in range(na):
        D[i + 1, 0] = D[i, 0] + ua[i]
    for k in range(nb):
        D[0, k + 1] = D[0, k] + ub[k]
    for i in range(na):
        for k in range(nb):
            v = min(D[i, k + 1] + ua[i], D[i + 1, k] + ub[k])
            if C[i, k] <= 1.5:
                v = min(v, D[i, k] + (ua[i] + ub[k]) * C[i, k])
            D[i + 1, k + 1] = v
    den = 0
    for i in range(na):
        den += ua[i]
        mt[i] = -1
    for k in range(nb):
        den += ub[k]
    i, k = na, nb
    while i > 0 and k > 0:
        if C[i - 1, k - 1] <= 1.5 and C[i - 1, k - 1] < 1.0 and D[i - 1, k - 1] + (ua[i - 1] + ub[k - 1]) * C[i - 1, k - 1] <= D[i, k] + 1e-12:
            mt[i - 1] = k - 1
            i -= 1
            k -= 1
        elif D[i - 1, k] + ua[i - 1] <= D[i, k] + 1e-12:
            i -= 1
        else:
            k -= 1
    return D[na, nb], den


@njit(cache=True)
def track_events(h, u, se, rel, col, n, ev, nev, side):
    """Events of one branch on one side, points ordered outward. ev[side, kind, k] = (x, s, req, tag/bound).
    kind 0: entry into the near-zero band from the incoming side, 1: crossings of u = 6 meV, 2: near-zero widths."""
    for m in range(1, n):
        if abs(col[m] - col[m - 1]) != 1:
            continue
        du, dh = u[m] - u[m - 1], h[m] - h[m - 1]
        if du == 0 or dh <= 0:
            continue
        sh = np.sqrt(0.5 * (se[m] ** 2 + se[m - 1] ** 2)) * dh / abs(du)
        r = rel[m] * rel[m - 1]
        if u[m - 1] > TAU and u[m] <= TAU and nev[side, 0] < NEV:
            e = ev[side, 0, nev[side, 0]]
            e[0], e[1], e[2], e[3] = h[m - 1] + (TAU - u[m - 1]) * dh / du, sh, r, 1.0
            nev[side, 0] += 1
        if (u[m - 1] > LEVEL) != (u[m] > LEVEL) and nev[side, 1] < NEV:
            e = ev[side, 1, nev[side, 1]]
            e[0], e[1], e[2], e[3] = h[m - 1] + (LEVEL - u[m - 1]) * dh / du, sh, r, (1.0 if du < 0 else -1.0)
            nev[side, 1] += 1
    a = 0
    while a < n:
        if abs(u[a]) > TAU:
            a += 1
            continue
        c, r = a, rel[a]
        while c + 1 < n and abs(u[c + 1]) <= TAU and abs(col[c + 1] - col[c]) == 1:
            c += 1
            r *= rel[c]
        lo = a > 0 and abs(col[a] - col[a - 1]) == 1
        hi = c < n - 1 and abs(col[c + 1] - col[c]) == 1
        x0, x1 = h[a], h[c]
        s2 = 0.0
        if lo and hi:
            t = TAU if u[a - 1] > 0 else -TAU
            f = (h[a] - h[a - 1]) / (u[a] - u[a - 1])
            x0 = h[a - 1] + (t - u[a - 1]) * f
            s2 += (se[a] * f) ** 2
            t = TAU if u[c + 1] > 0 else -TAU
            f = (h[c + 1] - h[c]) / (u[c + 1] - u[c])
            x1 = h[c] + (t - u[c]) * f
            s2 += (se[c] * f) ** 2
        if (c > a or (lo and hi)) and nev[side, 2] < NEV:
            e = ev[side, 2, nev[side, 2]]
            e[0], e[1], e[2], e[3], e[4] = x1 - x0, np.sqrt(s2), r, (0.0 if lo and hi else 1.0), h[a]
            nev[side, 2] += 1
        a = c + 1


@njit(cache=True)
def sort_events(ev, n, key):
    for i in range(1, n):
        k = i
        while k > 0 and ev[k - 1, key] > ev[k, key]:
            for q in range(5):
                ev[k, q], ev[k - 1, q] = ev[k - 1, q], ev[k, q]
            k -= 1


@njit(cache=True)
def note(rec, nrec, kind, d, s2):
    """Matched residuals for the floor estimate. rec has no rows in normal use."""
    if nrec[0] < rec.shape[0]:
        rec[nrec[0], 0], rec[nrec[0], 1], rec[nrec[0], 2] = kind, d, s2
        nrec[0] += 1


# ------------------------------------------------------------------ the distance
@njit(cache=True)
def evaluate(o, B, c, p, fl, b, w, lam, soft, preq, full, cost, unk, rec, nrec):
    """Fills cost[6] (b_f already inserted) and unk[6]. Returns D. full=False: energy and presence only (coarse stage)."""
    nj, K = len(o.gate), B.E.shape[2]
    NU, NI = np.empty(nj), np.empty(nj, np.int64)
    OM = np.full(len(o.E), -1, np.int64)
    X = np.empty(len(o.E))
    S = np.zeros((2, 2, 2))  # (energy|presence, side, sum|n)
    Un = np.zeros((2, 2))
    mxo = 1
    for j in range(nj):
        mxo = max(mxo, o.ptr[j + 1] - o.ptr[j])
    C, ua, ub, mt = np.empty((mxo, K)), np.empty(mxo, np.int64), np.empty(K, np.int64), np.empty(mxo, np.int64)
    sl = np.empty(K, np.int64)
    TH = np.zeros((nj, 2), np.int64)
    DO, DT = np.full(nj, -1, np.int64), np.full(nj, -1, np.int64)
    TR = np.zeros((nj, K), np.int64)  # template slot required in this column
    for j in range(nj):
        nu = gate_nu(o.gate[j], p)
        NU[j] = nu
        side = 0 if nu >= 0 else 1
        i = int(np.floor((nu + 4.0) / 0.1 + 0.5))
        sh = p[3] + p[4] * nu
        a0, na = o.ptr[j], o.ptr[j + 1] - o.ptr[j]
        for a in range(na):
            X[a0 + a] = o.E[a0 + a] - sh
        S[0, side, 1] += 1
        S[1, side, 1] += 1
        if i < 0 or i > 80:
            NI[j] = -1
            S[0, side, 0] += 1
            S[1, side, 0] += 1
            continue
        NI[j] = i
        need = max(preq[0] * o.thr[j], preq[1])
        nb = 0
        for k in range(B.n[c, i]):
            m = B.E[c, i, k] + sh
            if abs(m) > MAX_E + 1:
                continue
            r = 1 if B.rel[c, i, k] and B.prom[c, i, k] >= need and abs(m) <= REQ_E else 0
            TR[j, k] = r
            sl[nb], ub[nb] = k, r
            nb += 1
        z1 = z2 = y1 = y2 = 0  # near-zero and multiplicity, (sure, possible)
        pm = 0.0
        for a in range(na):
            r, e = o.req[a0 + a], abs(X[a0 + a])
            ua[a] = r
            z1 += 1 if r and e <= TAU - BAND_M else 0
            z2 += 1 if e <= TAU + BAND_M else 0
            y1 += 1 if r and e <= LOW - BAND_M else 0
            y2 += 1 if e <= LOW + BAND_M else 0
            if r and e <= LOW and o.prom[a0 + a] > pm:
                pm = o.prom[a0 + a]
                DO[j] = a0 + a
        q1 = q2 = v1 = v2 = 0
        pm = 0.0
        for k in range(nb):
            r, e = ub[k], abs(B.E[c, i, sl[k]])
            q1 += 1 if r and e <= TAU - BAND_M else 0
            q2 += 1 if e <= TAU + BAND_M else 0
            v1 += 1 if r and e <= LOW - BAND_M else 0
            v2 += 1 if e <= LOW + BAND_M else 0
            if r and e <= LOW and B.prom[c, i, sl[k]] > pm:
                pm = B.prom[c, i, sl[k]]
                DT[j] = sl[k]
        TH[j, 0], TH[j, 1] = v1, v2
        # energies
        for a in range(na):
            for k in range(nb):
                d = X[a0 + a] - B.E[c, i, sl[k]]
                C[a, k] = rho(d / (soft * np.sqrt(o.se[a0 + a] ** 2 + B.se[c, i, sl[k]] ** 2 + fl[0] ** 2)))
        t, den = align(C, ua, na, ub, nb, mt)
        if den > 0:
            S[0, side, 0] += t / den
        else:
            S[0, side, 0] += b[0]
            Un[0, side] += 1
        for a in range(na):
            if mt[a] >= 0:
                OM[a0 + a] = sl[mt[a]]
                if rec.shape[0] and ua[a] and ub[mt[a]]:
                    note(rec, nrec, 0, X[a0 + a] - B.E[c, i, sl[mt[a]]], o.se[a0 + a] ** 2 + B.se[c, i, sl[mt[a]]] ** 2)
        # presence: near zero (yes/no) and multiplicity; counts are intervals [sure, possible]
        t, un = 0.0, 0.0
        zo, zt = (1 if z1 > 0 else (0 if z2 == 0 else -1)), (1 if q1 > 0 else (0 if q2 == 0 else -1))
        if zo < 0 or zt < 0:
            t += b[1]
            un += 0.5
        elif zo != zt:
            t += 1.0
        if y1 > v2 or v1 > y2:
            t += 1.0
        elif y1 != y2 or v1 != v2 or y1 == 0:
            t += b[1]
            un += 0.5
        S[1, side, 0] += 0.5 * t
        Un[1, side] += un
    for f in range(2):
        t = un = 0.0
        m = 0
        for s in range(2):
            if S[f, s, 1] > 0:
                t += S[f, s, 0] / S[f, s, 1]
                un += Un[f, s] / S[f, s, 1]
                m += 1
        cost[f], unk[f] = t / m, un / m
    if not full:
        for f in range(2, 6):
            cost[f], unk[f] = b[f], 1.0
        return (w[0] * (cost[0] + lam * unk[0]) + w[1] * (cost[1] + lam * unk[1])) / max(w[0] + w[1], 1e-12)

    # ---------------- dispersion: local slope of one stable branch over five columns, same columns in the template
    A, N, U = np.zeros(2), np.zeros(2), np.zeros(2)
    for q in range(len(o.slopes)):
        r = o.slopes[q]
        jc = o.col[r[2]]
        s = 0 if NU[jc] >= 0 else 1
        N[s] += 1
        if NI[jc] < 0:
            A[s] += 1
            continue
        k = OM[r[2]]
        ok = k >= 0 and B.trk[c, NI[jc], k] >= 0 and B.stab[c, NI[jc], k] == 1
        if ok:
            t = B.trk[c, NI[jc], k]
            nm = y = den = v = 0.0
            for m in range(5):
                nm += NU[o.col[r[m]]] / 5
            last, distinct = -9, 0
            for m in range(5):
                jj = o.col[r[m]]
                if NI[jj] < 0:
                    ok = False
                    break
                k = B.slot[c, t, NI[jj]]
                if k < 0 or not TR[jj, k]:
                    ok = False
                    break
                distinct += 1 if NI[jj] != last else 0
                last = NI[jj]
                x = NU[jj] - nm
                y += x * (X[r[m]] - B.E[c, NI[jj], k])
                v += x * x * (o.se[r[m]] ** 2 + B.se[c, NI[jj], k] ** 2)
                den += x * x
            ok = ok and distinct >= 4
        if ok:
            y, v = y / den, v / den**2
            A[s] += rho(y / (soft * np.sqrt(v + fl[3] ** 2)))
            note(rec, nrec, 3, y, v)
        else:
            A[s] += b[3]
            U[s] += 1
    side_mean(A, N, U, b[3], 3, cost, unk)

    # ---------------- coexistence: separation of neighbouring peaks inside +-20 meV
    A[:], N[:], U[:] = 0, 0, 0
    for q in range(len(o.pairs)):
        x, y = o.pairs[q, 0], o.pairs[q, 1]
        j = o.col[x]
        s = 0 if NU[j] >= 0 else 1
        N[s] += 1
        if NI[j] < 0:
            A[s] += 1
        elif OM[x] >= 0 and OM[y] >= 0:
            i = NI[j]
            d = (X[y] - X[x]) - (B.E[c, i, OM[y]] - B.E[c, i, OM[x]])
            v = o.se[x] ** 2 + o.se[y] ** 2 + B.se[c, i, OM[x]] ** 2 + B.se[c, i, OM[y]] ** 2
            A[s] += rho(d / (soft * np.sqrt(v + fl[4] ** 2)))
            note(rec, nrec, 4, d, v)
        elif TH[j, 1] < 2 or TH[j, 0] >= 2:
            A[s] += 1
        else:
            A[s] += b[4]
            U[s] += 1
    side_mean(A, N, U, b[4], 4, cost, unk)

    # ---------------- branch events
    eo, et = np.zeros((2, 3, NEV, 5)), np.zeros((2, 3, NEV, 5))
    no, nt = np.zeros((2, 3), np.int64), np.zeros((2, 3), np.int64)
    h, u, se, rel, col = np.empty(nj), np.empty(nj), np.empty(nj), np.empty(nj, np.int64), np.empty(nj, np.int64)
    for t in range(len(o.tptr) - 1):
        for s in range(2):
            n = 0
            L = o.tptr[t + 1] - o.tptr[t]
            for m in range(L):
                a = o.tpt[o.tptr[t] + (m if s == 0 else L - 1 - m)]
                nu = NU[o.col[a]]
                if (nu >= 0) == (s == 0):
                    h[n], u[n], se[n], rel[n], col[n] = abs(nu), (X[a] if s == 0 else -X[a]), o.se[a], o.good[a], o.col[a]
                    n += 1
            if n > 1:
                track_events(h, u, se, rel, col, n, eo, no, s)
    for t in range(B.nnz[c]):
        tr = B.nz[c, t]
        for s in range(2):
            n = 0
            for m in range(nj):
                j = m if s == 0 else nj - 1 - m
                if NI[j] < 0 or (NU[j] >= 0) != (s == 0):
                    continue
                k = B.slot[c, tr, NI[j]]
                if k < 0:
                    continue
                e = B.E[c, NI[j], k]
                h[n], u[n], se[n], rel[n], col[n] = abs(NU[j]), (e if s == 0 else -e), B.se[c, NI[j], k], TR[j, k] * B.stab[c, NI[j], k], j
                n += 1
            if n > 1:
                track_events(h, u, se, rel, col, n, et, nt, s)
    CE, va, vb, me = np.empty((NEV, NEV)), np.empty(NEV, np.int64), np.empty(NEV, np.int64), np.empty(NEV, np.int64)
    tc = uc = tw = uw = 0.0  # crossings and windows: fixed 6 units each (2 sides x 3 kinds)
    for s in range(2):
        for kind in range(3):
            n, m = no[s, kind], nt[s, kind]
            key = 4 if kind == 2 else 0
            sort_events(eo[s, kind], n, key)
            sort_events(et[s, kind], m, key)
            pb = b[2] if kind < 2 else b[5]
            for a in range(n):
                va[a] = int(eo[s, kind, a, 2])
            for k in range(m):
                vb[k] = int(et[s, kind, k, 2])
            for a in range(n):
                for k in range(m):
                    x, y = eo[s, kind, a], et[s, kind, k]
                    if kind < 2:
                        CE[a, k] = 9.0 if x[3] != y[3] else rho((x[0] - y[0]) / (soft * np.sqrt(x[1] ** 2 + y[1] ** 2 + fl[1] ** 2)))
                    elif x[3] and y[3]:
                        CE[a, k] = pb  # two lower limits: no discrimination
                    else:
                        d = x[0] - y[0] if not (x[3] or y[3]) else (max(0.0, x[0] - y[0]) if x[3] else max(0.0, y[0] - x[0]))
                        CE[a, k] = rho(d / (soft * np.sqrt(x[1] ** 2 + y[1] ** 2 + fl[5] ** 2)))
            t, den = align(CE, va, n, vb, m, me)
            if kind < 2:
                if den > 0:
                    tc += t / den
                else:
                    tc += pb
                    uc += 1
            elif den > 0:
                tw += t / den
            else:
                tw += pb
                uw += 1
            if rec.shape[0]:
                for a in range(n):
                    if me[a] >= 0 and va[a] and vb[me[a]]:
                        x, y = eo[s, kind, a], et[s, kind, me[a]]
                        if kind < 2 or not (x[3] or y[3]):
                            note(rec, nrec, 1 if kind < 2 else 5, x[0] - y[0], x[1] ** 2 + y[1] ** 2)
            if kind == 0:  # spacing of successive entries
                last = -1
                t, q, nr, mr = 0.0, 0, 0, 0
                for k in range(m):
                    mr += vb[k]
                for a in range(n):
                    if not va[a]:
                        continue
                    nr += 1
                    if last >= 0:
                        q += 1
                        if me[a] >= 0 and me[last] >= 0:
                            x, y = eo[s, 0, a], et[s, 0, me[a]]
                            x_, y_ = eo[s, 0, last], et[s, 0, me[last]]
                            d = (x[0] - x_[0]) - (y[0] - y_[0])
                            v = x[1] ** 2 + y[1] ** 2 + x_[1] ** 2 + y_[1] ** 2
                            t += rho(d / (soft * np.sqrt(v + fl[2] ** 2)))
                            note(rec, nrec, 2, d, v)
                        else:
                            t += 1.0
                    last = a
                if q > 0:
                    tc += t / q
                else:
                    tc += pb
                    uc += 1
    cost[2], unk[2] = tc / 6, uc / 6

    # ---------------- switches of the most prominent peak inside +-20 meV (change of peak, |dE| > 8 meV)
    for s in range(2):
        n = m = 0
        for q in range(nj - 1):
            j = q if s == 0 else nj - 2 - q
            if (NU[j] >= 0) != (s == 0) or (NU[j + 1] >= 0) != (s == 0):
                continue
            j0, j1 = (j, j + 1) if s == 0 else (j + 1, j)
            x = 0.5 * abs(NU[j] + NU[j + 1])
            if DO[j0] >= 0 and DO[j1] >= 0 and n < NEV:
                d = X[DO[j1]] - X[DO[j0]]
                if abs(d) > JUMP and o.trk[DO[j0]] != o.trk[DO[j1]]:
                    eo[s, 0, n, 0], eo[s, 0, n, 1], va[n] = x, (d if s == 0 else -d), 1
                    n += 1
            if DT[j0] >= 0 and DT[j1] >= 0 and m < NEV:
                d = B.E[c, NI[j1], DT[j1]] - B.E[c, NI[j0], DT[j0]]
                if abs(d) > JUMP and B.trk[c, NI[j1], DT[j1]] != B.trk[c, NI[j0], DT[j0]]:
                    et[s, 0, m, 0], et[s, 0, m, 1], vb[m] = x, (d if s == 0 else -d), 1
                    m += 1
        for a in range(n):
            for k in range(m):
                CE[a, k] = rho((eo[s, 0, a, 0] - et[s, 0, k, 0]) / (soft * np.sqrt(fl[1] ** 2 + 0.05**2)))
        t, den = align(CE, va, n, vb, m, me)
        if den == 0:
            tw += 2 * b[5]
            uw += 2
            continue
        tw += t / den
        t, q = 0.0, 0
        for a in range(n):
            if me[a] >= 0:
                d = eo[s, 0, a, 1] - et[s, 0, me[a], 1]
                t += rho(d / (soft * fl[6]))
                note(rec, nrec, 6, d, 0.0)
                q += 1
        if q:
            tw += t / q
        else:
            tw += b[5]
            uw += 1
    cost[5], unk[5] = tw / 6, uw / 6
    D = 0.0
    for f in range(6):
        D += w[f] * (cost[f] + lam * unk[f])
    return D


@njit(cache=True)
def side_mean(A, N, U, b, f, cost, unk):
    t = u = 0.0
    m = 0
    for s in range(2):
        if N[s] > 0:
            t += A[s] / N[s]
            u += U[s] / N[s]
            m += 1
    cost[f], unk[f] = (t / m, u / m) if m else (b, 1.0)


@njit(cache=True)
def coarse_scan(o, B, grid, fl, b, w, lam, soft, preq):
    """Energy + presence cost of every template at every gate hypothesis."""
    out = np.empty((B.E.shape[0], len(grid)))
    cost, unk, rec, nrec = np.empty(6), np.empty(6), np.empty((0, 3)), np.zeros(1, np.int64)
    for c in range(out.shape[0]):
        for g in range(len(grid)):
            out[c, g] = evaluate(o, B, c, grid[g], fl, b, w, lam, soft, preq, False, cost, unk, rec, nrec)
    return out


@njit(cache=True)
def refine(o, B, c, p0, step0, lim, free, fl, b, w, lam, softs, preq, cost, unk):
    """Bounded pattern search over the free parameters. One halving per entry of softs; the last ones are 1 (the actual loss)."""
    p, step = p0.copy(), step0.copy()
    rec, nrec = np.empty((0, 3)), np.zeros(1, np.int64)
    best = 0.0
    n = 0
    for it in range(len(softs)):
        best = evaluate(o, B, c, p, fl, b, w, lam, softs[it], preq, True, cost, unk, rec, nrec)
        improved = True
        while improved and n < 4000:
            improved = False
            for k in range(5):
                if not free[k]:
                    continue
                for sg in (1.0, -1.0):
                    q = p.copy()
                    q[k] = min(max(q[k] + sg * step[k], -lim[k]), lim[k])
                    if q[k] == p[k]:
                        continue
                    v = evaluate(o, B, c, q, fl, b, w, lam, softs[it], preq, True, cost, unk, rec, nrec)
                    n += 1
                    if v < best - 1e-9:
                        best, p, improved = v, q, True
        step *= 0.5
    best = evaluate(o, B, c, p, fl, b, w, lam, 1.0, preq, True, cost, unk, rec, nrec)
    return best, p, n


def residuals(o, B, c, p, model, soft=3.0):
    """Matched residuals (kind, difference, local variance) of one candidate at p."""
    rec, nrec = np.empty((4000, 3)), np.zeros(1, np.int64)
    evaluate(o, B, c, p, model["floors"], model["b"], model["w"], 0.0, soft, np.asarray(model["preq"], float), True, np.empty(6), np.empty(6), rec, nrec)
    return rec[: nrec[0]]
