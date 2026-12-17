"""Calibration-aware matcher: fit gate map + bias offset per grid candidate, rank candidates by the fitted match.

Interface:

    m = CalibMatcher()
    out = m.predict(didv, bias, gate)   # dict(theta, eps, w0w1, *_sigma, cascade, nuisance, score)

Dev answers are never used here; hyper-parameters are tuned on the simulated set (scripts/make_sim_set.py).
"""

import time
from dataclasses import dataclass, field

import cascade_hunters as ch
import numpy as np
from cascade_hunters._pseudoexp import broaden
from numba import njit
from scipy.ndimage import gaussian_filter1d

import dmft_ml  # noqa: F401  (must come before data access)

EMAX = 60.0
DV0 = 9.5
SMOOTH = 1.5  # meV, as in the baseline
# nuisance vector: V_cnp [V], relative lever-arm error, c_nl [V], dE0 [meV], gamma [meV/nu]
NAMES = ("V_cnp", "dV_rel", "c_nl", "dE0", "gamma")
RANGE = np.array([1.3, 0.08, 0.13, 1.3, 1.3])  # hard-level extremes (spec)
PRIOR_SCALE = np.array([0.5, 0.03, 0.05, 0.5, 0.5]) * 2.0  # 2x level-1 magnitudes (hard level)


def nuisance_off():
    return np.zeros(5)


@njit(cache=True, fastmath=True)
def _render(B, nu_min, nu_step, w0, dw, gate, V, p, rownorm, out):
    """Render columns of the broadened candidate B(nu_idx, w) onto (V, gate) with nuisances p; column-normalised."""
    nnu, nw = B.shape
    nb, ng = out.shape
    dV = DV0 * (1.0 + p[1])
    a = p[2]
    for j in range(ng):
        c = p[0] - gate[j]
        if abs(a) < 1e-9:
            nu = -c / dV
        else:
            nu = (-dV + np.sqrt(max(dV * dV - 4 * a * c, 0.0))) / (2 * a)
        i = int(np.floor((nu - nu_min) / nu_step + 0.5))
        i = min(max(i, 0), nnu - 1)
        s = 0.0
        for b in range(nb):
            E = V[b] - p[3] - p[4] * nu
            x = (E - w0) / dw
            k = int(np.floor(x))
            if k < 0:
                v = B[i, 0]
            elif k >= nw - 1:
                v = B[i, nw - 1]
            else:
                f = x - k
                v = B[i, k] * (1 - f) + B[i, k + 1] * f
            out[b, j] = v
            s += v
        s = s / nb + 1e-12
        for b in range(nb):
            out[b, j] /= s
    if rownorm:
        for b in range(nb):
            s = 0.0
            for j in range(ng):
                s += out[b, j]
            s = s / ng + 1e-12
            for j in range(ng):
                out[b, j] /= s


@njit(cache=True, fastmath=True)
def _corr(B, nu_min, nu_step, w0, dw, gate, V, p, rownorm, Xc, xn, buf):
    _render(B, nu_min, nu_step, w0, dw, gate, V, p, rownorm, buf)
    nb, ng = buf.shape
    m = 0.0
    for b in range(nb):
        for j in range(ng):
            m += buf[b, j]
    m /= nb * ng
    sxy = 0.0
    syy = 0.0
    for b in range(nb):
        for j in range(ng):
            y = buf[b, j] - m
            sxy += Xc[b, j] * y
            syy += y * y
    return sxy / (xn * np.sqrt(syy) + 1e-12)


@dataclass
class Config:
    T_exp: float = 2.5
    V_mod: float = 1.25
    sigma_E: float = 1.0
    r_cf: tuple = (0.15,)
    rownorm: bool = False
    temperature: float = 0.02  # posterior temperature on the (penalised) correlation
    prior_weight: float = 0.0
    coarse_vcnp: tuple = tuple(np.linspace(-1.2, 1.2, 7))
    coarse_dv: tuple = (-0.06, -0.03, 0.0, 0.03, 0.06)
    coarse_cnl: tuple = (-0.1, -0.05, 0.0, 0.05, 0.1)
    coarse_de0: tuple = (0.0,)  # bias offset values in the coarse grid (meV)
    ranges: tuple = tuple(RANGE)  # |p_k| limit of the refinement is 1.2 x this
    refine_step: tuple = (0.3, 0.02, 0.03, 0.4, 0.4)
    n_refine: int = 12
    stride: int = 2  # bias subsampling in the coarse stage
    mode: str = "marginal"  # 'map' | 'marginal' | 'mean'
    floors: tuple = (0.005, 0.3, 0.02)
    extra: dict = field(default_factory=dict)


class CalibMatcher:
    def __init__(self, config=None, names=None):
        self.cfg = config or Config()
        self.index = [r for r in ch.theory_index() if names is None or r["name"] in names]
        self.bank = []  # per candidate: list over variants of (B, nu_min, nu_step, w0, dw)
        self._build()

    # ------------------------------------------------------------------ bank
    def _build(self):
        c = self.cfg
        for r in self.index:
            th = ch.load_theory(r["name"])
            # uniform 0.1 grid on -4..4; nearest theory node (as in the generator), edges clamp
            nug = np.round(np.arange(-4, 4.0001, 0.1), 3)
            near = np.abs(nug[:, None] - th.nu[None, :]).argmin(1)
            sel = np.abs(th.w) <= 90
            w = th.w[sel]
            dw = float(w[1] - w[0])
            variants = []
            for rc in c.r_cf:
                L = th.Af + rc * th.Ac
                Lb = broaden(L, th.w, c.T_exp, c.V_mod, c.sigma_E)[:, sel][near]
                Lb = gaussian_filter1d(Lb, SMOOTH / dw, axis=1, mode="nearest")
                variants.append((np.ascontiguousarray(Lb), -4.0, 0.1, float(w[0]), dw))
            self.bank.append(variants)

    # ------------------------------------------------------------------ data prep
    def prep_obs(self, didv, bias, gate):
        bias = np.asarray(bias, float)
        dbias = bias[1] - bias[0]
        M = np.clip(np.asarray(didv, float), 0, None)
        M = gaussian_filter1d(M, SMOOTH / dbias, axis=0, mode="nearest")
        sel = np.abs(bias) <= EMAX
        M = M[sel]
        M = M / (M.mean(0, keepdims=True) + 1e-12)
        if self.cfg.rownorm:
            M = M / (M.mean(1, keepdims=True) + 1e-12)
        return bias[sel], np.asarray(gate, float), M

    # ------------------------------------------------------------------ fitting
    def _score(self, cand, var, p, V, gate, Xc, xn, buf):
        B, nu_min, nu_step, w0, dw = self.bank[cand][var]
        s = _corr(B, nu_min, nu_step, w0, dw, gate, V, p, self.cfg.rownorm, Xc, xn, buf)
        if self.cfg.prior_weight:
            s -= self.cfg.prior_weight * float(np.sum((p / PRIOR_SCALE) ** 2))
        return s

    def _refine(self, cand, var, p0, V, gate, Xc, xn, buf, iters=6):
        p = p0.copy()
        best = self._score(cand, var, p, V, gate, Xc, xn, buf)
        step = np.array(self.cfg.refine_step, float)
        lim = 1.2 * np.array(self.cfg.ranges, float)
        for _ in range(iters):
            improved = True
            while improved:
                improved = False
                for k in range(5):
                    for sgn in (+1, -1):
                        q = p.copy()
                        q[k] = np.clip(q[k] + sgn * step[k], -lim[k], lim[k])
                        s = self._score(cand, var, q, V, gate, Xc, xn, buf)
                        if s > best + 1e-9:
                            best, p, improved = s, q, True
            step *= 0.5
        return best, p

    def fit_all(self, didv, bias, gate):
        c = self.cfg
        Vs, gate, X = self.prep_obs(didv, bias, gate)
        Xc = np.ascontiguousarray(X - X.mean())
        xn = float(np.linalg.norm(Xc))
        buf = np.empty(X.shape)
        # coarse: strided bias
        st = c.stride
        Vc = np.ascontiguousarray(Vs[::st])
        Xs = np.ascontiguousarray(X[::st])
        Xsc = np.ascontiguousarray(Xs - Xs.mean())
        xsn = float(np.linalg.norm(Xsc))
        bufs = np.empty(Xs.shape)
        grid = np.array(
            [
                [a, b, d, e, 0.0]
                for a in c.coarse_vcnp
                for b in c.coarse_dv
                for d in c.coarse_cnl
                for e in c.coarse_de0
            ]
        )
        ncand = len(self.bank)
        coarse = np.full((ncand, len(self.bank[0])), -np.inf)
        arg = np.zeros((ncand, len(self.bank[0])), int)
        for i in range(ncand):
            for v in range(len(self.bank[i])):
                sc = [self._score(i, v, p, Vc, gate, Xsc, xsn, bufs) for p in grid]
                k = int(np.argmax(sc))
                coarse[i, v], arg[i, v] = sc[k], k
        best_c = coarse.max(1)
        order = np.argsort(-best_c)[: c.n_refine]
        res = {}
        for i in order:
            v = int(np.argmax(coarse[i]))
            s, p = self._refine(i, v, grid[arg[i, v]], Vs, gate, Xc, xn, buf)
            res[int(i)] = (s, p, v)
        return res, best_c

    # ------------------------------------------------------------------ prediction
    def predict(self, didv, bias, gate):
        res, _ = self.fit_all(didv, bias, gate)
        c = self.cfg
        ids = np.array(list(res))
        sc = np.array([res[i][0] for i in ids])
        w = np.exp((sc - sc.max()) / c.temperature)
        w /= w.sum()
        rows = [self.index[i] for i in ids]
        th = np.array([r["theta"] for r in rows])
        ep = np.array([r["eps"] for r in rows])
        ww = np.array([r["w0w1"] for r in rows])
        best = int(np.argmax(sc))

        def marg(vals):
            u = np.unique(vals)
            return u, np.array([w[vals == x].sum() for x in u])

        def stats(vals):
            mean = float((w * vals).sum())
            sd = float(np.sqrt((w * (vals - mean) ** 2).sum()))
            u, m = marg(vals)
            return mean, sd, float(u[np.argmax(m)])

        tm, ts, tmap = stats(th)
        em, es, emap = stats(ep)
        _, wmap_arr = marg(ww)
        wmap = float(marg(ww)[0][np.argmax(wmap_arr)])
        if c.mode == "map":
            theta, eps, w0w1 = th[best], ep[best], ww[best]
        elif c.mode == "marginal":
            theta, eps, w0w1 = tmap, emap, wmap
        else:
            theta, eps, w0w1 = tm, em, wmap
        # sigma: posterior spread, floored
        w_other = float(np.clip(1.0 - marg(ww)[1].max(), 0.0, 1.0))
        return {
            "theta": float(theta),
            "eps": float(eps),
            "w0w1": float(w0w1),
            "theta_sigma": max(ts, c.floors[0]),
            "eps_sigma": max(es, c.floors[1]),
            "w0w1_sigma": max(float(np.sqrt(w_other * (1 - w_other))) * 0.2, c.floors[2]),
            "cascade": rows[best]["name"],
            "nuisance": dict(zip(NAMES, map(float, res[ids[best]][1]), strict=True)),
            "score": float(sc[best]),
        }

    def timed(self, *a):
        t = time.time()
        o = self.predict(*a)
        o["time"] = time.time() - t
        return o
