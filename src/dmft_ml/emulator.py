"""Emulator of the DMFT theory cascades: a cascade A(w, nu) at any (theta, eps, w0/w1) in milliseconds.

Every method writes a prediction as an (affine) weighted combination of the training cascades,
``y(x) = sum_i a_i(x) y_i``. They differ in the weights ``a`` and in *what is averaged*:

* pixel-wise (``combine="pixel"``): average Af(nu, w) values. Peaks that moved between nodes are doubled and blurred.
* quantile-wise (``combine="quantile"``, 1D Wasserstein / displacement interpolation): for every filling nu, Af(w) is a
  positive density of nearly constant mass (~4; Ac ~8). Averaging the *quantile functions* Q(p) = F^-1(p) instead of the
  densities slides peaks smoothly in energy instead of fading one out and another in.

Weights: ``nearest``, ``linear`` (Delaunay barycentric weights in parameter space, affine extrapolation outside the
hull) and ``gp`` (kernel ridge with constant + linear + anisotropic RBF kernel; hyper-parameters by closed-form LOO).

Only nu >= 0 is stored: Af(-nu, w) = Af(nu, -w) holds exactly for the solver output (same for Ac), see ``mirror``.
Checkpoints go to data/emulator/ (gitignored).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

import dmft_ml  # noqa: F401  (must come before cascade_hunters)

NU_STEP = 0.1
NU_GRID = np.round(np.arange(0, 4.0001, NU_STEP), 1)  # 41 fillings, nu >= 0
P_SCALE = np.array([0.02, 1.0, 0.1])  # one grid step per unit: (theta, eps, w0/w1)
NQ = 2048  # quantile levels
CKPT_DIR = Path(__file__).resolve().parents[2] / "data" / "emulator"


@dataclass
class EmulatedCascade:
    """Same fields as cascade_hunters TheoryCascade (w, nu, Af, Ac) plus mu and the query parameters."""

    w: np.ndarray
    nu: np.ndarray
    Af: np.ndarray
    Ac: np.ndarray
    mu: np.ndarray | None = None
    params: tuple | None = None
    info: dict | None = None


def mirror(w, nu, Af, Ac, mu=None):
    """nu >= 0 arrays -> symmetric nu range (-nu_max..nu_max) using Af(-nu, w) = Af(nu, -w)."""
    nu_full = np.concatenate([-nu[:0:-1], nu])
    Af_f = np.concatenate([Af[:0:-1, ::-1], Af])
    Ac_f = np.concatenate([Ac[:0:-1, ::-1], Ac])
    mu_f = None if mu is None else np.concatenate([-mu[:0:-1], mu])
    return nu_full, Af_f, Ac_f, mu_f


# --------------------------------------------------------------------------------------------- data
@dataclass
class Bank:
    names: list
    params: np.ndarray  # (n, 3)
    w: np.ndarray
    Af: (
        np.ndarray
    )  # (n, 41, W) float32, nu on NU_GRID (gaps interpolated, beyond nu_max edge-filled)
    Ac: np.ndarray
    mu: np.ndarray  # (n, 41)
    valid: np.ndarray  # (n, 41) bool: the solver actually has this nu

    def subset(self, keep):
        k = np.asarray(keep)
        return Bank(
            [self.names[i] for i in k],
            self.params[k],
            self.w,
            self.Af[k],
            self.Ac[k],
            self.mu[k],
            self.valid[k],
        )


def _to_grid(nu, arr):
    """Linearly interpolate rows (nodes nu >= 0) onto NU_GRID (edge fill beyond nu_max); also flag the true nodes."""
    nu = np.round(np.asarray(nu, float), 6)
    sel = nu >= -1e-9
    nu, arr = nu[sel], arr[sel]
    order = np.argsort(nu)
    nu, arr = nu[order], arr[order]
    flat = arr.reshape(len(nu), -1)
    pos = np.interp(NU_GRID, nu, np.arange(len(nu)))
    lo = np.clip(np.floor(pos).astype(int), 0, len(nu) - 2)
    f = (pos - lo)[:, None]
    out = (flat[lo] * (1 - f) + flat[lo + 1] * f).reshape((len(NU_GRID),) + arr.shape[1:])
    valid = np.array([np.any(np.abs(nu - g) < 1e-3) for g in NU_GRID])
    return out, valid


def _bank_row(th):
    Af, valid = _to_grid(th.nu, th.Af)
    Ac, _ = _to_grid(th.nu, th.Ac)
    mu_nu = th.nu[th.nu >= -1e-9]
    if "mu" in th.meta:
        mu, _ = _to_grid(mu_nu, np.asarray(th.meta["mu"], float)[: len(mu_nu)])
    else:  # solver runs outside the grid do not store mu
        mu = np.full(len(NU_GRID), np.nan)
    return Af.astype(np.float32), Ac.astype(np.float32), mu, valid


def load_bank(extra_dirs=()):
    """Load the 86 grid cascades (``extra_dirs``: additional solver run directories)."""
    import cascade_hunters as ch
    from cascade_hunters.forward import TheoryCascade

    names, params, Afs, Acs, mus, valids = [], [], [], [], [], []
    w = None
    for r in ch.theory_index():
        th = ch.load_theory(r["name"])
        w = th.w
        Af, Ac, mu, valid = _bank_row(th)
        names.append(r["name"])
        params.append([r["theta"], r["eps"], r["w0w1"]])
        Afs.append(Af), Acs.append(Ac), mus.append(mu), valids.append(valid)
    for d in extra_dirs:
        th = TheoryCascade.load(str(d))
        p = (
            th.meta.get("params", {}).get("point")
            if isinstance(th.meta.get("params"), dict)
            else None
        )
        if p is None:
            p = _read_point(d)
        Af, Ac, mu, valid = _bank_row(th)
        names.append(Path(d).name)
        params.append([p["theta"], p["eps"], p["w0w1"]])
        Afs.append(Af), Acs.append(Ac), mus.append(mu), valids.append(valid)
    return Bank(
        names,
        np.array(params, float),
        w,
        np.array(Afs),
        np.array(Acs),
        np.array(mus),
        np.array(valids),
    )


def _read_point(d):
    import json

    pj = json.loads(Path(str(d) + ".params.json").read_text())
    return pj.get("point", pj)


# --------------------------------------------------------------------------------------------- weights
def _barycentric(tri: Delaunay, x):
    """Barycentric weights of x in the simplex of ``tri`` that fits best (largest min coordinate => affine extrapolation)."""
    s = tri.find_simplex(x)
    if s < 0:
        T = tri.transform[:, :3, :]
        r = tri.transform[:, 3, :]
        b = np.einsum("sij,sj->si", T, x[None, :] - r)
        bb = np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1)
        m = np.where(np.isfinite(bb).all(1), bb.min(1), -np.inf)
        s = int(np.argmax(m))
        w = bb[s]
    else:
        T = tri.transform[s]
        b = T[:3] @ (x - T[3])
        w = np.append(b, 1 - b.sum())
    return tri.simplices[s], w


def _barycentric_fade(tri: Delaunay, x, fade=0.5):
    """(vertex indices, barycentric weights, factor) of x in any dimension. Inside the hull the factor is 1. Outside,
    the best-fitting simplex is used and the factor falls linearly to 0 when its most negative coordinate reaches
    -``fade``, so a term multiplied by it vanishes away from the hull instead of extrapolating."""
    d = tri.points.shape[1]
    s = int(tri.find_simplex(x))
    if s >= 0:
        T = tri.transform[s]
        b = T[:d] @ (x - T[d])
        return tri.simplices[s], np.append(b, 1 - b.sum()), 1.0
    T = tri.transform[:, :d, :]
    r = tri.transform[:, d, :]
    b = np.einsum("sij,sj->si", T, x[None, :] - r)
    bb = np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1)
    m = np.where(np.isfinite(bb).all(1), bb.min(1), -np.inf)
    s = int(np.argmax(m))
    return tri.simplices[s], bb[s], float(np.clip(1.0 + m[s] / fade, 0.0, 1.0))


def exact_weights(a_s, A_s, tri, z, fade=0.5):
    """Hybrid weights a = a_s + f b (I - A_s): smooth GP weights ``a_s`` plus the node residuals interpolated linearly
    (Delaunay weights b at ``z``; row i of ``A_s`` = GP weights at node i). Exact at every node; f fades the residual
    term to zero outside the convex hull of the nodes."""
    idx, b, f = _barycentric_fade(tri, z, fade)
    a = a_s.copy()
    if f > 0.0:
        a[idx] += f * b
        a -= f * (b @ A_s[idx])
    return a


def _kernel(A, B, hp):
    ls = np.array(hp["ls"])
    d = (A[:, None, :] - B[None, :, :]) / ls
    return hp["c"] + hp["lin"] * (A @ B.T) + hp["amp"] * np.exp(-0.5 * (d**2).sum(-1))


class Emulator:
    """Emulator of the theory cascades.

    method: 'nearest' | 'linear' | 'gp'      (weights over training cascades)
    combine: 'pixel' | 'quantile'            (what is averaged)
    """

    def __init__(
        self,
        method="gp",
        combine="quantile",
        hp=None,
        inv_eps=False,
        bank=None,
        alpha=0.0,
        exact=False,
    ):
        # exact (method 'gp' only): add the node residuals, interpolated linearly, so that every training cascade is
        # reproduced exactly ("hybrid"). The plain GP smooths even at the nodes.
        self.exact = exact
        self.alpha = alpha  # energy-axis rescaling exponent: model in u = w * (eps/8)**alpha
        self.method, self.combine, self.inv_eps = method, combine, inv_eps
        self.hp = hp
        self.bank = bank
        self.train = None

    # ----------------------------------------------------------------------------------- fit
    def _z(self, p):
        """Parameters -> model coordinates (one grid step ~ one unit; optionally 1/eps)."""
        p = np.atleast_2d(np.asarray(p, float))
        z = p / P_SCALE
        if self.inv_eps:
            z[:, 1] = 40.0 / p[:, 1]  # 1/eps, scaled so that eps 4..10 spans 10..4
        return z

    def fit(self, exclude=None, bank=None):
        """Train on the bank minus the cascades named in ``exclude``."""
        if bank is not None:
            self.bank = bank
        if self.bank is None:
            self.bank = load_bank()
        exclude = set(exclude or ())
        keep = [i for i, n in enumerate(self.bank.names) if n not in exclude]
        self.train = self.bank.subset(keep)
        if self.alpha:
            self._to_scaled()
        self.Z = self._z(self.train.params)
        self._tri = None
        if self.method == "linear":
            self._tri = Delaunay(self.Z, qhull_options="QJ")
        if self.combine == "quantile":
            self._build_quantiles()
        if self.method == "gp":
            if self.hp is None:
                self.hp = dict(DEFAULT_HP)
            K0 = _kernel(self.Z, self.Z, self.hp)
            self._Kinv = np.linalg.inv(K0 + self.hp["lam"] * np.eye(len(self.Z)))
            if self.exact:
                self._As = K0 @ self._Kinv  # row i: GP weights at node i
                self._tri = Delaunay(self.Z, qhull_options="QJ")
        return self

    def _scale(self, eps):
        return (eps / 8.0) ** self.alpha

    def _resample(self, arr, factor):
        """B(w) = factor * A(w * factor) on the same grid (mass preserving); arr (..., W)."""
        w = self.train.w
        flat = arr.reshape(-1, arr.shape[-1]).astype(float)
        out = np.empty_like(flat)
        for k in range(len(flat)):
            out[k] = np.interp(w * factor, w, flat[k], left=0.0, right=0.0) * factor
        return out.reshape(arr.shape)

    def _to_scaled(self):
        tr = self.train
        Af, Ac = tr.Af.copy(), tr.Ac.copy()
        for i, p in enumerate(tr.params):
            f = 1.0 / self._scale(p[1])  # A'(u) = A(u / s) / s
            Af[i], Ac[i] = self._resample(tr.Af[i], f), self._resample(tr.Ac[i], f)
        self.train = Bank(
            tr.names, tr.params, tr.w, Af.astype(np.float32), Ac.astype(np.float32), tr.mu, tr.valid
        )

    def _build_quantiles(self):
        tr = self.train
        w = tr.w
        dw = w[1] - w[0]
        edges = np.concatenate([w - dw / 2, [w[-1] + dw / 2]])
        p = (np.arange(NQ) + 0.5) / NQ
        self._p = p
        self._edges = edges
        n = len(tr.names)
        self._Q = {}
        self._mass = {}
        for key, arr in (("Af", tr.Af), ("Ac", tr.Ac)):
            Q = np.empty((n, len(NU_GRID), NQ), np.float32)
            mass = np.empty((n, len(NU_GRID)))
            for i in range(n):
                dens = np.clip(arr[i].astype(float), 0, None) + 1e-12
                m = dens.sum(1) * dw
                F = (
                    np.concatenate([np.zeros((len(NU_GRID), 1)), np.cumsum(dens, 1) * dw], 1)
                    / m[:, None]
                )
                F += np.linspace(0, 1e-9, F.shape[1])[None, :]  # strictly increasing
                for j in range(len(NU_GRID)):
                    Q[i, j] = np.interp(p, F[j], edges)
                mass[i] = m
            self._Q[key], self._mass[key] = Q, mass

    # ----------------------------------------------------------------------------------- weights
    def weights(self, theta, eps, w0w1):
        """(indices into the training set, weights) of the prediction at x."""
        x = np.array([theta, eps, w0w1], float)
        z = self._z(x)[0]
        n = len(self.Z)
        if self.method == "nearest":
            d = ((self.Z - z) ** 2).sum(1)
            return np.array([int(np.argmin(d))]), np.array([1.0])
        if self.method == "linear":
            idx, w = _barycentric(self._tri, z)
            return idx, w
        if self.method == "gp":
            k = _kernel(z[None, :], self.Z, self.hp)[0]
            a = self._Kinv @ k
            if getattr(self, "exact", False):
                a = exact_weights(a, self._As, self._tri, z)
            return np.arange(n), a
        raise ValueError(self.method)

    # ----------------------------------------------------------------------------------- predict
    def predict(self, theta, eps, w0w1, full_nu=False, w_window=None):
        """Emulated cascade at (theta, eps, w0w1). ``full_nu``: return -nu_max..nu_max like TheoryCascade."""
        idx, a = self.weights(theta, eps, w0w1)
        tr = self.train
        if self.combine == "pixel":
            Af = np.tensordot(a, tr.Af[idx].astype(float), 1)
            Ac = np.tensordot(a, tr.Ac[idx].astype(float), 1)
            Af, Ac = np.clip(Af, 0, None), np.clip(Ac, 0, None)
        else:
            Af = self._combine_q("Af", idx, a)
            Ac = self._combine_q("Ac", idx, a)
        mu = np.tensordot(a, tr.mu[idx], 1)
        if self.alpha:  # back to physical energies: A(w) = A'(w * s) * s
            f = self._scale(eps)
            Af, Ac = self._resample(Af, f), self._resample(Ac, f)
        w, nu = tr.w, NU_GRID
        if w_window is not None:
            s = np.abs(w) <= w_window
            w, Af, Ac = w[s], Af[:, s], Ac[:, s]
        if full_nu:
            nu, Af, Ac, mu = mirror(w, nu, Af, Ac, mu)
        return EmulatedCascade(w, nu, Af, Ac, mu, (theta, eps, w0w1), {"idx": idx, "weights": a})

    def _combine_q(self, key, idx, a):
        a = np.asarray(a, float)
        s = a.sum()
        a = a / s if abs(s) > 1e-9 else a
        Q = np.tensordot(a, self._Q[key][idx].astype(float), 1)  # (nu, NQ)
        mass = float(np.dot(a, self._mass[key][idx].mean(1)))
        mass_nu = np.tensordot(a, self._mass[key][idx], 1)
        Q = np.maximum.accumulate(Q, axis=1) + np.linspace(0, 1e-6, Q.shape[1])[None, :]
        p = self._p
        edges = self._edges
        out = np.empty((Q.shape[0], len(self.train.w)))
        for j in range(Q.shape[0]):
            F = np.interp(edges, Q[j], p, left=0.0, right=1.0)
            out[j] = np.diff(F) / (edges[1] - edges[0]) * mass_nu[j]
        del mass
        return np.clip(out, 0, None)

    # ----------------------------------------------------------------------------------- io
    def save(self, path=None):
        path = Path(path or CKPT_DIR / f"emulator_{self.method}_{self.combine}.pkl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=4)
        return path

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class AutoEmulator:
    """Interpolation model (alpha = 0) inside the eps range of the grid, energy-rescaled model (alpha = 0.5) outside.

    The two predictions are cross-faded linearly over 2 eps units beyond the grid edge (eps 10 -> 12 and 4 -> 2), so the
    output is continuous in eps. alpha = 0.5 was chosen on a proxy (hold out all eps = 10 nodes, train on eps <= 9),
    not on the eps = 12 / 15 runs; the runs confirm it (see scripts/eval_emulator.py).
    """

    def __init__(self, alpha_out=0.5, fade=2.0, **kw):
        self.inner = Emulator(alpha=0.0, **kw)
        self.outer = Emulator(alpha=alpha_out, **{**kw, "exact": False})
        self.fade = fade

    def fit(self, exclude=None, bank=None):
        self.inner.fit(exclude=exclude, bank=bank)
        self.outer.fit(exclude=exclude, bank=self.inner.bank)
        eps = self.inner.train.params[:, 1]
        self.eps_range = (float(eps.min()), float(eps.max()))
        return self

    def predict(self, theta, eps, w0w1, **kw):
        lo, hi = self.eps_range
        beta = float(np.clip(max(eps - hi, lo - eps) / self.fade, 0.0, 1.0))
        c = self.inner.predict(theta, eps, w0w1, **kw)
        if beta == 0.0:
            return c
        o = self.outer.predict(theta, eps, w0w1, **kw)
        if beta < 1.0:
            o.Af = (1 - beta) * c.Af + beta * o.Af
            o.Ac = (1 - beta) * c.Ac + beta * o.Ac
        o.info = {**(o.info or {}), "beta": beta}
        return o

    save = Emulator.save

    @staticmethod
    def load(path):
        return Emulator.load(path)


# Hyper-parameters (grid-step units): random search on leave-one-out nodes with index % 3 == 0 of the sorted theory index,
# scored on the matcher-view relative L2 error; the other nodes (index % 3 != 0) are the honest check.
DEFAULT_HP = {"c": 1.0, "lin": 0.03, "amp": 1.0, "ls": [2.0, 4.0, 1.0], "lam": 3e-3}


# --------------------------------------------------------------------------------------------- metrics
def _broaden_view(Af, Ac, w, r_cf=0.15, emax=60.0):
    """Matcher view (calib_match.Config defaults): broadened Af + r_cf*Ac, smoothed, |E| <= emax, column-normalised."""
    from cascade_hunters._pseudoexp import broaden
    from scipy.ndimage import gaussian_filter1d

    dw = float(w[1] - w[0])
    sel90 = np.abs(w) <= 90
    L = broaden(np.asarray(Af, float) + r_cf * np.asarray(Ac, float), w, 2.5, 1.25, 1.0)[:, sel90]
    L = gaussian_filter1d(L, 1.5 / dw, axis=1, mode="nearest")
    sel = np.abs(w[sel90]) <= emax
    return _colnorm(L[:, sel])


def _colnorm(M):
    return M / (M.mean(1, keepdims=True) + 1e-12)


def compare_maps(P, T):
    """Pearson correlation (whole map) and relative L2 error ||P-T|| / ||T-1|| of two column-normalised maps (nu, E)."""
    pc, tc = P - P.mean(), T - T.mean()
    r = float((pc * tc).sum() / (np.linalg.norm(pc) * np.linalg.norm(tc) + 1e-12))
    rel = float(np.linalg.norm(P - T) / (np.linalg.norm(T - 1.0) + 1e-12))
    return r, rel


def score_pair(pred, true_Af, true_Ac, w, rows, emax=60.0):
    """Metrics of an emulated cascade against the truth on nu rows ``rows`` (indices into NU_GRID).

    Returns dict(r_view, l2_view, r_af, l2_af): matcher view (broadened Af + 0.15 Ac) and unbroadened Af, |E| <= emax.
    """
    Pv = _broaden_view(pred.Af[rows], pred.Ac[rows], w)
    Tv = _broaden_view(true_Af[rows], true_Ac[rows], w)
    sel = np.abs(w) <= emax
    Pa = _colnorm(np.asarray(pred.Af[rows], float)[:, sel])
    Ta = _colnorm(np.asarray(true_Af[rows], float)[:, sel])
    rv, lv = compare_maps(Pv, Tv)
    ra, la = compare_maps(Pa, Ta)
    return {"r_view": rv, "l2_view": lv, "r_af": ra, "l2_af": la}
