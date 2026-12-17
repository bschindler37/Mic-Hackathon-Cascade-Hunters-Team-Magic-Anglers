"""Full-spectrum emulator of the NCA cascades on the organisers' parameter grid, and free fits of measured maps to it.

Training data: the 344 NCA cascades of ``task3/nca_344/``: the 86 nodes of the IPT grid (theta, eps, w0/w1), each at
heterostrain 0, 0.1, 0.2 and 0.4 %.

    bank = load_npz_bank()                        # (344, 81 fillings, W energies) for Af and Ac
    em = NcaGridEmulator(bank).fit()
    c = em.predict(1.05, 7.3, 0.8, strain=0.1)    # EmulatedCascade, nu = -4..4 in steps of 0.1
    m = NcaMatcher(bank)                          # calibration-aware matcher (gate map, bias offset) on the same bank
    out = m.fit_free(em, didv, bias, gate_eff)    # theta, eps, w0/w1, strain all free

The emulator is the exact-on-grid hybrid of ``dmft_ml.emulator`` (GP mean plus linearly interpolated node residuals,
``combine="pixel"``), with strain as a fourth coordinate and the full filling range (strained cascades are not particle-hole symmetric).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

import dmft_ml  # noqa: F401  (must come before cascade_hunters)
from dmft_ml.calib_emu import EmuMatcher
from dmft_ml.calib_match import NAMES, Config
from dmft_ml.emulator import EmulatedCascade, _kernel, exact_weights

NU_FULL = np.round(np.arange(-4, 4.0001, 0.1), 1)  # 81 fillings
PARAMS = ("theta", "eps", "w0w1", "strain")
P_SCALE = np.array([0.02, 1.0, 0.1, 0.15])  # one grid step per unit
BOUNDS = np.array(
    [[1.00, 1.10], [4.0, 10.0], [0.7, 0.9], [0.0, 0.40]]
)  # range covered by the training cascades
# strain planes of the bank (%)
STRAINS = (0.0, 0.1, 0.2, 0.4)
DEFAULT_HP = {"c": 1.0, "lin": 0.03, "amp": 1.0, "ls": [2.0, 4.0, 1.0, 2.0], "lam": 3e-3}
# real maps: instrument broadening of the note (6 K, 1 mV lock-in, 0.5 meV) and wide calibration ranges
REAL = {
    "T_exp": 6.0,
    "V_mod": 1.0,
    "sigma_E": 0.5,
    "coarse_vcnp": tuple(np.linspace(-3.0, 3.0, 13)),
    "coarse_dv": (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15),
    "coarse_cnl": (-0.3, -0.15, 0.0, 0.15, 0.3),
    "coarse_de0": (-6.0, -3.0, 0.0, 3.0, 6.0),
    "ranges": (3.5, 0.18, 0.35, 10.0, 3.0),
    "refine_step": (0.5, 0.04, 0.08, 1.0, 0.6),
    "n_refine": 12,
}

# tight calibration, as in the placement on the neutrality splitting: neutrality within about 0.1 in filling, lever arm
# within 10 %, no gate non-linearity, bias offset within 10 meV, tilt within 1 meV per filling
TIGHT = {
    **REAL,
    "coarse_vcnp": tuple(np.linspace(-0.8, 0.8, 5)),
    "coarse_dv": (-0.08, -0.04, 0.0, 0.04, 0.08),
    "coarse_cnl": (0.0,),
    "coarse_de0": (-8.0, -4.0, 0.0, 4.0, 8.0),
    "ranges": (0.8, 0.083, 1e-9, 8.3, 0.83),
    "refine_step": (0.2, 0.02, 0.0, 1.0, 0.3),
}


# --------------------------------------------------------------------------------------------- data
@dataclass
class GridBank:
    names: list
    params: np.ndarray  # (n, 4): theta, eps, w0/w1, strain in percent
    w: np.ndarray
    Af: np.ndarray  # (n, 81, W) float32 on NU_FULL (gaps interpolated, edges filled)
    Ac: np.ndarray
    valid: np.ndarray  # (n, 81) bool: a kept filling of the solver lies on this grid point

    def subset(self, keep):
        k = np.asarray(keep)
        return GridBank(
            [self.names[i] for i in k],
            self.params[k],
            self.w,
            self.Af[k],
            self.Ac[k],
            self.valid[k],
        )


def parse_name(name):
    """'th1.06_e7_w0.8_s0.15' -> (1.06, 7.0, 0.8, 0.15)."""
    th, e, w, s = name.split("_")
    return float(th[2:]), float(e[1:]), float(w[1:]), float(s[1:])


def to_full_grid(nu, A, mirror):
    """Rows A(nu, w) -> NU_FULL by linear interpolation in nu (edge fill). ``mirror``: A(-nu, w) = A(nu, -w) first."""
    if mirror:
        k = nu > 1e-6
        nu, A = np.concatenate([-nu[k][::-1], nu]), np.concatenate([A[k][::-1, ::-1], A])
    pos = np.interp(NU_FULL, nu, np.arange(len(nu)))
    lo = np.clip(np.floor(pos).astype(int), 0, len(nu) - 2)
    f = (pos - lo)[:, None]
    valid = np.array([np.any(np.abs(nu - g) < 2e-2) for g in NU_FULL])
    return (A[lo] * (1 - f) + A[lo + 1] * f).astype(np.float32), valid


NPZ_DIR = Path(__file__).resolve().parents[2] / "task3" / "nca_344"


def load_npz_bank(npz_dir=NPZ_DIR, min_valid=0.6, strains=STRAINS):
    """The NCA cascades of ``task3/nca_344/`` on the strain planes ``strains`` (None: all) as a GridBank on the full filling
    grid NU_FULL (unstrained cascades mirrored, gaps interpolated linearly in nu). Names are the solver run names
    (``run`` column of the index), sorted. Cascades with fewer than ``min_valid`` of the 81 fillings are left out."""
    import csv

    npz_dir = Path(npz_dir)
    rows = [r for r in csv.DictReader(open(npz_dir / "index.csv")) if r["set"] == "grid"]
    rows.sort(key=lambda r: r["run"])
    names, params, Afs, Acs, valids, w, skipped = [], [], [], [], [], None, []
    for r in rows:
        p = parse_name(r["run"])
        if strains is not None and min(abs(p[3] - s) for s in strains) > 1e-9:
            continue
        z = np.load(npz_dir / f"{r['name']}.npz", allow_pickle=False)
        sel = np.abs(z["w"]) <= 100.0 + 1e-9
        w, nu = z["w"][sel], np.round(z["nu"].astype(float), 4)
        o = np.argsort(nu)
        Af, valid = to_full_grid(nu[o], z["A_f"][o][:, sel], mirror=p[3] == 0)
        Ac, _ = to_full_grid(nu[o], z["A_c"][o][:, sel], mirror=p[3] == 0)
        if valid.mean() < min_valid:
            skipped.append(r["run"])
            continue
        names.append(r["run"]), params.append(p), Afs.append(Af), Acs.append(Ac), valids.append(valid)
    bank = GridBank(names, np.array(params, float), w, np.array(Afs), np.array(Acs), np.array(valids))
    print(f"npz bank: {len(names)} cascades, {bank.valid.mean():.3f} of the fillings present, skipped {skipped}")
    return bank


class NcaGridEmulator:
    """Emulator of the full cascade over (theta, eps, w0/w1, strain).

    ``exact=True`` (default): the hybrid design of ``dmft_ml.emulator`` (smooth GP plus the node residuals interpolated
    linearly with Delaunay weights), exact at every training cascade; the residual term fades out outside the convex hull
    of the nodes. ``exact=False``: the plain GP, which smooths even at the nodes."""

    def __init__(self, bank, hp=None, exact=True):
        self.bank, self.hp, self.exact = bank, dict(hp or DEFAULT_HP), exact

    def fit(self, exclude=()):
        ex = set(exclude)
        self.train = self.bank.subset([i for i, n in enumerate(self.bank.names) if n not in ex])
        self.Z = self.train.params / P_SCALE
        K0 = _kernel(self.Z, self.Z, self.hp)
        self._Kinv = np.linalg.inv(K0 + self.hp["lam"] * np.eye(len(self.Z)))
        if self.exact:
            self._As = K0 @ self._Kinv
            self._tri = Delaunay(self.Z, qhull_options="QJ")
        return self

    def weights(self, theta, eps, w0w1, strain=0.0):
        """Weights over the training cascades and the GP variance (prior units) at this point."""
        z = (np.array([theta, eps, w0w1, strain], float) / P_SCALE)[None, :]
        k = _kernel(z, self.Z, self.hp)[0]
        a = self._Kinv @ k
        var = float(_kernel(z, z, self.hp)[0, 0] - k @ a)
        if self.exact:
            a = exact_weights(a, self._As, self._tri, z[0])
        return a, var

    def predict(self, theta, eps, w0w1, strain=0.0, **_):
        a, var = self.weights(theta, eps, w0w1, strain)
        Af = np.clip(np.tensordot(a, self.train.Af.astype(float), 1), 0, None)
        Ac = np.clip(np.tensordot(a, self.train.Ac.astype(float), 1), 0, None)
        return EmulatedCascade(
            self.train.w,
            NU_FULL,
            Af,
            Ac,
            None,
            (theta, eps, w0w1, strain),
            {"weights": a, "gp_var": var},
        )


def view(c, cfg=None, emax=60.0, r_cf=0.15):
    """Matcher view of a cascade (broadened Af + r_cf Ac, |E| <= emax, column-normalised): (E, nu, M[E, nu])."""
    from cascade_hunters._pseudoexp import broaden

    cfg = cfg or Config(**REAL)
    L = broaden(c.Af + r_cf * c.Ac, c.w, cfg.T_exp, cfg.V_mod, cfg.sigma_E)
    s = np.abs(c.w) <= emax
    M = L[:, s].T
    return c.w[s], c.nu, M / (M.mean(0, keepdims=True) + 1e-12)


def leave_one_out(bank, hp=None, names=None, exact=True):
    """Emulate each cascade from all the others. Returns rows (name, params, relative L2 error of the matcher view,
    correlation of the views, relative L2 error against the nearest other cascade)."""
    rows = []
    for i, n in enumerate(bank.names):
        if names is not None and n not in names:
            continue
        em = NcaGridEmulator(bank, hp, exact).fit(exclude=[n])
        p = bank.params[i]
        truth = EmulatedCascade(bank.w, NU_FULL, bank.Af[i].astype(float), bank.Ac[i].astype(float))
        T = view(truth)[2]
        P = view(em.predict(*p))[2]
        d = (((em.train.params - p) / P_SCALE) ** 2).sum(1)
        j = int(np.argmin(d))
        near = EmulatedCascade(
            bank.w, NU_FULL, em.train.Af[j].astype(float), em.train.Ac[j].astype(float)
        )
        N = view(near)[2]
        rows.append(
            {
                "name": n,
                "params": p.tolist(),
                "err": float(np.linalg.norm(P - T) / np.linalg.norm(T - T.mean())),
                "corr": float(np.corrcoef(P.ravel(), T.ravel())[0, 1]),
                "err_nearest": float(np.linalg.norm(N - T) / np.linalg.norm(T - T.mean())),
            }
        )
    return rows


# --------------------------------------------------------------------------------------------- matcher
class NcaMatcher(EmuMatcher):
    """Calibration-aware matcher whose candidates are the NCA grid cascades (and emulated cascades in ``fit_free``)."""

    def __init__(self, bank, config=None, keep=None):
        self.cfg = config or Config(**REAL)
        self.index, self.bank = [], []
        for i, n in enumerate(bank.names):
            if keep is not None and n not in keep:
                continue
            c = EmulatedCascade(bank.w, NU_FULL, bank.Af[i].astype(float), bank.Ac[i].astype(float))
            self.bank.append(self.variants_of(c))
            self.index.append(
                dict(name=n, **dict(zip(PARAMS, map(float, bank.params[i]), strict=True)))
            )

    def fit_free(
        self,
        emulator,
        didv,
        bias,
        gate,
        n_start=3,
        steps=((1.0, 1.0, 1.0, 1.0), (0.5, 0.5, 0.5, 0.5), (0.25, 0.25, 0.25, 0.25)),
        free=(True, True, True, True),
        bounds=BOUNDS,
    ):
        """Free fit of (theta, eps, w0/w1, strain) with emulated cascades; the calibration is re-fitted for every candidate.

        Starts from the ``n_start`` best grid cascades and does a pattern search (steps in grid units: 0.02 deg, 1, 0.1,
        0.15 %). Returns the best result with all starts and the evaluated points (for profiles)."""
        res, _ = self.fit_all(didv, bias, gate)
        Vs, g, X = self.prep_obs(didv, bias, gate)
        Xc = np.ascontiguousarray(X - X.mean())
        xn = float(np.linalg.norm(Xc))
        buf = np.empty(X.shape)
        cache = {}

        def score(x, p0):
            key = tuple(np.round(x, 5))
            if key not in cache:
                self.bank.append(self.variants_of(emulator.predict(*x)))
                try:
                    cache[key] = self._refine(
                        len(self.bank) - 1, 0, p0, Vs, g, Xc, xn, buf, iters=3
                    )
                finally:
                    self.bank.pop()
            return cache[key]

        starts = []
        for i in sorted(res, key=lambda i: -res[i][0])[:n_start]:
            row = self.index[i]
            x = np.array([row[k] for k in PARAMS])
            s, p = score(x, res[i][1])
            for st in steps:
                moved = True
                while moved:
                    moved = False
                    for k in range(4):
                        if not free[k]:
                            continue
                        for sgn in (1, -1):
                            y = x.copy()
                            y[k] = np.clip(y[k] + sgn * st[k] * P_SCALE[k], *bounds[k])
                            if abs(y[k] - x[k]) < 1e-9:
                                continue
                            s2, p2 = score(y, p)
                            if s2 > s + 1e-9:
                                x, s, p, moved = y, s2, p2, True
            starts.append(
                dict(start=row["name"], start_score=float(res[i][0]), score=float(s), **dict(zip(PARAMS, map(float, x), strict=True)),
                     nuisance=dict(zip(NAMES, map(float, p), strict=True)))
            )  # fmt: skip
        best = max(starts, key=lambda r: r["score"])
        pts = np.array([list(k) + [v[0]] for k, v in cache.items()])
        return {
            **best,
            "starts": starts,
            "evaluated": pts,
            "grid_scores": {self.index[i]["name"]: float(r[0]) for i, r in res.items()},
        }

    def profile(self, emulator, didv, bias, gate, best, k, values):
        """Score along parameter ``k`` (index into PARAMS) through the best fit, calibration re-fitted at every value."""
        Vs, g, X = self.prep_obs(didv, bias, gate)
        Xc = np.ascontiguousarray(X - X.mean())
        xn = float(np.linalg.norm(Xc))
        buf = np.empty(X.shape)
        p0 = np.array([best["nuisance"][n] for n in NAMES])
        out = []
        for v in values:
            x = np.array([best[n] for n in PARAMS])
            x[k] = v
            self.bank.append(self.variants_of(emulator.predict(*x)))
            try:
                out.append(self._refine(len(self.bank) - 1, 0, p0, Vs, g, Xc, xn, buf, iters=3)[0])
            finally:
                self.bank.pop()
        return np.array(out)
