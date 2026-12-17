"""Placement of real STM maps in eps (and w0/w1) from energy observables, with honest uncertainty.

Everything that is applied identically to theory (IPT, CT-QMC), pseudo-experiments and real maps lives here:

* run discovery (complete solver runs only),
* views ``(E, nu, M[E, nu])`` of all sources,
* energy observables defined on the filling-averaged, column-normalised spectrum of each side
  (``band_observables``), the CNP splitting, and the two older hump extractors for comparison,
* a Gaussian process of ``observable * eps`` over (theta, eps, w0/w1) with closed-form leave-one-out and subset refits,
* the posterior of eps for one measured observable.

The observables never use peak heights as a measurement; only positions and half-maximum widths.
"""

from __future__ import annotations

from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters._pseudoexp import broaden
from cascade_hunters.io import gate_to_nu
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

import dmft_ml  # noqa: F401  (must come before data access)

NAN = float("nan")
ROOT = Path(__file__).resolve().parents[2]
R_CF = 0.15
E_LO = 8.0  # meV, inner edge of the band window (E_F peak lives inside)
E_HI = 48.0  # meV, outer edge (38 for maps whose bias range stops at +-40 meV)
NU_LO, NU_HI = (
    0.3,
    3.5,
)  # filling-averaging window; 3.5 not 3.7 so that a +10 % lever-arm error stays inside the flat bands
EDGE = 1.5  # meV, a peak closer than this to a window edge is rejected
CNP_SEARCH = 0.3  # |nu| search range for the CNP column
CNP_WIDTH = 0.08
CURV_SIGMA = 2.5  # meV, smoothing of the spectrum before taking the curvature

# ---------------------------------------------------------------------------------------------- views
def theory_view(nu, w, A, T=6.0, V_mod=1.0, sigma=0.5):
    """Broaden like an STM (6 K, 1 mV lock-in, 0.5 meV), |E| <= 100 meV. Returns (E, nu, M[E, nu])."""
    sel = np.abs(w) <= 100
    L = broaden(A, w, T, V_mod, sigma)
    return w[sel], nu, L[:, sel].T


def cascade_view(c, r_cf=R_CF):
    A = np.asarray(c.Af, float) + r_cf * np.asarray(c.Ac, float)
    return theory_view(np.round(np.asarray(c.nu, float), 6), c.w, A)


def load_node_view(name):
    """View of a grid cascade (by theory_index name)."""
    return cascade_view(ch.load_theory(name))


def load_qmc(k):
    """CT-QMC reference k in (2, 3, 6) on a uniform 0.25 meV grid; nu measured from the half-filled reference 12."""
    qmc = ch.io.data_dir() / "theory/qmc"
    path = {
        2: "cascade_plot_2/aw_tot.dat",
        3: "cascade_plot_3/aw_tot.dat",
        6: "cascade_plot_6/Aw_tot.dat",
    }[k]
    p = qmc / path
    csv = str(p).endswith(".csv")
    d = np.loadtxt(p, delimiter="," if csv else None, skiprows=1 if csv else 0)
    nu, w = np.unique(d[:, 0]), np.unique(d[:, 1])
    A = d[:, 2].reshape(len(nu), len(w))
    wu = np.arange(-150.0, 150.0 + 1e-9, 0.25)
    return nu - 12.0, wu, np.array([np.interp(wu, w, a) for a in A])


def load_qmc_view(k):
    return theory_view(*load_qmc(k))


def exp_view(e, nu_override=None):
    """Real map dict (``ch.load_experiment``) -> (E, nu, M) with the 0.5 meV smoothing used everywhere."""
    E, M = e["bias"].astype(float), e["didv"].astype(float)
    if np.median(M) < 0:
        M = -M
    M = gaussian_filter1d(M, 0.5 / (E[1] - E[0]), axis=0)
    nu = gate_to_nu(e["gate"], e["panel_meta"]) if nu_override is None else nu_override
    return E, np.asarray(nu, float), M


def pseudo_view(pe, dv=9.5):
    """Rendered pseudo-experiment (``make_pseudo`` output) read back with the *nominal* gate calibration (V_cnp = 0)."""
    E, M = np.asarray(pe["bias"], float), np.asarray(pe["didv"], float)
    if np.median(M) < 0:
        M = -M
    M = gaussian_filter1d(M, 0.5 / (E[1] - E[0]), axis=0)
    return E, np.asarray(pe["gate"], float) / dv, M


# ---------------------------------------------------------------------------------------------- observables
def _noise(s):
    d = np.diff(s, 2)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6.0) + 1e-12


def peak_in_window(E, s, lo, hi, min_rel=0.03, min_snr=3.0, with_prom=False):
    """Most prominent interior local maximum of s(E) in [lo, hi]: returns (energy, fwhm) or (nan, nan).

    Position is refined by a parabola through the three samples at the maximum; FWHM is the width at half prominence
    (nan if a flank leaves the window). Peaks within EDGE of a window edge, or with prominence below min_rel of the
    height / min_snr noise sigmas, are rejected.
    """
    nan = (NAN, NAN, NAN) if with_prom else (NAN, NAN)
    m = (E >= lo) & (E <= hi)
    if m.sum() < 7:
        return nan
    x, y = E[m], s[m]
    pk, pr = find_peaks(y, prominence=0)
    if not len(pk):
        return nan
    prom = pr["prominences"]
    good = (
        (x[pk] - x[0] >= EDGE)
        & (x[-1] - x[pk] >= EDGE)
        & (prom >= min_rel * y[pk])
        & (prom >= min_snr * _noise(s))
    )
    if not good.any():
        return nan
    j = pk[good][np.argmax(prom[good])]
    pmax = float(prom[good].max())
    e0 = float(x[j])
    if 0 < j < len(x) - 1:
        a, b, c = y[j - 1], y[j], y[j + 1]
        den = a - 2 * b + c
        if den < 0:
            e0 += float(np.clip(0.5 * (a - c) / den, -1, 1)) * float(x[1] - x[0])
    w = peak_widths(y, [j], rel_height=0.5)
    fw = float(w[0][0] * (x[1] - x[0])) if (w[2][0] > 0 and w[3][0] < len(x) - 1) else NAN
    return (e0, fw, pmax) if with_prom else (e0, fw)


def find_cnp(E, nu, M, e_hi=E_HI, search=CNP_SEARCH):
    """Filling of the charge-neutrality column: minimum of the E_F-region intensity relative to the side bands.

    ratio(col) = mean M(|E| <= 4) / mean M(8 <= |E| <= e_hi), smoothed along nu with a 0.05 Gaussian; the minimum over
    |nu| <= search. Returns nu0 (nan if there are no columns).
    """
    m = np.abs(nu) <= search + 0.05
    if m.sum() < 2:
        return NAN
    ef = np.abs(E) <= 4.0
    sd = (np.abs(E) >= E_LO) & (np.abs(E) <= e_hi)
    idx = np.where(m)[0]
    idx = idx[np.argsort(nu[idx])]
    r = M[ef][:, idx].mean(0) / (M[sd][:, idx].mean(0) + 1e-12)
    x = nu[idx]
    # Gaussian smoothing on a possibly non-uniform axis
    k = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.05) ** 2)
    rs = (k @ r) / k.sum(1)
    ok = np.abs(x) <= search
    if not ok.any():
        return NAN
    return float(x[ok][np.argmin(rs[ok])])


def cnp_peaks(E, nu, M, e_hi=E_HI, width=CNP_WIDTH):
    """Peaks below and above E_F of the CNP spectrum (columns with |nu| <= width; nearest column if none).

    The two peaks are searched in windows [b - hi, b - 3] and [b + 3, b + hi] for trial offsets b = -15..15 meV; among the
    trial offsets that are self-consistent (b within 1.5 meV of the midpoint of the two peaks found) the one with the largest
    summed prominence wins, so a bias offset neither pushes a peak out of the window nor into the E_F exclusion zone.
    Returns (below, above) as bias values (nan, nan if no consistent pair)."""
    m = np.abs(nu) <= width + 1e-9
    if not m.any():
        m = np.abs(nu) <= np.abs(nu).min() + 1e-9
    s = M[:, m].mean(1)
    hi = min(e_hi, float(E.max()) - 2.0, float(-E.min()) - 2.0)
    best, bp = (NAN, NAN), -1.0
    for b in np.arange(-15.0, 15.01, 1.0):
        top = min(b + hi, float(E.max()) - 1.0)
        bot = max(b - hi, float(E.min()) + 1.0)
        a, _, pa = peak_in_window(E, s, bot, b - 3.0, min_rel=0.04, min_snr=6.0, with_prom=True)
        c, _, pc = peak_in_window(E, s, b + 3.0, top, min_rel=0.04, min_snr=6.0, with_prom=True)
        if np.isfinite(a + c) and abs(0.5 * (a + c) - b) <= 1.5 and pa + pc > bp:
            best, bp = (a, c), pa + pc
    return best


def side_columns(nu, side, lo=NU_LO, hi=NU_HI):
    sg = 1.0 if side == "e" else -1.0
    return np.where((np.sign(nu) == sg) & (np.abs(nu) >= lo) & (np.abs(nu) <= hi))[0]


def side_spectrum(E, M, cols, e_hi):
    """Mean of the column-normalised map over ``cols``; each column divided by its mean over |E| <= e_hi."""
    sel = np.abs(E) <= e_hi
    Mc = M[sel][:, cols]
    return E[sel], (Mc / (Mc.mean(0) + 1e-12)).mean(1)


def detrend(E, s, lo, hi):
    """Divide out a line through the mean of the first / last 3 meV of [lo, hi] (removes a background slope)."""
    m = (E >= lo) & (E <= hi)
    x, y = E[m], s[m]
    a = y[x <= x[0] + 3].mean()
    b = y[x >= x[-1] - 3].mean()
    line = a + (b - a) * (E - x[0]) / (x[-1] - x[0])
    return s / np.clip(line, 1e-6 * s.max(), None)


def curvature_peak(E, s, lo, hi, sig=CURV_SIGMA, min_rel=0.02):
    """Position of the maximum of -s''(E) (s smoothed by a ``sig`` meV Gaussian) in [lo, hi]. Unlike a local maximum of s,
    this also locates a shoulder on the flank of the E_F peak (CT-QMC) and coincides with the peak of a symmetric hump.
    NaN if the maximum is within EDGE of a window edge or the curvature there is below min_rel of the smoothed height."""
    d = float(E[1] - E[0])
    sm = gaussian_filter1d(s, sig / d, mode="nearest")
    c = -np.gradient(np.gradient(sm, d), d)
    m = (E >= lo) & (E <= hi)
    if m.sum() < 7:
        return NAN
    x, y = E[m], c[m]
    j = int(np.argmax(y))
    if x[j] - x[0] < EDGE or x[-1] - x[j] < EDGE:
        return NAN
    if y[j] * sig**2 < min_rel * sm[m][j]:
        return NAN
    e0 = float(x[j])
    if 0 < j < len(x) - 1:  # parabolic refinement
        a, b0, c0 = y[j - 1], y[j], y[j + 1]
        den = a - 2 * b0 + c0
        if den < 0:
            e0 += float(np.clip(0.5 * (a - c0) / den, -1, 1)) * float(x[1] - x[0])
    return e0


def band_side(E, nu, M, side, b=0.0, e_hi=E_HI, cols=None, flat=False, method="curv"):
    """Position of the band feature of one side. The window is on the occupied side of E_F + b:
    hole (nu < 0): [b + 8, b + e_hi]; electron: [b - e_hi, b - 8]. Returns (|E - b| of the feature, fwhm of the peak or nan).
    ``method``: ``curv`` (maximum of -s'', default) or ``peak`` (local maximum of s). ``flat``: divide out a linear baseline."""
    cols = side_columns(nu, side) if cols is None else cols
    if len(cols) < 2:
        return NAN, NAN
    Ex, s = side_spectrum(E, M, cols, e_hi + abs(b) + 2.0)
    emax = float(E.max()) - 1.0
    emin = float(E.min()) + 1.0
    if side == "h":
        lo, hi = b + E_LO, min(b + e_hi, emax)
    else:
        lo, hi = max(b - e_hi, emin), b - E_LO
    if hi - lo < 12:
        return NAN, NAN
    if flat:
        s = detrend(Ex, s, lo, hi)
    if method == "curv":
        e0, fw = curvature_peak(Ex, s, lo, hi), NAN
    else:
        e0, fw = peak_in_window(Ex, s, lo, hi)
    return (abs(e0 - b) if np.isfinite(e0) else NAN), fw


def old_hump(E, nu, M):
    """First-generation extractor (spectra_features.features): per integer interval the median over columns of the argmax
    energy in the 8-45 meV occupied window, then the median over intervals."""
    vals = []
    for n in range(-4, 4):
        m = (nu > n + 0.08) & (nu < n + 1 - 0.08)
        if m.sum() < 2:
            continue
        occ = (E <= -8) & (E >= -45) if n >= 0 else (E >= 8) & (E <= 45)
        if not occ.any():
            continue
        vals.append(float(np.median(np.abs(E[occ][np.argmax(M[occ][:, m], 0)]))))
    return float(np.median(vals)) if vals else NAN


def e_hi_for(E):
    """Outer window edge for a map: 48 meV, or 38 meV when the bias range stops at about +-40 meV."""
    return E_HI if min(float(E.max()), float(-E.min())) >= 50.0 else 38.0


def observables(E, nu, M, e_hi=None, nu0=None, cols=None, flat=False, recentre=False):
    """All offset-aware observables of one map, with the filling axis re-centred on the found CNP column.

    cnp_split          separation of the two CNP peaks (offset free)
    b_cnp              their midpoint = bias-offset estimate
    band_h, band_e     band feature (maximum of -s'' of the filling-averaged spectrum) of each side relative to E_F + b_cnp (>0)
    band_sep           E(hole) - E(electron) in raw bias, offset free (= band_h + band_e); band_half = band_sep / 2
    pk_*               same with the local maximum of the spectrum instead of the curvature (fails on shoulders)
    fwhm               mean half-maximum width of the two local-maximum peaks
    nu0                filling of the CNP column in the input axis
    ``cols``: optional dict side -> column indices (bootstrap); ``flat``: linear-baseline correction;
    ``recentre``: centre the band windows on the CNP midpoint b_cnp instead of on 0 (follows a bias offset, but b_cnp is
    not necessarily the offset when the CNP structure is electron-hole asymmetric).
    """
    E, nu, M = np.asarray(E, float), np.asarray(nu, float), np.asarray(M, float)
    e_hi = e_hi_for(E) if e_hi is None else e_hi
    if nu0 is None:
        nu0 = find_cnp(E, nu, M, e_hi)
    out = {"nu0": nu0}
    if not np.isfinite(nu0):
        nu0 = 0.0
    x = nu - nu0
    a, bb = cnp_peaks(E, x, M, e_hi)
    ok = np.isfinite(a + bb)
    out["cnp_split"] = bb - a if ok else NAN
    out["b_cnp"] = 0.5 * (a + bb) if ok else NAN
    b = (
        out["b_cnp"] if (ok and recentre) else 0.0
    )  # band windows centred on E_F (0) unless asked to follow the CNP midpoint
    for side in ("h", "e"):
        c = None if cols is None else cols[side]
        out[f"band_{side}"], _ = band_side(E, x, M, side, b, e_hi, c, flat, "curv")
        out[f"pk_{side}"], out[f"fwhm_{side}"] = band_side(E, x, M, side, b, e_hi, c, flat, "peak")
    for pre in ("band", "pk"):
        h, e = out[f"{pre}_h"], out[f"{pre}_e"]
        out[f"{pre}_sep"] = h + e if np.isfinite(h + e) else NAN
        out[f"{pre}_half"] = 0.5 * out[f"{pre}_sep"]
    fw = [out["fwhm_h"], out["fwhm_e"]]
    out["fwhm"] = float(np.mean(fw)) if np.isfinite(fw).all() else NAN
    out["hump_old"] = old_hump(E, x, M)
    return out


def column_sets(nu, nu0):
    return {s: side_columns(nu - nu0, s) for s in ("h", "e")}


def bootstrap_observables(
    E, nu, M, rng, n=30, cal=(0.03, 0.01), e_hi=None, mode="nominal", flat=False
):
    """Measurement spread: n draws, each with a CNP-position jitter (sigma cal[0] in nu), a lever-arm scale error
    (sigma cal[1], relative) and a bootstrap resample (with replacement) of the columns that enter each side average.

    ``mode``: ``nominal`` (CNP at nu = 0, windows on E_F) and ``nominal_b`` (windows follow the CNP midpoint) use the supplied filling axis (CNP at nu = 0, i.e. the calibration of the metadata) and varies it
    within ``cal``; ``auto`` first re-centres on the found CNP column (``find_cnp``) and jitters around that.
    Returns (nominal dict, sd dict, draws list)."""
    e_hi = e_hi_for(E) if e_hi is None else e_hi
    nu0 = None if mode == "auto" else 0.0
    rc = mode == "nominal_b"
    nom = observables(E, nu, M, e_hi, nu0=nu0, flat=flat, recentre=rc)
    n0 = nom["nu0"] if np.isfinite(nom["nu0"]) else 0.0
    keys = [k for k in nom if k != "nu0"]
    draws = []
    for _ in range(n):
        s = rng.normal(0.0, cal[1])
        d = rng.normal(0.0, cal[0])
        nu_d = nu * (1.0 + s)
        c0 = n0 * (1.0 + s) + d
        cs = column_sets(nu_d, c0)
        cs = {k: (rng.choice(v, len(v)) if len(v) else v) for k, v in cs.items()}
        draws.append(observables(E, nu_d, M, e_hi, nu0=c0, cols=cs, flat=flat, recentre=rc))
    sd = {}
    for k in keys:
        v = np.array([d[k] for d in draws], float)
        v = v[np.isfinite(v)]
        sd[k] = float(np.std(v, ddof=1)) if len(v) >= max(5, n // 2) else NAN
    return nom, sd, draws


# ---------------------------------------------------------------------------------------------- GP
class NodeGP:
    """Gaussian process of y = observable * eps over P = (theta, eps, w0/w1): constant + linear + anisotropic RBF.

    Hyper-parameters (length scales, amplitudes, noise) are fitted once by marginal likelihood on all finite nodes and then
    kept fixed for leave-one-out (closed form) and for refits without any subset of nodes (``predict(..., drop=...)``).
    Energy observables scale as ~1/eps, so y = obs * eps is nearly flat in eps and extrapolates sensibly.
    """

    SCALE = np.array([0.02, 1.0, 0.1])

    def __init__(self, P, obs, energy=True):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, DotProduct, WhiteKernel
        from sklearn.gaussian_process.kernels import ConstantKernel as C

        P = np.asarray(P, float)
        obs = np.asarray(obs, float)
        self.energy = energy
        y = obs * P[:, 1] if energy else obs
        m = np.isfinite(y)
        self.P, self.idx = P[m], np.where(m)[0]
        self.eps_min = float(
            self.P[:, 1].min()
        )  # no support below the smallest eps of the training nodes
        self.X = self.P / self.SCALE
        self.mu, self.sd = float(np.mean(y[m])), float(np.std(y[m]) + 1e-9)
        self.y = (y[m] - self.mu) / self.sd
        k = (
            C(1.0, (1e-2, 1e2)) * RBF([2.0, 4.0, 1.0], (0.7, 30.0))
            + C(0.05, (1e-4, 1.0)) * DotProduct(1.0)
            + WhiteKernel(1e-3, (1e-6, 0.3))
        )
        gp = GaussianProcessRegressor(k, n_restarts_optimizer=1, random_state=0).fit(self.X, self.y)
        self.kernel = gp.kernel_
        self.signal = self.kernel.k1
        self.noise = float(self.kernel.k2.noise_level)
        self._cache = {}

    def _solve(self, keep):
        key = keep.tobytes()
        if key not in self._cache:
            K = self.signal(self.X[keep]) + self.noise * np.eye(int(keep.sum()))
            self._cache = {key: (np.linalg.inv(K), self.y[keep])}
        return self._cache[key]

    def predict(self, Pq, keep=None, std=False):
        """Mean (and sd) of the observable at Pq (m, 3), in observable units. ``keep``: bool mask over ``self.idx`` nodes."""
        Pq = np.atleast_2d(Pq)
        keep = np.ones(len(self.y), bool) if keep is None else keep
        Ki, y = self._solve(keep)
        Xq = Pq / self.SCALE
        Ks = self.signal(Xq, self.X[keep])
        mean = (Ks @ (Ki @ y)) * self.sd + self.mu
        div = Pq[:, 1] if self.energy else 1.0
        if not std:
            return mean / div
        var = np.diag(self.signal(Xq)) - np.einsum("ij,jk,ik->i", Ks, Ki, Ks)
        sdv = np.sqrt(np.clip(var, 0, None)) * self.sd
        return mean / div, sdv / div

    def loo(self):
        """Closed-form leave-one-out prediction at the finite training nodes (observable units), aligned with ``self.idx``."""
        K = self.signal(self.X) + self.noise * np.eye(len(self.y))
        Ki = np.linalg.inv(K)
        r = (Ki @ self.y) / np.diag(Ki)
        v = (self.y - r) * self.sd + self.mu
        return v / self.P[:, 1] if self.energy else v

    def truth(self):
        y = self.y * self.sd + self.mu
        return y / self.P[:, 1] if self.energy else y

    def keep_without(self, names_idx):
        """Mask dropping the training nodes whose positions in ``self.idx`` are in names_idx."""
        keep = np.ones(len(self.y), bool)
        keep[list(names_idx)] = False
        return keep


# ---------------------------------------------------------------------------------------------- posterior
def eps_posterior(
    obs,
    sig_meas,
    gp,
    theta,
    w0w1,
    eps_grid,
    rmse_y,
    floor=0.10,
    theta_sd=0.02,
    keep=None,
    prior="eps",
    nth=5,
):
    """Posterior over the eps grid for one measured observable (observable units, e.g. meV).

    sigma^2(eps) = sig_meas^2 + (rmse_y / eps)^2 [model, from LOO of y = obs*eps] + (floor * model)^2 [discrepancy] + GP predictive var,
    theta ~ N(theta, theta_sd) integrated with a Gauss-Hermite rule (clipped to [1.0, 1.1]); prior flat in eps or in 1/eps.
    Returns (posterior pdf on eps_grid, log-evidence up to the prior normalisation).
    """
    xs, ws = np.polynomial.hermite_e.hermegauss(nth)
    ws = ws / ws.sum()
    ths = np.clip(theta + theta_sd * xs, 1.0, 1.1)
    L = np.zeros(len(eps_grid))
    for t, wt in zip(ths, ws):
        P = np.column_stack([np.full_like(eps_grid, t), eps_grid, np.full_like(eps_grid, w0w1)])
        mu, sg = gp.predict(P, keep=keep, std=True)
        var = sig_meas**2 + (rmse_y / eps_grid) ** 2 + (floor * mu) ** 2 + sg**2
        L += wt * np.exp(-0.5 * (obs - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)
    pr = np.ones_like(eps_grid) if prior == "eps" else 1.0 / eps_grid**2
    pr = pr * (eps_grid >= gp.eps_min - 1e-9)
    post = L * pr
    z = np.trapezoid(post, eps_grid)
    return (post / z if z > 0 else post), (float(np.log(z)) if z > 0 else -np.inf)


def summarize(eps_grid, pdf):
    """Median and central 68 / 95 % intervals of a pdf on a grid."""
    c = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(eps_grid))])
    c = c / c[-1]
    q = lambda p: float(np.interp(p, c, eps_grid))
    return {"median": q(0.5), "lo68": q(0.16), "hi68": q(0.84), "lo95": q(0.025), "hi95": q(0.975)}
