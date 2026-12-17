"""Analytic continuation Matsubara -> real frequency for the NCA solver.

Energies in meV, beta in 1/meV.

Routes
------
* ``continue_poles``   : causal pole expansion f(z) = static + sum_k R_k / (z - p_k), p_k real, R_k hermitian PSD.
                         Poles from the conjugate-constrained AAA of ``adapol`` (matrix valued), residues then refitted
                         under the PSD constraint (``causal=True``).  Deterministic data, no Monte Carlo noise.
* ``continue_nnls``    : numpy/scipy only fallback: non-negative least squares on a dense real pole grid
                         (diagonal elements, or a scalar).
* ``continue_maxent``  : ``triqs_maxent`` (TauMaxEnt, scalar G with unit spectral weight), cross-check only.
* ``spectral_from_sigma`` : lattice spectral functions A_loc (f, c, total) and A(k) from a real-axis self-energy.

``adapol``, ``triqs*`` and ``triqs_maxent`` are imported inside functions, so this module imports without them.

Conventions
-----------
A function f(z) with spectral density rho(e) >= 0 (matrix: PSD) is f(z) = static + int rho(e) / (z - e) de, so
f(iw)* = f(-iw) (matrix: dagger) and rho = -Im f(e + i0) / pi.  A Green's function has static = 0 and unit weight;
a self-energy minus its static part (Hartree-like constant Sigma_inf) has this form too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------------------------------------------
# pole expansion container
# --------------------------------------------------------------------------------------------------------------


@dataclass
class PoleExpansion:
    """f(z) = static + sum_k residues[k] / (z - poles[k]).  Scalar data: residues (m,), static float;
    matrix data: residues (m, d, d), static (d, d)."""

    poles: np.ndarray
    residues: np.ndarray
    static: np.ndarray | float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def matrix(self) -> bool:
        return self.residues.ndim == 3

    def __call__(self, z) -> np.ndarray:
        """Evaluate at complex z (any shape 1d): (nz,) or (nz, d, d)."""
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        c = 1.0 / (z[:, None] - self.poles[None, :])
        out = np.einsum("zp,p...->z...", c, self.residues)
        return out + self.static

    def real_axis(self, w, eta: float = 0.0) -> np.ndarray:
        """f(w + i eta).  eta > 0 broadens every pole to a Lorentzian of half width eta."""
        return self(np.asarray(w, dtype=float) + 1j * eta)

    def spectral(self, w, eta: float = 0.0) -> np.ndarray:
        """-Im f(w + i eta)/pi (matrix: -(f - f^dagger)/(2 i pi), hermitian)."""
        f = self.real_axis(w, eta)
        if self.matrix:
            return -(f - np.conj(np.swapaxes(f, 1, 2))) / (2j * np.pi)
        return -f.imag / np.pi


# --------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------


def _dagger(a: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(a, -1, -2))


def _symmetric_grid(wn, f_iw):
    """Z = +-i wn and F with f(-iw) = f(iw)^dagger (what the conjugate-constrained AAA needs)."""
    wn = np.asarray(wn, float)
    f_iw = np.asarray(f_iw, complex)
    f_neg = np.conj(f_iw) if f_iw.ndim == 1 else _dagger(f_iw)
    Z = np.concatenate([-1j * wn[::-1], 1j * wn])
    F = np.concatenate([f_neg[::-1], f_iw], axis=0)
    return Z, F


def estimate_static(wn, f_iw, n_fit: int = 12, order: int = 3) -> np.ndarray | float:
    """Static part f_inf = lim_{w->inf} f(iw) from the tail: lstsq of the last ``n_fit`` points on
    a + b/(iw) + c/(iw)^2 + ... (``order`` terms after a).  For a Green's function this is 0, for a self-energy
    it is the Hartree-like constant (including U (N-1) n when the solver returns it inside sigma).
    The result is hermitized for matrix data."""
    wn = np.asarray(wn, float)[-n_fit:]
    f = np.asarray(f_iw, complex)[-n_fit:]
    basis = np.stack([(1j * wn) ** (-k) for k in range(order + 1)], axis=1)  # (n, order+1)
    sol, *_ = np.linalg.lstsq(basis, f.reshape(len(wn), -1), rcond=None)
    a = sol[0].reshape(f.shape[1:])
    if a.ndim == 2:
        return 0.5 * (a + a.conj().T)
    return float(a.real)


# --------------------------------------------------------------------------------------------------------------
# causal residue refit
# --------------------------------------------------------------------------------------------------------------


def _scaled_kernel(poles, wn):
    """C[j, k] = 1/(i wn_j - p_k) for positive frequencies only, real/imag stacked for real unknowns."""
    c = 1.0 / (1j * wn[:, None] - poles[None, :])
    return c


def refit_residues_causal(poles, wn, f_iw, n_iter: int = 3000, tol: float = 1e-10):
    """Residues R_k (>= 0, matrix: hermitian PSD) minimising sum_n |sum_k R_k/(i wn - p_k) - f(i wn)|^2.

    Scalar: exact NNLS on stacked real/imag parts.  Matrix: projected accelerated gradient (FISTA) on the PSD cone,
    warm started from the clipped unconstrained solution; accuracy is limited when poles cluster (ill conditioned)."""
    from scipy.optimize import nnls

    poles = np.asarray(poles, float)
    wn = np.asarray(wn, float)
    f_iw = np.asarray(f_iw, complex)
    c = _scaled_kernel(poles, wn)
    if f_iw.ndim == 1:
        A = np.vstack([c.real, c.imag])
        b = np.concatenate([f_iw.real, f_iw.imag])
        s = np.linalg.norm(A, axis=0)
        s[s == 0] = 1.0
        x, _ = nnls(A / s, b, maxiter=50 * A.shape[1])
        return x / s
    d = f_iw.shape[1]
    F = f_iw.reshape(len(wn), d * d)
    # unconstrained start (complex lstsq), hermitize and clip
    R0, *_ = np.linalg.lstsq(c, F, rcond=None)
    R = _clip_psd(R0.reshape(-1, d, d))
    Cn = c.conj().T @ c
    L = float(np.linalg.eigvalsh(Cn).max().real)  # spectral norm of C^H C
    CF = c.conj().T @ F
    Y, t = R.copy(), 1.0
    prev = np.inf
    for it in range(n_iter):
        grad = (Cn @ Y.reshape(len(poles), -1) - CF).reshape(-1, d, d)
        Rn = _clip_psd(Y - grad / L)
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        Y = Rn + ((t - 1) / tn) * (Rn - R)
        R, t = Rn, tn
        if it % 50 == 0:
            res = np.linalg.norm(c @ R.reshape(len(poles), -1) - F)
            if abs(prev - res) <= tol * max(res, 1e-30):
                break
            prev = res
    return R


def _clip_psd(R):
    """Hermitize and clip negative eigenvalues of every (d, d) residue."""
    R = 0.5 * (R + _dagger(R))
    ev, U = np.linalg.eigh(R)
    ev = np.clip(ev, 0.0, None)
    return (U * ev[:, None, :]) @ _dagger(U)


def negative_weight(residues) -> float:
    """Relative weight of the negative part of the residues: sum of |negative eigenvalues| / sum |eigenvalues|.
    0 means causal.  Scalar residues: negative values."""
    r = np.asarray(residues)
    if r.ndim == 1:
        ev = r.real
    else:
        ev = np.linalg.eigvalsh(0.5 * (r + _dagger(r)))
    tot = np.abs(ev).sum()
    return float(np.abs(ev[ev < 0]).sum() / tot) if tot > 0 else 0.0


# --------------------------------------------------------------------------------------------------------------
# method 1: AAA pole expansion (adapol)
# --------------------------------------------------------------------------------------------------------------


def continue_poles(
    wn,
    f_iw,
    *,
    tol: float | None = None,
    max_poles: int | None = None,
    static: str | float | np.ndarray | None = "estimate",
    causal: bool = True,
    prune: float = 0.0,
    n_fit_static: int = 12,
) -> PoleExpansion:
    """Continue f(i w_n), given at positive Matsubara frequencies ``wn`` (scalar (n,) or matrix (n,d,d)),
    to a sum of real poles with the constrained AAA of ``adapol``.

    ``tol``      : AAA tolerance (absolute, on f).  Set it to about the noise level of the data; below the noise the fit
                   chases noise and produces spurious poles.  ``max_poles`` caps the number of poles instead.
    ``static``   : "estimate" -> estimate_static() from the tail (use for self-energies); 0 -> Green's function;
                   or an explicit constant (scalar or (d,d)).  It is subtracted before the pole fit.
    ``causal``   : refit the residues under the constraint R_k >= 0 (PSD) with the AAA poles fixed.  The unconstrained
                   result is kept in ``info['negative_weight_aaa']``.
    ``prune``    : drop poles whose residue weight (trace) is below ``prune`` x total, then refit.
    The result's ``info`` holds the number of poles, the data misfit (max abs over the given frequencies, before and
    after the causal refit) and the negative weight of the unconstrained AAA residues.
    """
    from adapol import approx_freq_aaa

    wn = np.asarray(wn, float)
    f_iw = np.asarray(f_iw, complex)
    if static is None:
        static = 0.0
    elif isinstance(static, str):
        if static != "estimate":
            raise ValueError("static must be 'estimate', a number or an array")
        static = estimate_static(wn, f_iw, n_fit_static)
    f_dyn = f_iw - np.asarray(static)
    Z, F = _symmetric_grid(wn, f_dyn)
    if tol is None and max_poles is None:
        tol = 1e-10
    poles, residues, err = approx_freq_aaa(F, Z, max_n_poles=max_poles, aaa_tol=tol)
    poles = np.real(poles)
    residues = np.asarray(residues)
    scalar = f_iw.ndim == 1
    if scalar:
        residues = (
            residues.real.copy()
            if np.abs(residues.imag).max() < 1e-6 * max(np.abs(residues).max(), 1e-300)
            else residues
        )
    else:
        residues = 0.5 * (residues + _dagger(residues))
    info = {
        "n_poles_aaa": len(poles),
        "aaa_error_max": float(err),
        "negative_weight_aaa": negative_weight(residues),
    }
    if causal:
        r = refit_residues_causal(poles, wn, f_dyn)
        if prune > 0:
            wgt = np.abs(r) if scalar else np.trace(r, axis1=1, axis2=2).real
            keep = wgt > prune * wgt.sum()
            poles = poles[keep]
            r = refit_residues_causal(poles, wn, f_dyn)
        residues = r
    pe = PoleExpansion(poles=poles, residues=residues, static=static, info=info)
    fit = pe(1j * wn)
    info["n_poles"] = len(poles)
    info["misfit_max"] = float(np.max(np.abs(fit - f_iw)))
    return pe


# --------------------------------------------------------------------------------------------------------------
# method 2: numpy/scipy only, NNLS on a dense pole grid
# --------------------------------------------------------------------------------------------------------------


def continue_nnls(
    wn, f_iw, *, w_max: float = 400.0, n_grid: int = 800, static=0.0, ridge: float = 0.0
) -> PoleExpansion:
    """Non-negative least squares on a dense uniform real pole grid in [-w_max, w_max] (no adapol needed).
    Scalar data or matrix data (each diagonal element separately; off-diagonals are not continued, returned 0).
    Always causal.  The solution is sparse (NNLS), so peaks come out as clusters of a few poles."""
    from scipy.optimize import nnls

    wn = np.asarray(wn, float)
    f_iw = np.asarray(f_iw, complex)
    grid = np.linspace(-w_max, w_max, n_grid)

    def one(f):
        c = 1.0 / (1j * wn[:, None] - grid[None, :])
        A = np.vstack([c.real, c.imag])
        b = np.concatenate([f.real, f.imag])
        if ridge > 0:
            A = np.vstack([A, ridge * np.eye(len(grid))])
            b = np.concatenate([b, np.zeros(len(grid))])
        s = np.linalg.norm(A, axis=0)
        s[s == 0] = 1
        x, _ = nnls(A / s, b, maxiter=20 * len(grid))
        return x / s

    if f_iw.ndim == 1:
        r = one(f_iw - static)
        keep = r > 0
        return PoleExpansion(grid[keep], r[keep], static, {"n_poles": int(keep.sum())})
    d = f_iw.shape[1]
    rs = np.array(
        [one(f_iw[:, i, i] - (static if np.isscalar(static) else static[i, i])) for i in range(d)]
    )
    keep = (rs > 0).any(axis=0)
    R = np.zeros((int(keep.sum()), d, d), complex)
    for i in range(d):
        R[:, i, i] = rs[i][keep]
    return PoleExpansion(grid[keep], R, static, {"n_poles": int(keep.sum())})


# --------------------------------------------------------------------------------------------------------------
# method 2b: smooth positive spectral density (regularised NNLS), numpy/scipy only
# --------------------------------------------------------------------------------------------------------------


def smooth_grid(w_in: float = 60.0, h_in: float = 0.5, w_max: float = 400.0, growth: float = 1.06):
    """Real-frequency nodes: uniform spacing h_in for |e| <= w_in, geometrically growing spacing outside, up to w_max."""
    inner = np.arange(-w_in, w_in + 0.5 * h_in, h_in)
    out = []
    x, h = w_in, h_in
    while x < w_max:
        h *= growth
        x += h
        out.append(x)
    out = np.array(out)
    return np.concatenate([-out[::-1], inner, out])


def _smooth_operator(grid):
    """Second derivative (non-uniform three point stencil) acting on rho_j = a_j / h_j, scaled by the local cell size.
    Returns D with D @ a ~ h * rho''."""
    n = len(grid)
    h = np.gradient(grid)
    D = np.zeros((n - 2, n))
    for j in range(1, n - 1):
        hm, hp = grid[j] - grid[j - 1], grid[j + 1] - grid[j]
        c = 2.0 / (hm + hp)
        D[j - 1, j - 1] = c / hm / h[j - 1]
        D[j - 1, j] = -c * (1 / hm + 1 / hp) / h[j]
        D[j - 1, j + 1] = c / hp / h[j + 1]
    return D


def _smooth_scalar(wn, f, grid, D, noise, lam=None, n_bisect=16, fit_static=False):
    """Returns (a, s, lam, residual): non-negative node weights a, fitted real constant s (0 unless fit_static)."""
    from scipy.optimize import nnls

    n = len(grid)
    c = 1.0 / (1j * wn[:, None] - grid[None, :])
    if (
        fit_static
    ):  # unconstrained real constant as two non-negative columns (+1, -1) with zero penalty
        one = np.ones((len(wn), 1), complex)
        c = np.hstack([c, one, -one])
        D = np.hstack([D, np.zeros((D.shape[0], 2))])
    A0 = np.vstack([c.real, c.imag])
    b0 = np.concatenate([f.real, f.imag])
    target = max(noise, 1e-12) * np.sqrt(
        len(b0)
    )  # discrepancy: ||residual||_2 ~ noise * sqrt(#real data)
    scale = np.linalg.norm(A0, axis=0)
    scale[scale == 0] = 1.0
    A0 = A0 / scale
    Dn = D / scale[None, :]  # the penalty acts on the weights a = x / scale
    b = np.concatenate([b0, np.zeros(D.shape[0])])

    def solve(lmb):
        A = np.vstack([A0, np.sqrt(lmb) * Dn])
        x, _ = nnls(A, b, maxiter=40 * A.shape[1])
        return x / scale, np.linalg.norm(A0 @ x - b0)

    def split(x):
        return x[:n], (x[n] - x[n + 1] if fit_static else 0.0)

    if lam is not None:
        x, res = solve(lam)
        return (*split(x), lam, res)
    lo, hi = -18.0, 6.0  # log10 lambda; the residual grows with lambda
    best = None
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        x, res = solve(10.0**mid)
        if res <= target:
            lo, best = mid, (x, 10.0**mid, res)
        else:
            hi = mid
    if best is None:
        x, res = solve(10.0**lo)
        best = (x, 10.0**lo, res)
    return (*split(best[0]), best[1], best[2])


def continue_smooth(
    wn, f_iw, *, noise: float = 1e-8, grid=None, lam: float | None = None, static="fit"
) -> PoleExpansion:
    """Smoothest positive spectral density consistent with the data (regularised NNLS on a dense real grid).
    The weight a_j on node e_j (>= 0) minimises |data misfit|^2 + lam |second difference of a_j / h_j|^2; with
    ``lam=None`` lam is the largest value whose residual is still below ``noise`` x sqrt(2n) (discrepancy principle).
    ``static``: "fit" (default) fits the constant f_inf together with the density as a free real parameter (needed for
    self-energies; a tail estimate is not accurate enough for this method: an error of 1e-4 acts as noise);
    or a number / (d, d) array that is subtracted first (0 for a Green's function).
    Scalar data, or matrix data via polarisation: the (d x d) hermitian spectral matrix and static matrix are rebuilt
    from scalar problems <v|f|v> (v = e_i, e_i +- e_j, e_i +- i e_j), each non-negative for a causal function;
    the rebuilt matrix is not guaranteed PSD (``info['min_eig']`` reports it)."""
    wn = np.asarray(wn, float)
    f_iw = np.asarray(f_iw, complex)
    grid = smooth_grid() if grid is None else np.asarray(grid, float)
    D = _smooth_operator(grid)
    fit = isinstance(static, str)
    if fit and static != "fit":
        raise ValueError("static must be 'fit', a number or an array")
    f_dyn = f_iw if fit else f_iw - np.asarray(static)
    info: dict = {}
    if f_dyn.ndim == 1:
        a, s0, lmb, res = _smooth_scalar(wn, f_dyn, grid, D, noise, lam, fit_static=fit)
        info.update(lam=lmb, residual=float(res), n_poles=int(np.count_nonzero(a)))
        return PoleExpansion(grid, a, float(s0) if fit else static, info)
    d = f_dyn.shape[1]

    def get(v):
        a, s0, lmb, _ = _smooth_scalar(
            wn, np.einsum("a,wab,b->w", v.conj(), f_dyn, v), grid, D, noise, lam, fit_static=fit
        )
        info.setdefault("lam", []).append(lmb)
        return np.append(a, s0)  # density and constant treated alike by the polarisation algebra

    R = np.zeros((len(grid) + 1, d, d), complex)
    E = np.eye(d)
    for i in range(d):
        R[:, i, i] = get(E[i])
    for i in range(d):
        for j in range(i + 1, d):
            ap, am = get((E[i] + E[j]) / np.sqrt(2)), get((E[i] - E[j]) / np.sqrt(2))
            bp, bm = get((E[i] + 1j * E[j]) / np.sqrt(2)), get((E[i] - 1j * E[j]) / np.sqrt(2))
            # <e_i +- e_j|rho|..>/2 = (rho_ii + rho_jj)/2 +- Re rho_ij ;  <e_i +- i e_j|rho|..>/2 = ... -+ Im rho_ij
            R[:, i, j] = 0.5 * (ap - am) + 0.5j * (bm - bp)
            R[:, j, i] = np.conj(R[:, i, j])
    st = R[-1] if fit else static
    R = R[:-1]
    info["min_eig"] = float(np.linalg.eigvalsh(R).min())
    return PoleExpansion(grid, R, st, info)


# --------------------------------------------------------------------------------------------------------------
# method 3: MaxEnt (triqs_maxent), scalar cross-check
# --------------------------------------------------------------------------------------------------------------


def continue_smooth_auto(wn, f_iw, *, grid=None, static=0.0, factor: float = 3.0, floor: float = 1e-9) -> PoleExpansion:
    """``continue_smooth`` for scalar data with the noise level taken from the data instead of assumed.

    A fixed ``noise`` that is too large over-smooths (peaks come out lower, wider and shifted); one below the
    actual precision of the data makes the fit collapse into isolated spikes. Here the smallest residual a
    non-negative spectrum can reach is measured first (fit with a negligible penalty); the discrepancy target is
    then ``factor`` times that, and at least ``floor`` per data point. ``info['noise']`` is the level used and
    ``info['residual_floor']`` the measured floor."""
    wn = np.asarray(wn, float)
    f_iw = np.asarray(f_iw, complex)
    if f_iw.ndim != 1:
        raise ValueError("continue_smooth_auto takes scalar data")
    grid = smooth_grid() if grid is None else np.asarray(grid, float)
    r0 = continue_smooth(wn, f_iw, grid=grid, static=static, lam=1e-16).info["residual"]
    noise = max(floor, factor * r0 / np.sqrt(2 * len(wn)))
    pe = continue_smooth(wn, f_iw, noise=noise, grid=grid, static=static)
    pe.info.update(noise=float(noise), residual_floor=float(r0))
    return pe


def iw_to_tau(beta: float, wn, f_iw, n_tau: int = 401, moments: tuple[float, float] | None = None):
    """G(tau), 0 < tau < beta, from f(i wn) given at positive wn, with the leading tail terms c1/(iw) + c2/(iw)^2
    subtracted analytically (c1, c2 estimated from the data if not given).  The remaining sum is truncated, error
    ~ O(1/w_max^3).  Convention G(tau) = (1/beta) sum_n exp(-i w_n tau) G(i w_n); G(tau) = -int A e^{-e tau}/(1+e^{-beta e})."""
    wn = np.asarray(wn, float)
    f = np.asarray(f_iw, complex)
    if moments is None:
        nfit = min(12, len(wn))
        basis = np.stack([(1j * wn[-nfit:]) ** (-k) for k in (1, 2, 3)], axis=1)
        sol, *_ = np.linalg.lstsq(basis, f[-nfit:], rcond=None)
        c1, c2 = sol[0].real, sol[1].real
    else:
        c1, c2 = moments
    rem = f - c1 / (1j * wn) - c2 / (1j * wn) ** 2
    tau = np.linspace(0, beta, n_tau)
    # sum over +-wn of exp(-i w tau) rem(i w) = 2 Re sum_{n>=0} exp(-i w tau) rem
    g = 2.0 * np.real(np.exp(-1j * np.outer(tau, wn)) @ rem) / beta
    g += c1 * (-0.5) + c2 * (tau - beta / 2) / 2
    return tau, g, (float(c1), float(c2))


def continue_maxent(
    wn,
    f_iw,
    beta: float,
    *,
    err_iw: float = 1e-8,
    w_range: tuple[float, float] = (-120.0, 120.0),
    n_w: int = 400,
    alpha_range: tuple[float, float] = (1e-2, 1e6),
    n_alpha: int = 30,
    n_tau: int = 101,
    analyzer: str = "LineFitAnalyzer",
    cost_function: str = "bryan",
    static=0.0,
    as_poles: bool = False,
):
    """Scalar MaxEnt of a Green's function with total spectral weight c1 (estimated from the tail); returns
    (omega, A) with A normalised to the same weight.  ``err_iw`` is the absolute (complex-component) noise std on
    f(i w_n); it is propagated to G(tau) as err_iw * sqrt(2 n) / beta (white-noise estimate).
    Cross-check only: the window ``w_range`` must contain essentially all the weight."""
    from triqs_maxent import HyperbolicOmegaMesh, LogAlphaMesh, TauMaxEnt

    wn = np.asarray(wn, float)
    f_iw = np.asarray(f_iw, complex) - static
    tau, g, (c1, _) = iw_to_tau(beta, wn, f_iw, n_tau=n_tau)
    tm = TauMaxEnt(cost_function=cost_function, probability="normal")
    tm.omega = HyperbolicOmegaMesh(omega_min=w_range[0], omega_max=w_range[1], n_points=n_w)
    tm.set_G_tau_data(tau[1:-1], g[1:-1] / abs(c1))
    tm.set_error(max(err_iw, 1e-12) * np.sqrt(2 * len(wn)) / beta / abs(c1) * np.ones(len(tau) - 2))
    tm.alpha = LogAlphaMesh(alpha_min=alpha_range[0], alpha_max=alpha_range[1], n_points=n_alpha)
    res = tm.run()
    A = res.get_A_out(analyzer)
    om, A = np.asarray(tm.omega), np.asarray(A) * abs(c1)
    if as_poles:
        return density_to_poles(om, A, static)
    return om, A


def density_to_poles(w, A, static=0.0) -> PoleExpansion:
    """A spectral density A(e) >= 0 on the nodes ``w`` as a pole expansion (poles at the nodes, residues A * cell size),
    so that it can be evaluated at w + i eta or fed to ``spectral_from_sigma`` like the other methods."""
    w = np.asarray(w, float)
    r = np.clip(np.asarray(A, float), 0.0, None) * np.gradient(w)
    return PoleExpansion(w, r, static, {"n_poles": int(np.count_nonzero(r))})


# --------------------------------------------------------------------------------------------------------------
# real-axis self-energy -> Matsubara (round trips, tests)
# --------------------------------------------------------------------------------------------------------------


def sigma_real_to_matsubara(w, sigma_real, wn, static=0.0) -> np.ndarray:
    """Exact Matsubara values of the function with spectral density rho = -Im sigma_real/pi on the grid ``w``
    (treated as weights rho*dw on grid points): f(i wn) = static + sum_j rho_j dw / (i wn - w_j).
    Scalar sigma_real (nw,) only; the grid should be uniform."""
    w = np.asarray(w, float)
    rho = -np.asarray(sigma_real).imag / np.pi
    dw = w[1] - w[0]
    out = np.empty(len(wn), complex)
    for i0 in range(0, len(wn), 64):
        c = 1.0 / (1j * np.asarray(wn)[i0 : i0 + 64, None] - w[None, :])
        out[i0 : i0 + 64] = c @ (rho * dw)
    return out + static


def kk_on_axis(w, sigma_real, eta: float, static=0.0) -> np.ndarray:
    """The Kramers-Kronig consistent function built from -Im sigma_real on ``w``, evaluated at w + i eta
    (same discretisation as sigma_real_to_matsubara)."""
    w = np.asarray(w, float)
    rho = -np.asarray(sigma_real).imag / np.pi
    dw = w[1] - w[0]
    out = np.empty(len(w), complex)
    for i0 in range(0, len(w), 256):
        z = w[i0 : i0 + 256] + 1j * eta
        out[i0 : i0 + 256] = (1.0 / (z[:, None] - w[None, :])) @ (rho * dw)
    return out + static


# --------------------------------------------------------------------------------------------------------------
# lattice spectral functions from a real-axis self-energy
# --------------------------------------------------------------------------------------------------------------


def spectral_from_sigma(
    sigma_real,
    model,
    mu: float,
    H_mf,
    w,
    eta: float = 0.0,
    *,
    n_k: int = 6,
    k_points: dict | None = None,
    gamma_c: float = 0.0,
    chunk: int = 200,
) -> dict:
    """Real-axis lattice spectral functions of G(k, w) = [w + i eta + mu - H(k) - H_mf - Sigma - Sigma_c]^-1,
    Sigma only on the f block (orbitals 8..11 of the 12 x 12 matrix), Sigma_c = -i gamma_c on the 8 c orbitals.

    sigma_real : (nw,) scalar f self-energy (all four f orbitals alike) or (nw, 4, 4) matrix, on the grid ``w``.
                 It must contain whatever static part the caller keeps in Sigma; ``H_mf`` must then not contain it
                 again.  (xca: the static part, Hartree U (N-1) n included, sits in Sigma and H_mf has no U term.
                 tbg-ipt: its ``sig`` has no static part and the Hartree shift U (NF-1) n sits in ``hstat`` = H_mf
                 + U (NF-1) n P_f, so pass that sum as H_mf.)
    model      : object with ``hk(ks) -> (nk, 12, 12)`` and ``kmesh(n) -> (ks, weights)``.
    k_points   : dict name -> (kx, ky) for A(k, w); default {"Gamma": (0, 0)}.  If the model has ``special_points()``
                 returning such a dict (e.g. Gamma_M, K_M, M_M) it is merged in.
    Returns dict: w, A_f (per f orbital, -Im tr G_ff / (4 pi)), A_c (per c orbital), A_tot (sum over the 12 orbitals),
    Gloc_f (nw, 4, 4) local f Green's function, and A_k[name] = dict(f=, c=, tot=) analogously (tot is the trace).
    Cost: one batched 12 x 12 inverse per (k, w).
    """
    w = np.asarray(w, float)
    nw = len(w)
    sigma_real = np.asarray(sigma_real, complex)
    sig_f = np.zeros((nw, 4, 4), complex)
    if sigma_real.ndim == 1:
        sig_f[:] = sigma_real[:, None, None] * np.eye(4)
    else:
        sig_f[:] = sigma_real
    H_mf = np.asarray(H_mf)
    ks, wk = model.kmesh(n_k)
    wk = np.asarray(wk, float) / np.sum(wk)
    Hk = np.asarray(model.hk(np.asarray(ks))) + H_mf[None]
    z = w + 1j * eta + mu
    sig_full = np.zeros((nw, 12, 12), complex)
    sig_full[:, :8, :8] = -1j * gamma_c * np.eye(8)
    sig_full[:, 8:, 8:] = sig_f

    def green(H):
        out = np.empty((nw, 12, 12), complex)
        for s in range(0, nw, chunk):
            e = slice(s, min(nw, s + chunk))
            Z = z[e, None, None] * np.eye(12)[None] - H[None] - sig_full[e]
            out[e] = np.linalg.inv(Z)
        return out

    Gloc = np.zeros((nw, 12, 12), complex)
    for ik in range(len(Hk)):
        Gloc += wk[ik] * green(Hk[ik])
    pts = {"Gamma": (0.0, 0.0)}
    if hasattr(model, "special_points"):
        pts.update(model.special_points())
    if k_points:
        pts.update(k_points)
    A_k = {}
    for name, k in pts.items():
        Gk = green(np.asarray(model.hk(np.array([k], float)))[0] + H_mf)
        diag = -np.einsum("wii->wi", Gk).imag / np.pi
        A_k[name] = {"f": diag[:, 8:].mean(1), "c": diag[:, :8].mean(1), "tot": diag.sum(1)}
    diag = -np.einsum("wii->wi", Gloc).imag / np.pi
    return {
        "w": w,
        "A_f": diag[:, 8:].mean(1),
        "A_c": diag[:, :8].mean(1),
        "A_tot": diag.sum(1),
        "Gloc_f": Gloc[:, 8:, 8:],
        "A_k": A_k,
    }
