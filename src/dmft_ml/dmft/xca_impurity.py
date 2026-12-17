"""Impurity solver: bold hybridisation expansion (NCA / OCA) with ``triqs_xca``.

How xca is used here (read from the installed ``triqs_xca.BlockSparseSolver``, TRIQS 4.0):

* ``BlockSparseSolver(H_loc, beta, w_max, eps, gf_struct, conserved_operators=...)`` takes the **whole local
  Hamiltonian** (quadratic ``eloc`` and quartic ``U``), so ``eloc`` needs no special treatment.
* The hybridisation is passed as ``S.Delta_tau``, a ``BlockGf`` on the DLR imaginary-time nodes (TRIQS convention
  ``Delta(tau) = -sum_k |V_k|^2 exp(-e_k tau) / (1 + exp(-beta e_k))`` for ``0 < tau < beta``, i.e. negative).
  Blocks may be full matrices (off-diagonal hybridisation).
* ``S.solve(order, tol, maxiter, mix, hyb_comp, ...)`` iterates the pseudo-particle Dyson equation (returns None) and
  then evaluates the single-particle Green's function ``S.G_tau`` (BlockGf on the same DLR tau nodes).  There is no
  self-energy output: Sigma is obtained here from the Dyson equation of the real fermion.
* Cost is dominated by the pseudo-particle self-energy diagrams (order 1: NCA, order 2: OCA).  Parallelism is MPI only
  (diagram loops are scattered over ranks); there is no OpenMP threading in the diagram code.

All ``triqs`` imports are inside functions so that this module imports without TRIQS.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .types import ImpurityProblem, ImpuritySolver, ImpurityResult


# --------------------------------------------------------------------------------------------------
# DLR helpers (pure numpy except for the pole positions)
# --------------------------------------------------------------------------------------------------
def dlr_poles(beta: float, eps: float, w_max: float) -> np.ndarray:
    """Real DLR pole positions (meV) used by xca for ``(beta, eps, w_max)`` (Fermion, not symmetrised)."""
    from triqs.gfs import MeshDLR

    m = MeshDLR(beta=beta, statistic="Fermion", eps=eps, w_max=w_max, symmetrize=False)
    return np.array(m.dlr_freq, dtype=float) / beta


def _fermi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 - np.tanh(0.5 * x))


def kernel_tau(tau: np.ndarray, poles: np.ndarray, beta: float) -> np.ndarray:
    """K[j, x] = -exp(-w_x tau_j) / (1 + exp(-beta w_x)) (stable), the DLR kernel for 0 < tau < beta."""
    t = np.asarray(tau)[:, None]
    w = np.asarray(poles)[None, :]
    # 1/(1+e^{-bw}) = f(-bw);  for w < 0 use -e^{w(beta - t)} f(bw) = -e^{-wt}/(1+e^{-bw}) to avoid overflow
    with np.errstate(over="ignore", invalid="ignore"):
        pos = -np.exp(-w * t) * _fermi(-beta * w)
        neg = -np.exp(w * (beta - t)) * _fermi(beta * w)
    return np.where(w >= 0, pos, neg)


def _hermitize(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + np.swapaxes(a.conj(), -1, -2))


def fit_hybridisation_tail(wn: np.ndarray, delta: np.ndarray, frac: float = 0.15, nmom: int = 2) -> tuple:
    """Fit delta(i w) = sum_k M_k/(i w)^k, k = 1..nmom, on the highest ``frac`` of the frequencies. Returns (M1, ..., M_nmom).

    M1 = sum_k V V^dagger is the total hybridisation weight; it fixes the jump of Delta(tau) at tau = 0.
    """
    n = len(wn)
    k0 = max(0, int(n * (1.0 - frac)))
    w = wn[k0:]
    iw = 1j * w
    basis = np.stack([1.0 / iw**k for k in range(1, nmom + 1)], axis=1)  # (m, nmom)
    d = delta[k0:].reshape(len(w), -1)
    coef, *_ = np.linalg.lstsq(basis, d, rcond=None)
    shp = delta.shape[1:]
    return tuple(_hermitize(coef[k].reshape(shp)) for k in range(nmom))


def fit_hybridisation_dlr(
    beta: float,
    wn: np.ndarray,
    delta_iw: np.ndarray,
    eps: float,
    w_max: float,
    tail_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """DLR coefficients of the hybridisation, Delta(i w) = sum_x c_x / (i w - w_x). Returns (poles, c, info).

    Interpolation on the DLR Matsubara nodes of xca (integer indices n in [-n_max, n_max], ``MeshDLRImFreq``): the
    values at the nodes are taken from the data (negative frequencies from delta(-i w) = delta(i w)^dagger) and the
    coefficients follow from ``make_gf_dlr`` (well conditioned by construction of the DLR).

    High-frequency tail: if the data end below the largest node (n_max ~ 250 for beta w_max = 400), the missing node
    values are taken from the tail model M1/(i w) + M2/(i w)^2 + M3/(i w)^3, fitted to the top ``tail_frac`` of the data
    (M1 = sum_k V V^dagger fixes the jump of Delta(tau) at 0).  ``info`` reports how many nodes were extrapolated, the
    fitted moments, and the residual of the fit on all supplied frequencies (``fit_max_abs_err``)."""
    from triqs.gfs import Gf, MeshDLRImFreq, make_gf_dlr

    n_data = len(wn)
    shp = delta_iw.shape[1:]
    mesh = MeshDLRImFreq(beta=beta, statistic="Fermion", w_max=w_max, eps=eps, symmetrize=False)
    idx = np.array([p.index for p in mesh])
    mom = fit_hybridisation_tail(wn, delta_iw, tail_frac, nmom=3)
    m1 = mom[0]
    vals = np.zeros((len(idx),) + shp, dtype=complex)
    n_extra = 0
    for i, n in enumerate(idx):
        k = n if n >= 0 else -n - 1  # positive-frequency index
        if k < n_data:
            v = delta_iw[k]
        else:
            w = (2 * k + 1) * np.pi / beta
            v = sum(m / (1j * w) ** (k + 1) for k, m in enumerate(mom))
            n_extra += 1
        vals[i] = v if n >= 0 else v.conj().T
    g = Gf(mesh=mesh, target_shape=list(shp))
    g.data[:] = vals
    gd = make_gf_dlr(g)
    poles = np.array(gd.mesh.dlr_freq, dtype=float) / beta
    c = _hermitize(np.array(gd.data))
    fit = np.einsum("nx,xab->nab", 1.0 / (1j * wn[:, None] - poles[None, :]), c)
    err = np.abs(fit - delta_iw)
    info = {
        "n_dlr": int(len(poles)),
        "n_nodes_extrapolated": int(n_extra),
        "fit_max_abs_err": float(err.max()),
        "fit_max_abs_err_rel": float(err.max() / max(np.abs(delta_iw).max(), 1e-300)),
        "fit_max_abs_err_top10pct": float(err[int(0.9 * n_data) :].max()),
        "fit_at_wn0_err": float(err[0].max()),
        "sum_c_minus_M1": float(np.abs(c.sum(0) - m1).max()),
        "M1_norm": float(np.abs(m1).max()),
        "wn_max_over_w_max": float(wn[-1] / w_max),
        "c_abs_max": float(np.abs(c).max()),
    }
    return poles, c, info


def delta_tau_from_coefficients(tau: np.ndarray, poles: np.ndarray, c: np.ndarray, beta: float) -> np.ndarray:
    """Delta(tau_j) = sum_x K(tau_j, w_x) c_x, shape (nt, m, m)."""
    return np.einsum("jx,xab->jab", kernel_tau(tau, poles, beta), c)


def g_iw_from_tau_data(beta: float, wn: np.ndarray, g_tau_block, eps: float, w_max: float):
    """G(i w) on positive Matsubara frequencies from a ``Gf`` on the DLR tau nodes, via its DLR coefficients.

    Returns (g_iw (n, m, m), poles, coefficients, gdlr_data_check)."""
    from triqs.gfs import make_gf_dlr

    gd = make_gf_dlr(g_tau_block)
    poles = np.array(gd.mesh.dlr_freq, dtype=float) / beta
    c = np.array(gd.data)
    g_iw = np.einsum("nx,xab->nab", 1.0 / (1j * wn[:, None] - poles[None, :]), c)
    return g_iw, poles, c


# --------------------------------------------------------------------------------------------------
# options
# --------------------------------------------------------------------------------------------------
@dataclass
class XcaOptions:
    """Numerical parameters. Energies in meV."""

    eps: float = 1e-8  # DLR accuracy
    w_max: float | None = None  # DLR cutoff (meV); None: estimated, see ``auto_w_max``
    tol: float = 1e-6  # pseudo-particle self-consistency (max |dG|)
    maxiter: int = 60
    mix: float = 1.0
    hyb_comp: bool = True  # AAA/adapol compression of Delta (used for order >= 2 only; xca ignores it for NCA)
    hyb_tol: float | None = None
    drop_tol: float = 1e-6  # warn if the dropped part of delta (relative) exceeds this, see ``prepare_sectors``
    valley_groups: tuple = ((0, 1), (2, 3))  # orbital indices of the two valleys (4x4 case; ASSUMED ordering)
    conserved: str = "number"  # 'automatic' | 'number' (N_up, N_dn) | 'valley' (N per spin and valley; needs delta block diagonal in (0,1),(2,3)) | 'flavours' (every n_a; needs diagonal delta) | 'none' (dense evaluator)
    normalization: str = "classic"
    verbose: bool = False


def auto_w_max(beta: float, U: float, eloc: np.ndarray, wn: np.ndarray, delta_iw: np.ndarray, eps: float) -> float:
    """Heuristic DLR cutoff (meV): large enough for the thermally relevant many-body spectrum and the bath.

    max of  (a) ln(1/eps)/beta + 5 (thermal Boltzmann cutoff),
            (b) 0.75 * spread of atomic energies over particle number N (measured: w_max = 0.67 spread gives 1e-9 in G),
            (c) 2 * bath energy scale sqrt(|M2/M1|)  and the largest |eloc| eigenvalue.
    The convergence in w_max must be checked."""
    nf = 2 * eloc.shape[0]
    ev = np.sort(np.linalg.eigvalsh(eloc))
    ev8 = np.concatenate([ev, ev])
    e_n = []
    for n in range(nf + 1):
        e_n.append(ev8[:n].sum() + U * n * (n - 1) / 2.0)
    spread = max(e_n) - min(e_n)
    m1, m2 = fit_hybridisation_tail(wn, delta_iw)[:2]
    s1, s2 = np.abs(np.trace(m1).real), np.abs(np.trace(m2).real)
    scale_b = np.sqrt(s2 / s1) if s1 > 0 else 0.0
    return float(max(np.log(1 / eps) / beta + 5.0, 0.75 * spread, 2.0 * scale_b, 1.5 * np.abs(ev).max()))


# --------------------------------------------------------------------------------------------------
# core solver (generic number of orbitals per spin)
# --------------------------------------------------------------------------------------------------
def build_hloc(eloc: np.ndarray, U: float):
    """TRIQS operator ``sum_s sum_ab eloc_ab c^dag_{s a} c_{s b} + U sum_{a<b} n_a n_b`` and ``gf_struct`` (up, dn)."""
    from triqs.operators import c, c_dag, n

    norb = eloc.shape[0]
    spins = ("up", "dn")
    h = 0 * n("up", 0)
    for s in spins:
        for a in range(norb):
            for b in range(norb):
                if eloc[a, b] != 0:
                    h = h + complex(eloc[a, b]) * c_dag(s, a) * c(s, b)
    flav = [(s, a) for s in spins for a in range(norb)]
    for i in range(len(flav)):
        for j in range(i + 1, len(flav)):
            h = h + U * n(*flav[i]) * n(*flav[j])
    gf_struct = [(s, norb) for s in spins]
    return h, gf_struct


def _conserved_ops(kind: str, norb: int):
    from triqs.operators import n

    if kind == "automatic":
        return "automatic"
    if kind == "none":
        return []
    if kind == "number":
        return [sum((n("up", a) for a in range(norb)), 0 * n("up", 0)), sum((n("dn", a) for a in range(norb)), 0 * n("up", 0))]
    if kind == "valley":  # N per (spin, valley); valley groups = orbital indices (0,1) and (2,3) (assumed ordering)
        groups = [(0, 1), (2, 3)] if norb == 4 else [tuple(range(norb))]  # unused otherwise (prepare_sectors raises)
        return [sum((n(s, a) for a in g), 0 * n("up", 0)) for s in ("up", "dn") for g in groups]
    if kind == "flavours":
        return [n(s, a) for s in ("up", "dn") for a in range(norb)]
    raise ValueError(kind)



def prepare_sectors(eloc: np.ndarray, delta_iw: np.ndarray, opts: "XcaOptions"):
    """Choose the symmetry sectors of the impurity and rotate/trim the problem accordingly.

    ``opts.conserved``:
      'flavours'  256 scalar sectors (for 8 flavours). The problem is rotated into the eigenbasis of eloc and the
                  off-diagonal elements of delta in that basis are DROPPED (approximation; exact if none exist).
      'valley'    N conserved per (spin, valley), 81 sectors. eloc is diagonalised inside each valley block, delta
                  elements between the valleys are DROPPED (exact if there are none).
      'number'    N_up, N_dn only; 'automatic' (TRIQS autopartition of H_loc); 'none' (dense): no rotation, nothing dropped.
    Returns (eloc', delta', Q, info) with Q the unitary of the rotation (c = Q c'), eloc = Q eloc' Q^dagger.
    ``info`` records ``dropped_rel`` = max|dropped elements of delta| / max|kept elements of delta| over all frequencies
    and ``eloc_dropped`` (largest dropped eloc element, meV); a warning is issued above ``opts.drop_tol``."""
    import warnings

    norb = eloc.shape[0]
    kind = opts.conserved
    info = {"sectors": kind}
    if kind not in ("flavours", "valley"):
        return eloc, delta_iw, np.eye(norb, dtype=complex), info
    if kind == "flavours":
        groups = [tuple(range(norb))]
        keep = np.eye(norb, dtype=bool)
    else:
        if norb != 4:
            raise ValueError("conserved='valley' is defined for the 4-orbital (2 orbitals x 2 valleys) problem only")
        groups = [tuple(g) for g in opts.valley_groups]
        keep = np.zeros((norb, norb), bool)
        for g in groups:
            for a in g:
                for b in g:
                    keep[a, b] = True
    # eloc: inter-group elements must vanish for 'valley' (reported); diagonalise within each group
    q = np.zeros((norb, norb), dtype=complex)
    e_drop = 0.0
    for g in groups:
        gi = list(g)
        w, v = np.linalg.eigh(eloc[np.ix_(gi, gi)])
        q[np.ix_(gi, gi)] = v
    e_rot = q.conj().T @ eloc @ q
    if kind == "valley":
        e_drop = float(np.abs(e_rot[~keep]).max()) if (~keep).any() else 0.0
        e_new = np.where(keep, e_rot, 0.0)
        # inside a group the eigenbasis is diagonal; 'valley' keeps the group blocks of delta as they are
    else:
        e_drop = float(np.abs(e_rot - np.diag(np.diag(e_rot))).max())
        e_new = np.diag(np.diag(e_rot))
    d_rot = np.einsum("ai,nab,bj->nij", q.conj(), delta_iw, q)
    d_new = np.where(keep[None], d_rot, 0.0)
    kept_max = max(float(np.abs(d_rot[:, keep]).max()), 1e-300)
    dropped = float(np.abs(d_rot[:, ~keep]).max()) if (~keep).any() else 0.0
    info.update(dropped_rel=dropped / kept_max, dropped_abs=dropped, eloc_dropped=e_drop)
    if info["dropped_rel"] > opts.drop_tol or e_drop > opts.drop_tol * max(np.abs(eloc).max(), 1.0):
        warnings.warn(
            f"xca_impurity: conserved='{kind}' drops delta elements of relative size {info['dropped_rel']:.2e} "
            f"(eloc: {e_drop:.1e} meV): the result is an approximation",
            stacklevel=3,
        )
    return e_new, d_new, q, info


def solve_core(
    beta: float,
    U: float,
    eloc: np.ndarray,
    wn: np.ndarray,
    delta_iw: np.ndarray,
    order: int = 1,
    opts: XcaOptions | None = None,
    seed=None,
    delta_tau_override=None,
) -> dict:
    """Solve the spin-degenerate impurity with ``norb`` orbitals per spin (``2 norb`` flavours).

    Returns a dict with g_iw, sigma_iw, dm, docc, converged, seed, info, plus the DLR-fitted hybridisation."""
    from triqs.gfs import MeshDLRImTime  # noqa: F401  (import check)
    from triqs_xca import BlockSparseSolver

    t_all = time.time()
    opts = opts or XcaOptions()
    norb = eloc.shape[0]
    eloc = _hermitize(np.asarray(eloc, dtype=complex))
    wn = np.asarray(wn, dtype=float)
    eloc, delta_iw, Q, sec_info = prepare_sectors(eloc, delta_iw, opts)
    info: dict = {"order": order, "norb": norb, "beta": beta, "U": U, **sec_info}
    w_max = opts.w_max if opts.w_max is not None else auto_w_max(beta, U, eloc, wn, delta_iw, opts.eps)
    info["w_max"] = w_max
    info["eps"] = opts.eps
    info["lambda"] = beta * w_max

    h_loc, gf_struct = build_hloc(eloc, U)
    t0 = time.time()
    S = BlockSparseSolver(
        h_loc, beta, w_max, opts.eps, gf_struct, conserved_operators=_conserved_ops(opts.conserved, norb), verbose=False
    )
    info["t_setup_atomdiag"] = time.time() - t0
    ad = S.atom_diag
    info["n_subspaces"] = int(ad.n_subspaces)
    info["max_subspace_dim"] = int(max(ad.get_subspace_dim(i) for i in range(ad.n_subspaces)))
    info["n_dlr"] = len(S.mesh_tau)

    # hybridisation on the DLR tau nodes
    tau = np.array([float(t) for t in S.mesh_tau])
    t0 = time.time()
    if delta_tau_override is not None:
        dtau = delta_tau_override(tau)
        info["hyb_fit"] = {"override": True}
    else:
        poles, c, fitinfo = fit_hybridisation_dlr(beta, wn, delta_iw, opts.eps, w_max)
        dtau = delta_tau_from_coefficients(tau, poles, c, beta)
        info["hyb_fit"] = fitinfo
    info["t_hyb_fit"] = time.time() - t0
    for _, blk in S.Delta_tau:
        blk.data[:] = dtau

    # warm start
    if seed is not None and seed.get("sig") == _signature(S, norb):
        # match pseudo-particle blocks by name and shape (the block order need not be the same in two solves)
        blocks = [(g, seed["G"].get(bn)) for bn, g in S.G]
        if all(o is not None and o.shape == g.data.shape for g, o in blocks):
            for g, o in blocks:
                g.data[:] = o
            S.eta = seed["eta"]
            info["warm_start"] = True

    t0 = time.time()
    tol = opts.tol
    S.solve(
        order,
        tol=tol,
        maxiter=opts.maxiter,
        mix=opts.mix,
        hyb_tol=opts.hyb_tol,
        hyb_comp=opts.hyb_comp,
        normalization=opts.normalization,
        verbose=opts.verbose,
    )
    info["t_solve"] = time.time() - t0
    info["ppsc_iterations"] = int(S.n_ppsc_iter)
    info["diff_G"] = float(S.diff_G)
    converged = bool(S.diff_G < tol)

    # single-particle quantities: both spins should agree (spins identical)
    g_up = S.G_tau["up"]
    g_dn = S.G_tau["dn"]
    info["spin_asymmetry_tau"] = float(np.abs(g_up.data - g_dn.data).max())
    g_iw_u, poles_g, c_u = g_iw_from_tau_data(beta, wn, g_up, opts.eps, w_max)
    g_iw_d, _, c_d = g_iw_from_tau_data(beta, wn, g_dn, opts.eps, w_max)
    g_iw = 0.5 * (g_iw_u + g_iw_d)
    c_g = 0.5 * (c_u + c_d)
    # density matrix <f^dag_b f_a> = -G_ab(beta^-) = sum_x c_x[a,b] f(w_x);   dm[a, b] = <f^dag_b f_a>
    dm = np.einsum("x,xab->ab", _fermi(beta * poles_g), c_g)
    info["g_sum_rule_err"] = float(np.abs(c_g.sum(0) - np.eye(norb)).max())  # sum_x c_x = 1 (G ~ 1/(i w))
    info["dm_herm_err"] = float(np.abs(dm - dm.conj().T).max())
    dm = _hermitize(dm)

    # hybridisation as seen by the solver (the DLR fit); Sigma by Dyson
    if delta_tau_override is None:
        delta_fit = np.einsum("nx,xab->nab", 1.0 / (1j * wn[:, None] - poles[None, :]), c)
    else:
        delta_fit = delta_iw
    eye = np.eye(norb)
    ginv = np.linalg.inv(g_iw)
    sigma = 1j * wn[:, None, None] * eye - eloc[None] - delta_fit - ginv
    # rotate back to the input basis (identity unless conserved in ('flavours', 'valley'))
    if sec_info["sectors"] in ("flavours", "valley"):
        rot = lambda a: np.einsum("ai,nij,bj->nab", Q, a, Q.conj())  # noqa: E731
        g_iw, sigma, delta_fit = rot(g_iw), rot(sigma), rot(delta_fit)
        dm = Q @ dm @ Q.conj().T
        c_g = np.einsum("ai,xij,bj->xab", Q, c_g, Q.conj())

    # double occupation sum_{a<b} <n_a n_b>
    from triqs.operators import n

    flav = [(s, a) for s in ("up", "dn") for a in range(norb)]
    op = 0 * n("up", 0)
    for i in range(len(flav)):
        for j in range(i + 1, len(flav)):
            op = op + n(*flav[i]) * n(*flav[j])
    docc = float(np.real(S.expectation_value(op)))

    out_seed = {"sig": _signature(S, norb), "G": {b: np.array(g.data) for b, g in S.G}, "eta": float(S.eta)}
    info["t_total"] = time.time() - t_all
    return {
        "g_iw": g_iw,
        "sigma_iw": sigma,
        "dm": dm,
        "docc": docc,
        "converged": converged,
        "seed": out_seed,
        "info": info,
        "delta_fit_iw": delta_fit,
        "g_tau": (tau, np.array(g_up.data)),
        "solver": S,
    }


def _signature(S, norb):
    return (int(S.atom_diag.n_subspaces), len(S.mesh_tau), norb, round(float(S.beta), 12))


# --------------------------------------------------------------------------------------------------
# public interface (types.py)
# --------------------------------------------------------------------------------------------------
def solve_xca(problem: ImpurityProblem, opts: XcaOptions | None = None, **kwargs) -> ImpurityResult:
    """``ImpurityProblem -> ImpurityResult`` with xca at ``problem.order`` (1 = NCA, 2 = OCA).

    Sigma is obtained from the Dyson equation of the real fermion with the xca G(tau) (see module docstring);
    its accuracy is limited at high frequency by the DLR accuracy: error ~ eps_G * w^2."""
    opts = opts or XcaOptions(**kwargs)
    assert problem.eloc.shape == (4, 4) and problem.delta_iw.shape[1:] == (4, 4)
    r = solve_core(problem.beta, problem.U, problem.eloc, problem.wn, problem.delta_iw, problem.order, opts, problem.seed)
    return ImpurityResult(
        g_iw=r["g_iw"],
        sigma_iw=r["sigma_iw"],
        dm=r["dm"],
        converged=r["converged"],
        docc=r["docc"],
        seed=r["seed"],
        info=r["info"],
    )


def make_solver(**opts) -> ImpuritySolver:
    """Return an ``ImpuritySolver`` (callable) with fixed numerical options, e.g. ``make_solver(eps=1e-8, w_max=600)``."""
    o = XcaOptions(**opts)

    def solver(problem: ImpurityProblem) -> ImpurityResult:
        return solve_xca(problem, o)

    return solver
