"""Matsubara-axis DMFT + Hartree loop for the THF model with a pluggable impurity solver.

Matsubara analogue of tbg-ipt's real-axis loop (external/tbg-ipt/src/dmft_ipt.py). Symmetric phase, spin degenerate,
fixed total filling nu (counted from charge neutrality, -4..4, per moire cell, both spins:
nu = 2 * (tr dm - 6) with dm the 12 x 12 density matrix of ONE spin species). Energies in meV, beta in 1/meV.

CONVENTIONS (the xca solver and the continuation rely on these)
---------------------------------------------------------------
Density matrix: dm_ab = <c_b^+ c_a> (same as tbg-ipt and types.py), basis [c G3 (4), c G1+G2 (4), f (4)].

Lattice Green function of one spin species, only the f block carries a self-energy::

    G(k, iw)^-1 = iw + mu - H0(k) - H_mf - P_f Sigma_f(iw) P_f^T      (- (-i Gamma_c) on c, optional, default 0)

* ``Model.mean_field(dm)`` (H_mf) is the Hartree part of everything EXCEPT the on-site f repulsion U, plus the constant
  f level -3.5 U (= -U (N_f - 1)/2 for N_f = 8) that turns U sum_{a<b} (n_a - 1/2)(n_b - 1/2) into
  U sum_{a<b} n_a n_b. For the ``lmf`` terms: f: -3.5 U + W nu_c, c: W nu_f + V nu_c.
* ``Sigma_f`` is the FULL self-energy of the impurity H_imp = eloc + U sum_{a<b} n_a n_b, including its static
  (Hartree) part: Sigma_f(iw -> inf) = 7 U n for a flavour-diagonal f filling n per flavour. There is NO extra
  U (N-1) n shift in this module (tbg-ipt adds U (N-1) n_f to the lattice static term because its IPT Sigma has the
  Hartree part removed; the net lattice f level is -3.5 U + 7 U n in both).
* Impurity: ``eloc = <H0_ff(k)>_k + H_mf,ff - mu`` (4 x 4, hermitian; includes -3.5 U and mu, excludes any Sigma).
  ``delta(iw) = iw - eloc - Sigma_f(iw) - G_loc,f(iw)^-1`` (4 x 4), delta -> 0 as 1/iw, delta(-iw) = delta(iw)^+.
  The solver gets eloc, delta and returns Sigma (full) and dm (f block, ``dm_ab = <f_b^+ f_a>``, one spin).
* The Hartree field (H_mf) is built from the LATTICE density matrix (mixed), not from the impurity one; they
  agree at convergence. The mu search is done at fixed H_mf, Sigma (like tbg-ipt).

Density from Matsubara sums, tail: with h_inf(k) = H0(k) + H_mf - mu + Sigma_inf (Sigma_inf = hermitian part of
Sigma at the last frequency; Sigma(iw) - Sigma_inf = O(1/w) and purely "imaginary")::

    dm(k) = f_FD(h_inf(k)) + T sum_{w_n > 0} [ G + G^+ - G_inf - G_inf^+ ],   G_inf = (iw - h_inf)^-1,

exact at Sigma = const; the remainder falls as w^-4 per term (error ~ T N^-3). The tail of the optional c broadening
Gamma_c is only 1/w^2 convergent (use Gamma_c = 0 except for the tbg-ipt comparison).

Save format (one npz per filling): see ``save_point``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .types import KB, F, ImpurityProblem, ImpuritySolver, matsubara

# ----------------------------------------------------------------------------------------------------------------
# Model protocol
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class Model:
    """What the loop needs from the lattice model (``thf_strain`` provides these).

    hk(ks, strain=None) -> (nk, 12, 12);  kmesh(n, strain=None) -> (ks (nk, 2), weights (nk,));
    mean_field(dm (12, 12) of one spin, terms=("lmf",)) -> (12, 12) H_mf as described in the module docstring.
    """

    hk: Callable
    kmesh: Callable
    mean_field: Callable
    U: float = 57.95
    name: str = "model"
    strain: object = None
    terms: tuple = ("lmf",)
    meta: dict = field(default_factory=dict)


_TBG_SRC = Path(__file__).resolve().parents[3] / "external" / "tbg-ipt" / "src"


def tbg_ipt_model(params_json: str | None = None) -> Model:
    """Adapter around tbg-ipt's unstrained code (SBhamiltonian, sample_BZ_direct, mean_field_terms with ``lmf``).

    ``thf.py`` reads IPT_PARAMS / IPT_TERMS / IPT_U from the environment when first imported; give ``params_json`` (a
    path) before the first import, otherwise the defaults (theta 1.05, w0/w1 0.8, xi 10 nm, eps 6) apply.
    ``kmesh(n)`` is tbg-ipt's ``sample_BZ_direct(n)`` (n = 6 gives 127 k points); weights are normalised to 1.
    """
    import os

    if params_json and "thf" not in sys.modules:
        os.environ["IPT_PARAMS"] = str(params_json)
    if str(_TBG_SRC) not in sys.path:
        sys.path.insert(0, str(_TBG_SRC))
    import thf

    h0 = thf.SBhamiltonian(terms=frozenset())

    def hk(ks, strain=None):
        assert strain is None, "tbg-ipt model is unstrained"
        return np.array([h0(*k) for k in ks])

    def kmesh(n, strain=None):
        assert strain is None
        ks, w = thf.sample_BZ_direct(n)
        return ks, w / w.sum()

    def mean_field(dm, terms=("lmf",)):
        return thf.mean_field_terms({"up": dm, "down": dm}, "up", terms=frozenset(terms))

    return Model(
        hk,
        kmesh,
        mean_field,
        U=float(thf.U),
        name="tbg-ipt-unstrained",
        meta={"params_file": thf.PARAMS_FILE},
    )


def symmetric_dm(nu: float) -> np.ndarray:
    """Flavour-diagonal start: c half filled, f at 1/2 + nu/8."""
    return np.diag([0.5] * 8 + [0.5 + nu / 8] * 4).astype(complex)


# ----------------------------------------------------------------------------------------------------------------
# Lattice sums on the Matsubara axis
# ----------------------------------------------------------------------------------------------------------------


class MatsubaraLattice:
    """k sums of G(k, iw) on positive Matsubara frequencies; H0(k) is stored once."""

    def __init__(
        self,
        model: Model,
        nk_param: int,
        beta: float,
        nw: int,
        gamma_c: float = 0.0,
        chunk: int = 64,
    ):
        self.model, self.beta, self.nw, self.gamma_c = model, beta, nw, gamma_c
        self.ks, wk = model.kmesh(nk_param, model.strain)
        self.wk = np.asarray(wk, float) / np.sum(wk)
        self.H0k = np.asarray(model.hk(self.ks, model.strain), complex)
        self.wn = matsubara(beta, nw)
        self.chunk = chunk
        self.H0_ff = np.einsum("k,kab->ab", self.wk, self.H0k[:, F, F])  # <H0_ff>_k
        self.nk = len(self.ks)

    def sums(self, mu, hmf, sigma_f, want_gloc=False):
        """Return dict(dm (12,12), nu, gloc_f (nw,4,4), gloc_diag (nw,12) if want_gloc).

        sigma_f: (nw, 4, 4) full f self-energy. Cost: one batched 12 x 12 inversion per (k, w).
        """
        beta, wn, nw = self.beta, self.wn, self.nw
        T = 1.0 / beta
        sinf = 0.5 * (sigma_f[-1] + sigma_f[-1].conj().T)
        hinf = self.H0k + (hmf - mu * np.eye(12))[None]
        hinf[:, F, F] += sinf[None]
        eps, vec = np.linalg.eigh(hinf)  # (nk,12), (nk,12,12)
        occ = 1.0 / (np.exp(np.clip(beta * eps, -700, 700)) + 1.0)
        dm_k = np.einsum("kam,km,kbm->kab", vec, occ, vec.conj())
        base = self.H0k + (hmf - mu * np.eye(12))[None]
        gloc_f = np.zeros((nw, 4, 4), complex)
        gdiag = np.zeros((nw, 12), complex) if want_gloc else None
        tail = np.zeros((self.nk, 12, 12), complex)
        eye = np.eye(12)
        for s in range(0, nw, self.chunk):
            e = slice(s, min(s + self.chunk, nw))
            z = 1j * wn[e]
            m = np.broadcast_to(z[None, :, None, None] * eye, (self.nk, len(z), 12, 12)).copy()
            m -= base[:, None]
            m[:, :, F, F] -= sigma_f[e][None]
            if self.gamma_c:
                m[:, :, np.arange(8), np.arange(8)] += 1j * self.gamma_c
            g = np.linalg.inv(m)
            # G_inf(k, w) = V diag(1/(iw - eps)) V^+ ; do it as batched matmul
            den = 1.0 / (z[None, :, None] - eps[:, None, :])  # (nk, w, 12)
            ginf = (vec[:, None] * den[:, :, None, :]) @ np.conj(np.swapaxes(vec, -1, -2))[:, None]
            d = g - ginf
            tail += np.einsum("kwab->kab", d + np.conj(np.swapaxes(d, -1, -2))) * T
            gloc_f[e] = np.einsum("k,kwab->wab", self.wk, g[:, :, F, F])
            if want_gloc:
                gdiag[e] = np.einsum("k,kwaa->wa", self.wk, g)
        dm = np.einsum("k,kab->ab", self.wk, dm_k + tail)
        dm = 0.5 * (dm + dm.conj().T)
        out = dict(dm=dm, nu=2 * (np.trace(dm).real - 6), gloc_f=gloc_f)
        if want_gloc:
            out["gloc_diag"] = gdiag
        return out


def find_mu(lat: MatsubaraLattice, nu_target, hmf, sigma_f, mu0, tol=1e-6, max_eval=40):
    """Root of nu(mu) - nu_target by bracketing (step 2 meV) + brentq. Returns (mu, last result, n_evaluations)."""
    cache = {}

    def f(m):
        r = lat.sums(m, hmf, sigma_f)
        cache[m] = r
        return r["nu"] - nu_target

    x0, f0 = mu0, f(mu0)
    n_eval = 1
    if abs(f0) < tol:
        return x0, cache[x0], n_eval
    step = 2.0 if f0 < 0 else -2.0  # nu(mu) is increasing
    x1 = x0 + step
    f1 = f(x1)
    n_eval += 1
    while f0 * f1 > 0:  # doubling steps until the root is bracketed
        if n_eval >= max_eval:
            raise RuntimeError(
                f"mu search failed to bracket nu = {nu_target} (last mu {x1}, nu {f1 + nu_target})"
            )
        step *= 2
        x0, f0 = x1, f1
        x1 = x0 + step
        f1 = f(x1)
        n_eval += 1

    class _Done(Exception):
        pass

    def g(m):
        v = f(m)
        if abs(v) < tol:
            raise _Done(m)
        return v

    n0 = len(cache)
    try:
        mu = brentq(g, x0, x1, xtol=1e-12, rtol=1e-14, maxiter=100)
    except _Done as e:
        mu = e.args[0]
    n_eval += len(cache) - n0
    return mu, cache[mu] if mu in cache else lat.sums(mu, hmf, sigma_f), n_eval


def extract_impurity(lat: MatsubaraLattice, mu, hmf, sigma_f, gloc_f):
    """eloc (4,4) and delta(iw) (nw,4,4) from G_loc,f^-1 = iw - eloc - delta - Sigma."""
    eloc = lat.H0_ff + hmf[F, F] - mu * np.eye(4)
    eloc = 0.5 * (eloc + eloc.conj().T)
    ginv = np.linalg.inv(gloc_f)
    delta = 1j * lat.wn[:, None, None] * np.eye(4) - eloc[None] - sigma_f - ginv
    return eloc, delta


class Anderson:
    """Anderson (type II) acceleration of x -> F(x); ``depth`` = 0 gives plain linear mixing with weight ``mix``."""

    def __init__(self, mix, depth, grow=np.inf):
        self.mix, self.depth, self.xs, self.rs = mix, depth, [], []
        self.rn, self.grow, self.mix_eff, self.mix_min = [], grow, mix, 0.02

    def update(self, x, fx):
        r = fx - x
        nr = float(np.linalg.norm(r))
        if self.rn and nr > self.grow * min(
            self.rn[-3:]
        ):  # residual grew: history is misleading, restart
            self.xs, self.rs = [], []
            self.mix_eff = max(0.5 * self.mix_eff, self.mix_min)
        self.rn.append(nr)
        self.xs.append(x.copy())
        self.rs.append(r.copy())
        self.xs, self.rs = self.xs[-(self.depth + 1) :], self.rs[-(self.depth + 1) :]
        if len(self.xs) < 2:
            return x + self.mix_eff * r
        dr = np.array([self.rs[i + 1] - self.rs[i] for i in range(len(self.rs) - 1)]).T
        dx = np.array([self.xs[i + 1] - self.xs[i] for i in range(len(self.xs) - 1)]).T
        gam = np.linalg.lstsq(dr, r, rcond=1e-10)[0]
        return x + self.mix_eff * r - (dx + self.mix_eff * dr) @ gam


_DM_SCALE = 50.0  # meV per unit density-matrix element in the mixing vector


def _pack(sigma, dm):
    z = np.concatenate([sigma.ravel(), _DM_SCALE * dm.ravel()])
    return np.concatenate([z.real, z.imag])


def _unpack(x, nw):
    n = x.size // 2
    z = x[:n] + 1j * x[n:]
    return z[: nw * 16].reshape(nw, 4, 4), z[nw * 16 :].reshape(12, 12) / _DM_SCALE


# ----------------------------------------------------------------------------------------------------------------
# One filling
# ----------------------------------------------------------------------------------------------------------------


def solve_point(
    nu,
    model: Model,
    solver: ImpuritySolver,
    T=11.6,
    nk=6,
    nw=200,
    order=1,
    mix=0.5,
    maxit=80,
    anderson=3,
    anderson_grow=np.inf,
    tol_sig=1e-3,
    tol_dm=1e-5,
    gamma_c=0.0,
    seed: dict | None = None,
    solver_name="custom",
    verbose=True,
    lattice: MatsubaraLattice | None = None,
):
    """DMFT + Hartree at filling ``nu`` and temperature ``T`` (K). Returns a dict (see ``save_point``).

    seed: dict with ``sigma_iw``, ``dm``, ``mu`` (and optionally ``solver_seed``) from a neighbouring filling; the
    Matsubara grid must be the same. Convergence: max|Sigma_out - Sigma_in| (meV) < tol_sig and max|dm_lat - dm_in| <
    tol_dm in the same iteration. ``mix`` is the weight of the new Sigma and dm.
    """
    beta = 1.0 / (KB * T)
    lat = lattice or MatsubaraLattice(model, nk, beta, nw, gamma_c)
    assert lat.nw == nw and abs(lat.beta - beta) < 1e-12
    U = model.U
    if seed is not None:
        assert np.asarray(seed["sigma_iw"]).shape[0] == nw, "seed Matsubara grid mismatch"
        sigma, dm, mu = (
            np.array(seed["sigma_iw"], complex),
            np.array(seed["dm"], complex),
            float(seed["mu"]),
        )
        sseed = seed.get("solver_seed")
    else:
        dm = symmetric_dm(nu)
        n_f = dm[11, 11].real
        sigma = np.broadcast_to(7 * U * n_f * np.eye(4), (nw, 4, 4)).astype(complex).copy()
        mu, sseed = 0.0, None
    acc = Anderson(mix, anderson, anderson_grow)
    hist, t0, n_lat = [], time.time(), 0
    converged = False
    for it in range(1, maxit + 1):
        hmf = model.mean_field(dm, model.terms)
        mu, res, ne = find_mu(lat, nu, hmf, sigma, mu)
        n_lat += ne
        eloc, delta = extract_impurity(lat, mu, hmf, sigma, res["gloc_f"])
        out = solver(ImpurityProblem(beta, U, eloc, lat.wn, delta, order, sseed))
        sseed = out.seed
        dsig = float(np.max(np.abs(out.sigma_iw - sigma)))
        ddm = float(np.max(np.abs(res["dm"] - dm)))
        hist.append(
            (
                it,
                mu,
                res["nu"],
                float(np.trace(res["dm"][F, F]).real / 4),
                dsig,
                ddm,
                float(out.converged),
            )
        )
        if verbose:
            print(
                f"  it {it:3d} mu {mu:9.4f} nu {res['nu']:.5f} nf {hist[-1][3]:.4f} dSig {dsig:.2e} dDM {ddm:.2e}"
                f" [{time.time() - t0:.1f}s]",
                flush=True,
            )
        state = dict(
            sigma_in=sigma,
            gloc_f=res["gloc_f"],
            delta=delta,
            eloc=eloc,
            mu=mu,
            hmf=hmf,
            dm_in=dm,
            dm_lat=res["dm"],
        )
        if dsig < tol_sig and ddm < tol_dm and it > 1:
            converged = True
            break
        sigma, dm = _unpack(acc.update(_pack(sigma, dm), _pack(out.sigma_iw, res["dm"])), nw)
        dm = 0.5 * (dm + dm.conj().T)
    final = lat.sums(state["mu"], state["hmf"], state["sigma_in"], want_gloc=True)
    return dict(
        nu_target=float(nu),
        nu=float(final["nu"]),
        T=float(T),
        beta=float(beta),
        U=float(U),
        wn=lat.wn,
        sigma_iw=state["sigma_in"],
        sigma_imp_iw=out.sigma_iw,
        g_imp_iw=out.g_iw,
        gloc_f=final["gloc_f"],
        gloc_diag=final["gloc_diag"],
        delta_iw=state["delta"],
        eloc=state["eloc"],
        mu=float(state["mu"]),
        dm=final["dm"],
        dm_imp=out.dm,
        H_mf=state["hmf"],
        hist=np.array(hist),
        converged=bool(converged),
        solver_seed=sseed,
        meta=json.dumps(
            dict(
                model=model.name,
                model_meta={k: str(v) for k, v in model.meta.items()},
                terms=list(model.terms),
                solver=solver_name,
                order=order,
                nk_param=nk,
                nk=lat.nk,
                nw=nw,
                gamma_c=gamma_c,
                mix=mix,
                tol_sig=tol_sig,
                tol_dm=tol_dm,
                n_lattice_passes=n_lat,
                seconds=time.time() - t0,
                info={k: str(v) for k, v in (out.info or {}).items()},
            )
        ),
    )


SAVE_KEYS = ["nu_target", "nu", "T", "beta", "U", "wn", "sigma_iw", "sigma_imp_iw", "g_imp_iw", "gloc_f", "gloc_diag", "delta_iw", "eloc", "mu", "dm", "dm_imp", "H_mf", "hist", "converged", "meta"]


def point_path(outdir, nu):
    return Path(outdir) / f"nu_{nu:+.4f}.npz"


def save_point(path, res):
    """npz keys: wn (positive Matsubara frequencies), sigma_iw (Sigma_in of the last lattice pass: full f self-energy
    incl. static part, consistent with mu, H_mf, gloc_f, delta_iw, eloc), sigma_imp_iw (solver output of the last
    iteration), g_imp_iw, gloc_f (nw,4,4), gloc_diag (nw,12: diagonal of the full G_loc), delta_iw, eloc, mu, dm (12,12
    lattice), dm_imp (4,4), H_mf (12,12), hist (it, mu, nu, nf, dSigma, dDM, solver_converged), converged, meta (json:
    model, solver, order, nk, nw, passes, seconds, ...), nu_target, nu, T, beta, U."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **{k: res[k] for k in SAVE_KEYS})
    tmp.replace(path)


def load_point(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["converged"] = bool(d["converged"])
    d["meta"] = json.loads(str(d["meta"]))
    return d
