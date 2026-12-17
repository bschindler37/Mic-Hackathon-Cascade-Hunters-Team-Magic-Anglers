"""THF model with heterostrain and lattice relaxation (used for the NCA cascades of task 3).

Sources (fetched as TeX, equation numbers are those of the arXiv sources):
  [C]  Crippa et al., arXiv:2509.19436, Supplement, Sec. "Strained and relaxed THF Model": the matrices
       H_eps (app:eqn:H_strain), H_Lambda (app:eqn:H_relaxation), the strain tensor, the strained k mesh
       and all parameter values (BM row).
  [HA] Herzog-Arbeitman et al., arXiv:2405.13880, main Eq. (strainparammain), (HFrelaxperturbation), App. "Relaxation
       and Strain" (explicit 6 x 6 matrices incl. eps_xy), Table (relaxedHFparam) first row (BM, theta = 1.05 deg),
       App. "BM Model with Heterostrain" (strained reciprocal vectors, k map).

Basis and conventions are those of tbg-ipt: per spin [Gamma3 c (4), Gamma1+Gamma2 c (4), f (4)], every 4-block is
valley (x) orbital with the valley index running slowest (index 2 * valley + orbital, valley 0 = eta = +1 = K).
Energies in meV, k in 1/Angstrom. The unstrained part is tbg-ipt's ``SBhamiltonian`` (imported, not copied), so
that zero strain and no relaxation reproduces it exactly.

The strain model in the K valley (blocks ordered Gamma3, Gamma1+Gamma2, f; the K' valley follows from time
reversal, h_K'(k) = h_K(-k)^*), with eps_xy allowed for a general strain direction:

    dh_eps = [[ c (exy s1 + em s2),   c' (exy s1 - em s2),   i g' ep s3           ],
              [ h.c.,                 M' ep s2,              c'' (exy s0 - i em s3)],
              [ h.c.,                 h.c.,                  Mf (exy s1 + em s2)   ]]       ([HA] App., [C] eq. H_strain)
    dh_Lambda(k) = [[ mu1 s0 + v2 (kx s1 + ky s2),  v1 (kx s1 - ky s2),  0                       ],
                    [ h.c.,                         mu2 s0,              v3 (kx s0 - i ky s3)   ],
                    [ h.c.,                         h.c.,                mu_f s0                ]]   ([HA] App.)

Uniaxial strain along x with Poisson ratio vG: E = diag(-eps, vG eps), ep = (vG - 1) eps / 2,
em = -(vG + 1) eps / 2, exy = 0, so that the local f splitting is 2 |Mf em| = 7.6 meV at 0.15 %.
The k mesh is the regular mesh of the unstrained mBZ mapped to the strained mBZ,
k -> k - sum_i (k.a_i) E^T (K_3 - K_i), a_i.b_j = delta_ij ([HA] App. BM Model with Heterostrain; [C] BZ sampling).

"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

_TBG = Path(__file__).resolve().parents[3] / "external" / "tbg-ipt" / "src"
if "thf" not in sys.modules and str(_TBG) not in sys.path:
    sys.path.insert(0, str(_TBG))
import thf  # tbg-ipt; reads IPT_PARAMS / IPT_TERMS from the environment at import

S0 = np.eye(2, dtype=complex)
S1 = np.array([[0, 1], [1, 0]], dtype=complex)
S2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
S3 = np.array([[1, 0], [0, -1]], dtype=complex)
K_GRAPHENE = 1.703  # |K_G| in 1/Angstrom, as in tbg-ipt

# 12 x 12 block slices
G3, G12, FF = slice(0, 4), slice(4, 8), slice(8, 12)


@dataclass(frozen=True)
class StrainParams:
    """Heterostrain and relaxation of the THF model. Defaults: [C] / [HA] BM row, theta = 1.05 deg.

    eps       strain magnitude (0.0015 = 0.15 %). Uniaxial, compressive along the direction phi (rad, 0 = x).
    vG        Poisson ratio of graphene.
    relax     include the relaxation terms (mu1, mu2, v1, v2, v3).
    velocity_mode  where the relaxation velocities enter:
              "ha"     [HA]: v2 in the Gamma3 block, v1 between Gamma3 and Gamma1+Gamma2, v3 = 0 (default);
              "crippa" [C] as printed: the value v2 sits in the f - Gamma1+Gamma2 slot (HA form of v3), v1 as above, no v2 in Gamma3;
              "none"   mu1, mu2 only.
    map_k     strained k mesh (``kmesh``); False keeps the unstrained mesh.
    damp_fc   multiply the strain f-c terms (and relaxation f-c terms) by the Gaussian exp(-lam^2 k^2 / 2) that
              multiplies gamma, v' in tbg-ipt. Not specified in [C]; default False (constant terms, as in [HA]).
    """

    eps: float = 0.0015
    phi: float = 0.0
    vG: float = 0.16
    relax: bool = True
    velocity_mode: str = "ha"
    map_k: bool = True
    damp_fc: bool = False
    # strain couplings (meV), [C] and [HA] table, BM row
    c: float = -8750.0
    cp: float = 2050.0
    cpp: float = -3362.0
    Mf: float = 4380.0
    gp: float = -3352.0
    Mp: float = -4580.0
    # relaxation: mu in meV, v in meV Angstrom
    mu1: float = 14.4
    mu2: float = 4.5
    muf: float = 0.0
    v1: float = 200.0
    v2: float = -400.0
    v3: float = 0.0

    def tensor(self) -> np.ndarray:
        """Heterostrain tensor E = R^-1(phi) diag(-eps, vG eps) R(phi) ([HA] Eq. strainsym)."""
        ph = self.phi
        R = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]])
        return R.T @ np.diag([-self.eps, self.vG * self.eps]) @ R

    def components(self) -> tuple[float, float, float]:
        """(eps_+, eps_-, eps_xy) of the tensor."""
        E = self.tensor()
        return 0.5 * (E[0, 0] + E[1, 1]), 0.5 * (E[0, 0] - E[1, 1]), E[0, 1]


def _blocks_K(k: np.ndarray, p: StrainParams) -> np.ndarray:
    """Strain and relaxation corrections of the K valley, (nk, 6, 6), order Gamma3, Gamma1+Gamma2, f."""
    nk = len(k)
    kx, ky = k[:, 0][:, None, None], k[:, 1][:, None, None]
    ep, em, exy = p.components()
    gauss = np.exp(-(_lam() ** 2) * (kx**2 + ky**2) / 2) if p.damp_fc else np.ones((nk, 1, 1))
    # blocks (a, b) with a <= b; the lower triangle is the hermitian conjugate
    up = {
        (0, 0): p.c * (exy * S1 + em * S2),
        (0, 1): p.cp * (exy * S1 - em * S2),
        (0, 2): gauss * 1j * p.gp * ep * S3,
        (1, 1): p.Mp * ep * S2,
        (1, 2): gauss * p.cpp * (exy * S0 - 1j * em * S3),
        (2, 2): p.Mf * (exy * S1 + em * S2),
    }
    up = {key: np.broadcast_to(m, (nk, 2, 2)).astype(complex) for key, m in up.items()}
    if p.relax:
        vm = p.velocity_mode
        up[(0, 0)] = up[(0, 0)] + p.mu1 * S0
        up[(1, 1)] = up[(1, 1)] + p.mu2 * S0
        up[(2, 2)] = up[(2, 2)] + p.muf * S0
        if vm in ("ha", "crippa"):
            up[(0, 1)] = up[(0, 1)] + p.v1 * (kx * S1 - ky * S2)
        if vm == "ha":
            up[(0, 0)] = up[(0, 0)] + p.v2 * (kx * S1 + ky * S2)
            up[(1, 2)] = up[(1, 2)] + gauss * p.v3 * (kx * S0 - 1j * ky * S3)
        elif vm == "crippa":
            # [C] prints "v2 k.(s0, -i s3)" in the f - Gamma1+Gamma2 slot (HA's v3 slot). Taken literally as the
            # (f, Gamma1+Gamma2) block it has the wrong chirality (breaks C3 at zero strain, checked), so it is
            # used with HA's C3-consistent form for the (Gamma1+Gamma2, f) block and the value of v2.
            up[(1, 2)] = up[(1, 2)] + gauss * p.v2 * (kx * S0 - 1j * ky * S3)
        elif vm != "none":
            raise ValueError(vm)
    out = np.zeros((nk, 6, 6), complex)
    for (a, b), m in up.items():
        out[:, 2 * a : 2 * a + 2, 2 * b : 2 * b + 2] = m
        if a != b:
            out[:, 2 * b : 2 * b + 2, 2 * a : 2 * a + 2] = np.conj(np.swapaxes(m, 1, 2))
    return out


def _lam() -> float:
    k_theta = 2 * K_GRAPHENE * np.sin(thf.THETA / 2 * np.pi / 180)
    return thf.LAM_AM * 2 * np.pi / (3 * k_theta) * 2


def _embed(hk_valley: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Two valley (nk, 6, 6) matrices -> (nk, 12, 12) in the tbg-ipt basis (index 4 * block + 2 * valley + orbital)."""
    nk = hk_valley[0].shape[0]
    out = np.zeros((nk, 12, 12), complex)
    for v in range(2):
        for a in range(3):
            for b in range(3):
                out[:, 4 * a + 2 * v : 4 * a + 2 * v + 2, 4 * b + 2 * v : 4 * b + 2 * v + 2] = (
                    hk_valley[v][:, 2 * a : 2 * a + 2, 2 * b : 2 * b + 2]
                )
    return out


def correction(ks: np.ndarray, strain: StrainParams | None) -> np.ndarray:
    """Strain + relaxation part only, (nk, 12, 12). The K' valley is h_K'(k) = h_K(-k)^* (time reversal)."""
    ks = np.atleast_2d(np.asarray(ks, float))
    if strain is None:
        return np.zeros((len(ks), 12, 12), complex)
    hK = _blocks_K(ks, strain)
    hKp = np.conj(_blocks_K(-ks, strain))
    return _embed((hK, hKp))


def base_hk(ks: np.ndarray) -> np.ndarray:
    """tbg-ipt SBhamiltonian (no optional terms; vpp is not part of the model of [C]) on an array of k."""
    h = thf.SBhamiltonian(terms=frozenset())
    return np.array([h(kx, ky) for kx, ky in np.atleast_2d(ks)], complex)


def hk(ks: np.ndarray, strain: StrainParams | None = None) -> np.ndarray:
    """H(k) of the (strained, relaxed) THF model, (nk, 12, 12). ``ks`` are the physical k (use ``kmesh`` or
    ``strain_map`` to get the strained mesh); ``strain=None`` is exactly tbg-ipt's SBhamiltonian."""
    return base_hk(ks) + correction(ks, strain)


def _moire_vectors() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """b_1, b_2 (columns of B) and the graphene K_j in the frame of the THF Hamiltonian ([HA] App. strain BM)."""
    k_theta = 2 * K_GRAPHENE * np.sin(thf.THETA / 2 * np.pi / 180)

    def rot(a):
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    q = [k_theta * rot(2 * np.pi / 3 * j) @ np.array([0.0, -1.0]) for j in range(3)]
    Kj = [K_GRAPHENE * rot(2 * np.pi / 3 * j) @ np.array([1.0, 0.0]) for j in range(3)]
    return q[2] - q[0], q[2] - q[1], np.array(Kj), np.array(q)


def strain_map(ks: np.ndarray, strain: StrainParams | None) -> np.ndarray:
    """k -> k - sum_i (k.a_i) E^T (K_3 - K_i), linear in the fractional coordinates of the mBZ."""
    ks = np.atleast_2d(np.asarray(ks, float))
    if strain is None or strain.eps == 0.0:
        return ks.copy()
    b1, b2, Kj, _ = _moire_vectors()
    B = np.array([b1, b2]).T
    f = np.linalg.solve(B, ks.T).T  # f_i = k . a_i
    E = strain.tensor()
    d1, d2 = E.T @ (Kj[2] - Kj[0]), E.T @ (Kj[2] - Kj[1])
    return ks - f[:, :1] * d1 - f[:, 1:2] * d2


def kmesh(n: int = 6, strain: StrainParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Full-zone regular centred mesh of tbg-ipt (``sample_BZ_direct``), mapped to the strained mBZ.
    Returns (ks, weights) with sum(weights) = 1. The mesh is already the complete zone (no C3 wedge), see the report."""
    ks, w = thf.sample_BZ_direct(n)
    w = w / w.sum()
    if strain is not None and strain.map_k:
        ks = strain_map(ks, strain)
    return ks, w


def band_path(npts: int = 200, strain: StrainParams | None = None):
    """Path K_M - Gamma - (-K_M) - M of [C] Fig. SI (bands_strained_relaxed), mapped like the mesh.
    Returns (ks, x, tick positions, tick labels); K_M at 30 deg, M at 180 deg (the figure does not say which M)."""
    k_theta = 2 * K_GRAPHENE * np.sin(thf.THETA / 2 * np.pi / 180)
    Km = k_theta * np.array([np.sqrt(3) / 2, 0.5])
    M = k_theta * np.array([-np.sqrt(3) / 2, 0.0])
    pts = [Km, np.zeros(2), -Km, M]
    seg = [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(3)]
    n = [max(2, round(npts * s / sum(seg))) for s in seg]
    ks, x, ticks, x0 = [], [], [0.0], 0.0
    for i in range(3):
        t = np.linspace(0, 1, n[i], endpoint=(i == 2))
        ks.append(pts[i][None] * (1 - t[:, None]) + pts[i + 1][None] * t[:, None])
        x.append(x0 + t * seg[i])
        x0 += seg[i]
        ticks.append(x0)
    ks = np.vstack(ks)
    if strain is not None and strain.map_k:
        ks = strain_map(ks, strain)
    return ks, np.concatenate(x), ticks, ["K_M", "Gamma_M", "-K_M", "M_M"]


def mean_field(dm: np.ndarray, terms=("lmf",), strain: StrainParams | None = None) -> np.ndarray:
    """Static mean-field matrix (12, 12) for the density matrix of ONE spin species, (12, 12) occupations
    (0.5 = charge neutrality in every orbital, as ``thf.symmetric_dm``).

    terms = ("lmf",): Crippa's Hartree-only mean field as in tbg-ipt: f: -3.5 U + W nu_c, c: W nu_f + V nu_c
    (W = (W1 + W3)/2), nu_c / nu_f summed over both spins (spin-symmetric phase). It is a multiple of the identity on
    each block, so strain and relaxation do not change it (the mean field of [C] contains no strain terms).
    Other term sets are delegated to ``thf.mean_field_terms`` (not validated for the strained model).
    ``strain`` is accepted for interface symmetry and unused."""
    dm = np.asarray(dm)
    terms = tuple(terms)
    if terms == ("lmf",):
        # same bookkeeping as thf.get_nus for a spin-symmetric dm: nu = tr(up + down) - (number of orbitals) / 2
        nu_c = 2 * np.trace(dm[:8, :8]).real - 8
        nu_f = 2 * np.trace(dm[8:, 8:]).real - 4
        H = np.zeros((12, 12), complex)
        H[G3, G3] = H[G12, G12] = (thf.WAV * nu_f + thf.V * nu_c) * np.eye(4)
        H[FF, FF] = (-3.5 * thf.U + thf.WAV * nu_c) * np.eye(4)
        return H
    d = {"up": np.asarray(dm, complex), "down": np.asarray(dm, complex)}
    return thf.mean_field_terms(d, "up", terms=frozenset(terms))


def with_strain(percent: float, **kw) -> StrainParams:
    """Convenience: StrainParams for a strain given in percent (0.15 -> eps = 0.0015)."""
    return replace(StrainParams(), eps=percent / 100.0, **kw)
