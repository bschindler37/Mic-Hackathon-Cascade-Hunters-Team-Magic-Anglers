"""Shared interface of the NCA/OCA (triqs_xca) DMFT code.

Plain numpy only, so that every part can be built and tested without TRIQS.
Units: energies in meV, beta in 1/meV. One spin species; spin is degenerate (symmetric phase).
Orbital order of the lattice Hamiltonian follows tbg-ipt: [c Gamma3 (4), c Gamma1+Gamma2 (4), f (4)].
The f block is 4 x 4 (2 orbitals x 2 valleys); with spin the impurity has 8 flavours.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

KB = 8.617333262e-2  # meV / K
NC, NF = 8, 4  # c and f orbitals per spin
F = slice(8, 12)  # f block of a 12 x 12 matrix


def matsubara(beta: float, n: int) -> np.ndarray:
    """Positive fermionic Matsubara frequencies omega_k = (2k + 1) pi / beta, k = 0..n-1 (real numbers)."""
    return (2 * np.arange(n) + 1) * np.pi / beta


@dataclass
class ImpurityProblem:
    """Impurity of one spin species. G_imp^-1(i w) = i w - eloc - delta(i w) - sigma(i w), all 4 x 4.

    eloc contains the f level, the Hartree shift and -mu. The interaction is U * sum_{a<b} n_a n_b
    over all 8 flavours (4 per spin, both spins see the same eloc and delta).
    """

    beta: float
    U: float
    eloc: np.ndarray  # (4, 4) hermitian
    wn: np.ndarray  # (n,) positive Matsubara frequencies, see matsubara()
    delta_iw: np.ndarray  # (n, 4, 4); values at negative frequencies follow from delta(-i w) = delta(i w)^dagger
    order: int = 1  # 1 = NCA, 2 = OCA
    seed: Any = None  # solver state of a previous solution (optional warm start)


@dataclass
class ImpurityResult:
    g_iw: np.ndarray  # (n, 4, 4)
    sigma_iw: np.ndarray  # (n, 4, 4), including its static part
    dm: np.ndarray  # (4, 4) density matrix <f^dag_b f_a> of one spin
    converged: bool
    docc: float | None = None  # sum_{a<b} <n_a n_b> over the 8 flavours, if available
    seed: Any = None
    info: dict = field(default_factory=dict)  # timings, iterations, solver parameters


ImpuritySolver = Callable[[ImpurityProblem], ImpurityResult]
