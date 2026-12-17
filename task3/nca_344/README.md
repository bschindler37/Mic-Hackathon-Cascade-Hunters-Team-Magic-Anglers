# NCA cascades with heterostrain (344 cascades)

Spectral maps A(ω, ν) of the THF model from DMFT with an NCA impurity solver (`triqs_xca`, order 1) at the 86 nodes of the
organisers' IPT grid, each without strain and at 0.1 %, 0.2 % and 0.4 % heterostrain (the strains reported for the measured
devices). Same file layout as the organisers' IPT files (`theory/ipt/*.npz`). These are the templates of our task 3 fits.
Licence: CC-BY-4.0 (see `LICENSE-DATA` at the top of the repository).

| strain | cascades | fillings kept | fillings dropped | most dropped in one cascade |
|---|---|---|---|---|
| 0 % | 86 | 3,122 (ν = 0..4, mirrored on loading) | 385 | 11 |
| 0.1 % | 86 | 6,442 (ν = −4..4) | 490 | 13 |
| 0.2 % | 86 | 6,559 | 371 | 11 |
| 0.4 % | 86 | 6,659 | 270 | 8 |

Grid: θ = 1.00–1.10° (step 0.02), ε = 4–10, w0/w1 = 0.7 / 0.8 / 0.9 (the 86 IPT nodes), T = 11.6 K, filling step 0.1.

## Loading

```python
import dmft_ml  # first, as always
from dmft_ml import nca_data, nca_grid

idx = nca_data.nca_index()                                  # rows of index.csv
c = nca_data.load_nca("th1.06_w0.7_xi10_eps10_s0.2")        # TheoryCascade (w, nu, Af, Ac, meta), like cascade_hunters.load_theory
bank = nca_grid.load_npz_bank()                             # all 344 on the full filling grid -4..4, for the emulator
em = nca_grid.NcaGridEmulator(bank).fit()
c2 = em.predict(1.05, 9.0, 0.8, 0.2)                        # cascade between the nodes (theta, eps, w0/w1, strain %)
```

## Files
- `index.csv`: `name, theta, eps, w0w1, xi_nm, T_K, strain_percent, n_points, n_dropped, nu_min, nu_max, nu_step, run, set`
  (`run` = name of the solver run, e.g. `th1.06_e10_w0.7_s0.2`).
- `<name>.npz`, `name = th<theta>_w<w0/w1>_xi10_eps<eps>_s<strain in %>`:

| key | shape | meaning |
|---|---|---|
| `w` | (401,) | energy in meV relative to E_F, −100..100 in steps of 0.5 |
| `nu` | (n,) | fillings reached by the solver |
| `A_f`, `A_c` | (n, 401) float32 | f-projected (4 orbitals) and c-projected (8 orbitals) spectral function, 1/meV |
| `mu`, `n_f` | (n,) | chemical potential (meV), mean f occupancy per orbital |
| `noise` | (n,) | target residual of the analytic continuation (kept fillings: ≤ 1e-5) |
| `T_K`, `solver`, `params_json` | scalars | 11.6 K; solver description; model parameters, solver and continuation settings, dropped fillings |

## Things to know
- **Total or weighted spectrum.** The fits use `Af + 0.15 Ac`, as the organisers' pipeline does for IPT.
- **Missing fillings.** Fillings that did not converge or whose continuation was too noisy are left out (`n_dropped`, list in
  `params_json["nu_dropped"]`). The loaders interpolate linearly in ν across the gaps (largest gap 0.4).
- **Strained cascades are not particle-hole symmetric** and cover ν = −4..4; only unstrained ones are mirrored.
- **Energies beyond ±100 meV do not exist** here (IPT grid: ±300 meV).
- **Strain couplings** are tabulated for θ = 1.05° and w0/w1 = 0.8 and reused unchanged at every node (approximation).
- **Trust strong peaks only.** The spectra come from an analytic continuation of the local Green's function (smoothest
  non-negative spectrum); weak structure depends on it. NCA energies are 1.5–1.6 times those of CT-QMC.

## How they were made
`task3/nca_solver/` (README there): DMFT loop with `run_cascade.py` (k-mesh parameter 6 = 127 k points, 120 Matsubara
frequencies, `--tol-sig 0.02 --maxit 150`, `--conserved valley` with strain), spectra with `continue_dir.py`, export with
`export_nca_dataset.py`. About 60 s per filling; run on an HPC cluster.
