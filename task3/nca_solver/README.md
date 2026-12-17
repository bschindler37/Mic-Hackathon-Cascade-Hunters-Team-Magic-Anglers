# NCA solver with heterostrain: how the 344 cascades in `task3/nca_344/` were computed

DMFT for the THF model (one impurity per moiré cell, 12 orbitals) with the non-crossing approximation (NCA, `triqs_xca`,
order 1) as impurity solver, on Matsubara frequencies, with the Hartree-Fock-like mean-field terms (`lmf`) of the organisers'
IPT solver. Heterostrain enters the THF Hamiltonian (`src/dmft_ml/dmft/thf_strain.py`); its couplings are tabulated for
θ = 1.05° and w0/w1 = 0.8 and reused at every grid node. Real-axis spectra come from an analytic continuation of the
local Green's function.

| file | what |
|---|---|
| `make_tasks.py` | parameter files and task lists (chunks of fillings) for all 344 cascades, for array jobs on a cluster |
| `run_cascade.py` | DMFT loop for a list of fillings of one cascade; one `nu_*.npz` per filling (resumable) |
| `continue_dir.py` | analytic continuation of every filling of a cascade directory (smoothest non-negative spectrum, factor 10, floor 1e-7, Lorentzian 0.5 meV) |
| `export_nca_dataset.py` | converts the runs into `task3/nca_344/` (organisers' file layout, `index.csv`) |
| `src/dmft_ml/dmft/` | the model (`thf_strain.py`), the DMFT loop (`dmft_xca.py`), the `triqs_xca` wrapper (`xca_impurity.py`), the continuation (`continuation.py`) |

## Requirements (optional, only for regenerating the cascades)
**None of this is needed to use the cascades** or to reproduce our task 3 fits; those only read `task3/nca_344/` and run
in the normal environment of the top-level README. Regenerating them needs TRIQS 4.0 (Python 3.14) and `triqs_xca`:

```bash
mamba env create -f task3/nca_solver/triqs-environment.yml && mamba activate triqs
# triqs_xca from source, matching the TRIQS version (https://triqs.github.io/xca/latest/install.html);
# never `pip install triqs_xca`: an unrelated PyPI package has that name
git clone https://github.com/TRIQS/xca && mkdir xca.build && cd xca.build
cmake ../xca -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX && make -j && make install && cd ..
pip install -e .                       # this repository on top of the TRIQS env (no h5py/triqs from PyPI)
git clone https://github.com/omniscale-ai/tbg-ipt external/tbg-ipt   # THF parameters (`thf` module)
```

TRIQS is imported lazily inside the solver functions, so the rest of the repository works without it.

## Commands (one cascade)
Parameter file of a grid node (θ, ε, w0/w1), as for the organisers' IPT grid:

```bash
python -c "from cascade_hunters.params import write_params; write_params('params/th1.06_e10_w0.7.json', theta=1.06, eps=10, w0w1=0.7)"
```

DMFT, NCA, strain 0.2 %, all fillings −4..4 in steps of 0.1 (unstrained cascades: 0..4, `--strain 0`, mirrored on loading):

```bash
IPT_PARAMS=params/th1.06_e10_w0.7.json PYTHONPATH=src:external/tbg-ipt/src \
  python task3/nca_solver/run_cascade.py --order 1 --strain 0.2 --conserved valley \
  --T 11.6 --tol-sig 0.02 --maxit 150 --start -4 --stop 4 --step 0.1 --dir runs/th1.06_e10_w0.7_s0.2
```

k-mesh parameter 6 (127 k points) and 120 Matsubara frequencies are the defaults. About 60 s per filling on one core; the full set
is split into chunks of fillings (`--nus`) and run as array jobs on an HPC cluster (`PYTHONPATH=src:external/tbg-ipt/src python
task3/nca_solver/make_tasks.py runs` writes the task lists); rerunning a task resumes it and retries fillings that had not
converged. Spectra and export:

```bash
PYTHONPATH=src python task3/nca_solver/continue_dir.py runs/th1.06_e10_w0.7_s0.2 spec/th1.06_e10_w0.7_s0.2 --dw 0.25
python task3/nca_solver/export_nca_dataset.py runs spec params
```

Fillings that do not converge, or whose continuation residual is above 1e-5, are left out of the export and listed in
`params_json["nu_dropped"]` of each file.
