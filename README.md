# Reading Between the Lines of Magic-Angle Graphene

<p align="center"><img src="assets/magic_anglers_logo.png" alt="The Magic Anglers team logo" width="260"></p>

**Team: The Magic Anglers** (Lara Bremer, Bastian Schindler, Aliaksandr Mazanik). Our submission to the challenge
[Cascade Hunters: Teaching AI to Read Magic-Angle Graphene](https://omniscale-ai.github.io/cascade-hunters) at MIC Hackathon 3.

**Video submission**: https://www.youtube.com/watch?v=5DqA1EkWUA4

| Task | What | Result |
|---|---|---|
| 1 | detector of the cascade lines and their features (resets, pinned windows, splitting, jumps), applied to experiment and theory | Figures 1–2, Table 1 (`task1/`) |
| 2 (scored) | calibrated feature matcher: line features, a fitted gate map and bias offset per candidate, family weights learned by listwise ranking on simulated maps | **`submission/task2_test.csv`**, dev near-hit score 1.000 (`task2/`) |
| 3 | the four measured maps placed with the same matcher, on the IPT grid and on 344 NCA cascades with heterostrain that we computed | **`submission/task3_experiments.csv`**, 344-cascade dataset `task3/nca_344/` (`task3/`) |

## Submission files
- `submission/task2_test.csv`: the scored Task 2 submission, 240 test ids, `id,theta,eps,w0w1,theta_sigma,eps_sigma,w0w1_sigma`.
- `submission/task2_dev.csv`: the same model on the 60 dev maps (score 1.000: easy, medium and hard all 1.00; coverage 1.00).
- `submission/task3_experiments.csv`: best parameters of the four measured maps (Wong 1c, Wong 3a, Choi 4a, Oh 1c) with near-best
  ranges, θ preset from the papers (`theta_source = paper`), ε, w0/w1 and strain fitted. Columns are explained in `task3/README.md`.
- `task3/nca_344/`: 344 NCA cascades (86 grid nodes × heterostrain 0 / 0.1 / 0.2 / 0.4 %) in the organisers' file layout, CC BY 4.0.

## Setup
Python 3.14. The only non-PyPI dependency is the organisers' package `cascade_hunters`, installed from GitHub at a fixed commit.
uv, TRIQS and torch are all optional.

**With pip**
```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",train" (torch) only to retrain the task 2 weights
python scripts/get_data.py          # organisers' dataset (~300 MB, pinned revision) -> data/cascade-hunters/
```

**With uv** (uses `uv.lock`)
```bash
uv sync --extra dev                 # --extra train for torch
uv run python scripts/get_data.py
```
With uv, prefix the commands below with `uv run` (or activate `.venv`).

**TRIQS is not needed** for anything below: the NCA cascades are in the repository and all fits read them from
`task3/nca_344/`. TRIQS 4.0 and `triqs_xca` are only needed to regenerate the cascades; that environment is a separate
conda env, described in `task3/nca_solver/README.md`. The solver modules import TRIQS lazily, so the package works without it.

Always `import dmft_ml` before `cascade_hunters` in your own code: it points `cascade_hunters` at `data/cascade-hunters/`
instead of downloading the dataset again.

## Reproduce
Times on an 8-core laptop. Caches go to `data/` (not in git).

| Result | Command | Output | Time |
|---|---|---|---|
| Task 2 submission | `python task2/predict.py` | `submission/task2_{dev,test}.csv` | ~5 min |
| Task 2 dev score | `python scripts/score.py submission/task2_dev.csv` | printed | seconds |
| Format check | `python scripts/check_submission.py submission/task2_test.csv` | printed | seconds |
| Report Figure 1, 2 | `python task1/figures.py` | `task1/figures/fig1_features_{wide,narrow}`, `fig2_compare` | ~4 min |
| Report Table 1 | `python task1/table1.py` | `task1/results/table1.json`, printed | ~2–10 min |
| Task 3, blind fit (IPT) | `python task3/place.py --split` | `task3/results/place_ipt_split/` | ~5 min |
| Task 3, blind fit (NCA) | `python task3/place.py --nca --split` | `task3/results/place_nca_split/` | ~10 min |
| Task 3, θ from the papers (NCA) | `python task3/fit_fixed_theta.py` | `task3/results/fixed_theta/result.json` | ~45 min |
| Task 3 table | `python task3/write_experiments_csv.py` | `submission/task3_experiments.csv` | seconds |
| Report Figures 3, 4, Table 2 | `python task3/figures.py ipt`, `nca`, `plot`, `summary`, `narrow`, `table` | `task3/figures_report/` | ~30 min |
| Tests | `python -m pytest -q` | | ~1 min |

Task 2 retraining (optional, needs torch) is described in `task2/README.md`; regenerating the NCA cascades (optional,
needs TRIQS and a cluster) in `task3/nca_solver/README.md`.

## Layout
| Path | Content |
|---|---|
| `submission/` | the CSV files above |
| `task1/` | line detector, feature extraction, the scripts of Figures 1–2 and Table 1 |
| `task2/` | feature matcher (`extract.py`, `loss.py`, `matcher.py`), training (`train.py`), weights (`model.json`), `predict.py` |
| `task3/` | placement of the measured maps (`place.py`, `fit_fixed_theta.py`), report figures (`figures.py`), `nca_344/` (dataset), `nca_solver/` (how it was computed) |
| `src/dmft_ml/` | shared package: dataset paths, calibration fit, emulators of the IPT and NCA grids, NCA loaders, THF model with strain and the DMFT-NCA loop |
| `stretch-experiments/emulator/` | demo and leave-one-out accuracy of the emulator that gives cascades between the grid nodes (`src/dmft_ml/nca_grid.py`, `emulator.py`: Gaussian-process mean plus interpolated node residuals, exact at the nodes; task 3 uses it for the fits between the nodes) |
| `assets/` | team logo |
| `scripts/` | dataset download, organisers' scorer, format check, simulated map sets for training |
| `tests/` | format of the submission files, dataset, emulator, matcher |

## Licences
Code: MIT (`LICENSE`). NCA dataset `task3/nca_344/`: CC BY 4.0 (`LICENSE-DATA`). The organisers' dataset and package are not
part of this repository and keep their own licences.
