# Task 1: cascade features in experiment and theory

A detector finds the bright cascade lines of a map (peak energies per filling column, linked into lines across fillings).
Seven kinds of features follow from the lines: (1) energy of every line at each filling, (2) number of lines and whether one
sits at zero bias, (3) the filling where a line reaches zero bias, (4) its slope, (5) the spacing of neighbouring lines,
(6) pinned windows and jumps, (7) the splitting at charge neutrality. Features 1–6 are the input of the task 2 matcher.
The same code runs on the measured maps, CT-QMC, IPT and the pseudo-experiments.

## Run
```bash
python task1/figures.py          # Figures 1 and 2 -> task1/figures/ (about 4 min; builds data/task2/templates.pkl on first use)
python task1/table1.py           # Table 1 and the numbers quoted in the text -> task1/results/table1.json (cached scan of the 86 IPT cascades; --refresh)
```

## Table 1 rows and where they come from
| Row | Feature | Code |
|---|---|---|
| 1 | lines within 3 meV (Wong 1c hole side, against a second map of the device / CT-QMC / IPT) | `physics.py` (`agreement`), `compare.broaden` |
| 2 | energy of the line at constant energy | `flat_line_strain.py`, on lines from `ef_peak_tracking.py` |
| 3 | splitting of the two peaks at ν = 0 | `spectra_features.py` |
| 4 | width of the pinned window | `pinned_windows.py`, `line_tracking.py` |
| 5 | delay of the jumps after ν = 1, 2, 3 | `compressibility.py` (maxima of dμ/dν), Γ-point line of CT-QMC in `fig2.py` |

## Files
| file | what |
|---|---|
| `data.py`, `new_data.py`, `calibration.py` | loaders of the maps (organisers' dataset), gate → filling |
| `peaks.py`, `pilot_link.py`, `tracks.py`, `threads.py` | peak detection and linking into lines |
| `extract_branches.py`, `catalogue_config.py`, `config.py` | one map in, all lines out; the fixed settings (also used by task 2) |
| `features.py`, `physics.py`, `compare.py`, `pilot_eval.py` | features per line, agreement between maps, tests of the linking on maps with known lines |
| `starter.py` | the organisers' feature definitions, for comparison |
| `ef_peak_tracking.py`, `line_tracking.py`, `pinned_windows.py`, `flat_line_strain.py` | sharp lines near the Fermi level, pinned windows, line at constant energy |
| `compressibility.py`, `xiao_vs_qmc.py` | jumps in the chemical potential (Xiao, Yu, Zhang) and in theory |
| `spectra_features.py` | splitting at neutrality and line-cut features |
| `make_figures.py`, `fig2.py`, `figures.py`, `table1.py` | Figures 1–2 and Table 1 |
