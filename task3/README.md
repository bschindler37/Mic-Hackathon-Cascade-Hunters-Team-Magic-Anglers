# Task 3: the measured maps in parameter space

Four measured maps: Wong 1c and 3a (Wong et al., Nature 582, 198 (2020)), Choi 4a (Choi et al., Nature Physics 17, 1375 (2021)),
Oh 1c (Oh et al., Nature 600, 240 (2021)).

## Method
1. **Same matcher as task 2.** Line features of the measured map and of a theory cascade, broadened like the real instrument
   (6 K, 1 mV modulation, 0.5 meV), are compared with the frozen task 2 model (`task2/model.json`). Every candidate cascade
   gets its own fit of the calibration (gate offset, lever arm, gate curvature, bias offset, tilt), with ranges wide enough
   for real devices.
2. **Splitting at neutrality as a seventh term.** The splitting of the two peaks at ν = 0 is read on the nominal filling axis,
   the same way for the measured map (value and bootstrap sd) and for the cascade:
   `split_cost = min(1, (sqrt(1 + z²) − 1) / (sqrt(10) − 1))`, `z = |Δ| / sqrt(sd² + (0.1 · measured)²)`, and the distance is
   `Ds = (D6 + 0.2 · split_cost) / 1.2`, with D6 the distance of the six feature families.
3. **Templates between the grid nodes.** An emulator (`src/dmft_ml/emulator.py` for IPT, `src/dmft_ml/nca_grid.py` for NCA)
   gives cascades at any point; it is exact at the grid nodes.
4. **Blind fits** (`place.py`): θ, ε, w0/w1 (and strain for NCA) all free, on the 86 IPT cascades and on the 344 NCA
   cascades. The distance is flat in θ for all four maps, so θ cannot be read from the spectra with this matcher.
5. **θ from the papers** (`fit_fixed_theta.py`): θ is set to the value the papers get from the moiré period (clipped to the
   grid range 1.00–1.10°; Oh 1c, 1.13°, is fitted at 1.10°), and ε (4–10, step 0.5), w0/w1 (0.7 / 0.8 / 0.9) and strain
   (0 / 0.1 / 0.2 / 0.4 %) are scanned with NCA templates. This gives `submission/task3_experiments.csv`.
6. **Yardstick:** the same distance for the 60 dev pseudo-experiments (all 60 placed at their true node).

## Results
Table 2 of the report. Distance `Ds` (0 = all features agree); correct matches of the 60 dev pseudo-experiments give
0.19 (median), at most 0.50.

| | Wong 1c | Wong 3a | Choi 4a | Oh 1c |
|---|---|---|---|---|
| θ (°): paper / IPT blind / NCA | 1.06 / 1.02 / 1.06 | 1.05 / 1.005 / 1.05 | 1.06 / 1.05 / 1.06 | 1.13 / 1.04 / 1.10 (grid edge) |
| ε: IPT / NCA (near-best) | 7 / 4.5 (4–9.5) | 8.75 / 9.5 (7.5–9.5) | 9.75 / 10 (10) | 6.75 / 5.5 (4.5–10) |
| w0/w1: IPT / NCA | 0.8 / 0.7 | 0.8 / 0.8 | 0.7 / 0.7 | 0.8 / 0.8 |
| strain (%): paper / NCA (near-best) | 0.1 / 0.1 (0.1–0.4) | 0.2 / 0.2 (0.2) | – / 0.2 (0.2) | 0.4 / 0.2 (0.1–0.4) |
| splitting at ν = 0 (meV): measured / IPT / NCA | 45.4 / 46.5 / 44.7 | 37.0 / 37.0 / 35.9 | 31.6 / 30.8 / 31.8 | 50.0 / 47.4 / 52.4 |
| distance: IPT / NCA | 0.61 / 0.61 | 0.61 / 0.61 | 0.65 / 0.65 | 0.64 / 0.63 |

- **θ is not determined by the spectra.** The best distance changes by only 0.013–0.059 between 1.00° and 1.10° for the
  measured maps (dev pseudo-experiments: 0.52–0.54 one grid step away, 0.20 at the true θ). The blind IPT θ lies 0.01–0.09°
  below the papers' values; hence θ is preset in the final fit.
- **Strain.** With θ preset, zero strain is excluded for all four maps. The minimum lies at the reported strain for Wong 1c
  and Wong 3a; Choi 4a (no strain reported) gives 0.2 %. For Oh 1c the distance is flat between 0.1 and 0.4 % (within 0.001),
  and ε and w0/w1 are not constrained.

## Run
```bash
python task3/place.py --split              # blind fit, IPT templates   -> results/place_ipt_split/
python task3/place.py --nca --split        # blind fit, NCA templates   -> results/place_nca_split/
python task3/fit_fixed_theta.py            # θ from the papers, NCA     -> results/fixed_theta/result.json, profiles.png
python task3/fit_fixed_theta.py compare    # best cascade next to each measured map
python task3/write_experiments_csv.py      # -> submission/task3_experiments.csv
for s in ipt nca plot summary narrow table; do python task3/figures.py $s; done   # report figures -> figures_report/
```
`figures_report/`: `t3_profiles_narrow` (Figure 3: distance against θ and strain), `t3_maps` (Figure 4: measured map
and best cascade), `t3_params.tex` (Table 2), plus `t3_ipt_fail`, `t3_theta_flat`, `t3_nca_fixed`, `t3_strain`, `t3_profiles`
and `numbers.json` (all numbers quoted in the report).

## `submission/task3_experiments.csv`
| column | meaning |
|---|---|
| `dataset`, `panel`, `label` | measured map (organisers' dataset names) |
| `theta`, `theta_source` | twist angle in degrees; `paper`: preset from the publication, not fitted |
| `eps`, `eps_near_min`, `eps_near_max` | best ε and the range of ε among the near-best templates |
| `w0w1`, `w0w1_near` | best w0/w1 and the values among the near-best templates (`;`-joined) |
| `strain_percent`, `strain_near` | best heterostrain (%) and the values among the near-best templates |
| `distance` | `Ds` of the best template (dev pseudo-experiments at their true node: median 0.19, max 0.50) |
| `splitting_meV`, `splitting_measured_meV` | splitting at neutrality of the best template and of the measured map |

Near-best: templates within 0.02 of the best distance. This is a spread, not a statistical interval.

## Files
| file | what |
|---|---|
| `place.py` | blind fit (IPT or NCA templates), shared pieces (panels, splitting, distance) |
| `fit_fixed_theta.py` | fit with θ from the papers |
| `figures.py` | report figures and Table 2 |
| `write_experiments_csv.py` | the submission table |
| `panels.py` | loader of the measured maps |
| `nca_344/` | the 344 NCA cascades (dataset, CC BY 4.0, see its README) |
| `nca_solver/` | how the cascades were computed (DMFT with the NCA solver, THF model with heterostrain) |
