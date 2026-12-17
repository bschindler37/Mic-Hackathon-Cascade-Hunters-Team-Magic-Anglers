# Task 2: identify (θ, ε, w0/w1) of the pseudo-experiments by matching line features

**Submission:** `submission/task2_test.csv` (240 test maps, with sigmas). Dev: `submission/task2_dev.csv`, near-hit score
**1.000** (easy 1.00 / medium 1.00 / hard 1.00, all 60 exact), coverage within 2σ 1.00.

## Method
1. **Features.** The task 1 detector (`task1/`) finds the bright cascade lines of a map: peak energies per filling column,
   linked into lines. From them come six feature families: line energies; number of lines and whether one sits at zero bias;
   fillings where a line crosses zero bias; line slopes; spacing of neighbouring lines; pinned windows and jumps
   (`extract.py`). The same is done once for all 86 IPT cascades of the grid, broadened like an instrument (cached in
   `data/task2/templates.pkl`).
2. **Calibration.** For every candidate cascade the matcher fits five instrument errors: gate offset ν0, lever arm a, gate
   curvature b, bias offset E0, bias drift d, with ν = ν0 + a ν_g + b ν_g², E = eV − E0 − dν (`loss.py`, `matcher.py`;
   coarse grid, then refinement from 3 starts).
3. **Distance and decision.** The mismatch of each family is a robust cost in [0, 1] after optimal assignment of measured to
   template lines; the distance is their weighted sum. The candidate with the smallest distance wins; θ, ε, w0/w1 and their
   sigmas come from a softmax over the distances (temperature τ).
4. **Learning.** Family weights, noise floors and τ are learned by supervised listwise ranking on simulated maps with known
   parameters (`train.py`, 400 maps per level for training, 100 for validation; generated with the organisers' pseudo-
   experiment recipe, `scripts/make_sim_set.py`). The result is `model.json` (`model_initial.json`: the fixed starting
   weights). Line energies carry most of the weight. Dev and test were never used for training or selection.

## Run
```bash
uv run python task2/predict.py                         # frozen model -> submission/task2_{dev,test}.csv (a few minutes, 8 processes)
uv run python scripts/score.py submission/task2_dev.csv # organisers' scorer on dev
uv run python scripts/check_submission.py submission/task2_test.csv
```

Retraining the weights (optional; not needed for the submission):
```bash
uv run python scripts/make_sim_set.py --n 400 --seed 41 --out data/sim/feat_train
uv run python scripts/make_sim_set.py --n 100 --seed 42 --out data/sim/feat_val
uv run python task2/extract.py feat_train feat_val
uv run python task2/train.py                           # -> task2/model.json, model_initial.json, train_log.json
```

Unit tests: `uv run pytest -q tests/test_task2_matcher.py`.
