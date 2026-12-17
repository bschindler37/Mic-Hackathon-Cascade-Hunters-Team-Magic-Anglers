# Stretch experiment: an emulator of the NCA cascades

Returns a full cascade A(ω, ν) for any (θ, ε, w0/w1, strain) inside the grid, trained on the 344 NCA cascades of
`task3/nca_344/`. Task 3 uses it for templates between the grid nodes.

**Design** (`src/dmft_ml/emulator.py`, `src/dmft_ml/nca_grid.py`): the prediction is a weighted sum of the training cascades.
The weights are a Gaussian-process mean over the four parameters plus the residual of the GP at the nodes, interpolated
linearly between the nodes (Delaunay). This makes the emulator exact at every grid node and smooth between them. Strain is the
fourth coordinate; strained cascades are not particle-hole symmetric, so the full filling range −4..4 is emulated.

## Run
```bash
python stretch-experiments/emulator/demo.py            # exactness at a node, prediction time, demo.png
python stretch-experiments/emulator/leave_one_out.py   # each of the 344 cascades predicted from the other 343 -> leave_one_out.json
```

`demo.png`: a computed cascade, the emulated cascade at the same node, and emulated cascades between the nodes (θ 1.05°,
ε 9.5, w0/w1 0.8 at strain 0 / 0.2 / 0.4 %). `leave_one_out.json`: per cascade, Pearson correlation and relative L2 error of
the emulated map against the computed one (matcher view: broadened, |E| ≤ 60 meV, column-normalised), next to the nearest
other grid cascade as baseline; summary per strain plane.
