"""Simulated validation set: grid cascades through the pseudo-experiment profiles (same recipe as the hackathon set).

uv run python scripts/make_sim_set.py --n 100 --seed 7 --out data/sim/val
Stress sets (beyond the challenge's levels), e.g.:
uv run python scripts/make_sim_set.py --n 60 --seed 21 --levels x3:3,x4:4 --profiles miscalibrated,mixed --out data/sim/stress
Writes <out>/maps.npz (bias, gate_i, didv_i per map) and <out>/truth.json (list of answer dicts, dev_answers format).
Run seed != 2026 (the organisers' set).
"""

import argparse
import json
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo

import dmft_ml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="maps per level")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(dmft_ml.DATA_DIR / "sim" / "val"))
    ap.add_argument(
        "--levels", default="", help="name:multiplier,... (default: easy 0.5, medium 1, hard 2)"
    )
    ap.add_argument(
        "--profiles", default="", help="comma-separated subset of profiles (default: all four)"
    )
    a = ap.parse_args()
    levels = (
        {k: float(v) for k, v in (x.split(":") for x in a.levels.split(","))}
        if a.levels
        else LEVELS
    )
    profiles = a.profiles.split(",") if a.profiles else list(PROFILES)
    assert a.seed != 2026
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    index = ch.theory_index()
    cache = {}
    arrays, truth = {}, []
    k = 0
    for level, scale in levels.items():
        profs = [profiles[i % len(profiles)] for i in range(a.n)]
        rng.shuffle(profs)
        for prof in profs:
            r0 = index[rng.integers(len(index))]
            if r0["name"] not in cache:
                cache[r0["name"]] = ch.load_theory(r0["name"])
            seed = int(rng.integers(2**31))
            r = np.random.default_rng(seed)
            p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(cache[r0["name"]], p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
            pid = f"sim_{k:04d}"
            k += 1
            arrays[f"{pid}_bias"] = pe["bias"].astype(np.float32)
            arrays[f"{pid}_gate"] = pe["gate"].astype(np.float32)
            arrays[f"{pid}_didv"] = pe["didv"].astype(np.float32)
            truth.append(
                {
                    "id": pid,
                    "level": level,
                    "profile": prof,
                    "theta": r0["theta"],
                    "eps": r0["eps"],
                    "w0w1": r0["w0w1"],
                    "cascade": r0["name"],
                    "params": p,
                }
            )
        print(level, a.n)
    np.savez_compressed(out / "maps.npz", **arrays)
    (out / "truth.json").write_text(json.dumps(truth))
    print("wrote", out)


if __name__ == "__main__":
    main()
