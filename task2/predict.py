"""Task 2: predictions of the frozen feature matcher for the dev and test pseudo-experiments.

    uv run python task2/predict.py             # about 2-5 min with 8 processes
    uv run python scripts/score.py submission/task2_dev.csv
    uv run python scripts/check_submission.py submission/task2_test.csv

Writes submission/task2_{dev,test}.csv (id, theta, eps, w0w1 and their sigmas). The model (task2/model.json, fixed before dev and test
were scored) is used unchanged; nothing is tuned here. The features of the 86 IPT
cascades are cached in data/task2/templates.pkl on the first run.
"""

import pickle
import sys
from multiprocessing import get_context

import dmft_ml  # noqa: I001  (first: sets the dataset path)
import cascade_hunters as ch
import pandas as pd

T2 = dmft_ml.REPO_ROOT / "task2"
sys.path.insert(0, str(T2))
import extract as X  # noqa: E402
from matcher import FeatureMatcher, load_model  # noqa: E402

COLS = ("theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma")
_m = None


def one(a):
    global _m
    split, i = a
    if _m is None:
        _m = FeatureMatcher(load_model(T2 / "model.json"))
    pe = ch.load_pseudo(i, split)
    o = _m.predict(pe["didv"], pe["bias"], pe["gate"])
    return dict(id=i, **{k: o[k] for k in COLS}), bool(o["failed"]), bool(o.get("at_bound"))


if __name__ == "__main__":
    X.DATA.mkdir(parents=True, exist_ok=True)
    f = X.DATA / "templates.pkl"
    with get_context("spawn").Pool(8) as pool:
        if not f.exists():
            idx = ch.theory_index()
            feats = pool.map(X.extract_template, [r["name"] for r in idx])
            f.write_bytes(pickle.dumps(dict(index=idx, feats=feats)))
        for split, n in (("dev", 60), ("test", 240)):
            ids = ch.pseudo_ids(split)
            assert len(ids) == n, (split, len(ids))
            res = pool.map(one, [(split, i) for i in ids], chunksize=4)
            rows = [r[0] for r in res]
            assert [r["id"] for r in rows] == list(ids)
            out = dmft_ml.REPO_ROOT / "submission" / f"task2_{split}.csv"
            pd.DataFrame(rows).to_csv(out, index=False)
            print(split, len(rows), "extraction failures", sum(r[1] for r in res), "fits at a limit", sum(r[2] for r in res), "->", out.name)
