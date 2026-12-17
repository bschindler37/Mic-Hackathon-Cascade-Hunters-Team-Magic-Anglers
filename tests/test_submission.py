"""Checks of the submission files and the shared pieces: uv run pytest -q tests/"""

import sys

import numpy as np
import pandas as pd
import pytest

import dmft_ml
from dmft_ml import nca_grid as G

ROOT = dmft_ml.REPO_ROOT
COLS = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
HAVE_DATA = (dmft_ml.LOCAL_DATASET / "pseudo").is_dir()


@pytest.mark.parametrize("split,n", [("test", 240), ("dev", 60)])
def test_task2_csv_format(split, n):
    d = pd.read_csv(ROOT / "submission" / f"task2_{split}.csv")
    assert list(d.columns) == COLS
    assert len(d) == n and d["id"].is_unique
    assert np.isfinite(d[COLS[1:]].to_numpy(float)).all()
    assert (d[["theta_sigma", "eps_sigma", "w0w1_sigma"]] > 0).all().all()


@pytest.mark.skipif(not HAVE_DATA, reason="dataset not downloaded (scripts/get_data.py)")
def test_task2_ids_are_the_dataset_ids():
    import cascade_hunters as ch

    for split in ("test", "dev"):
        d = pd.read_csv(ROOT / "submission" / f"task2_{split}.csv")
        assert set(d["id"]) == set(ch.pseudo_ids(split))


@pytest.fixture(scope="module")
def bank():
    return G.load_npz_bank()


def test_nca_bank(bank):
    assert len(bank.names) == 344
    assert bank.Af.shape == (344, 81, 401) and bank.Ac.shape == bank.Af.shape
    assert sorted({round(s, 2) for s in bank.params[:, 3]}) == [0.0, 0.1, 0.2, 0.4]
    assert bank.valid.mean() > 0.9


def test_emulator_is_exact_at_a_node(bank):
    em = G.NcaGridEmulator(bank).fit()
    i = bank.names.index("th1.06_e10_w0.7_s0.2")
    c = em.predict(*bank.params[i])
    assert np.abs(c.Af - bank.Af[i]).max() <= 1e-4 * bank.Af[i].max()


def test_split_cost():
    sys.path.insert(0, str(ROOT / "task3"))
    import place

    meas = [40.0, 1.0]
    s = np.hypot(1.0, 0.1 * 40.0)
    c = place.split_cost(meas, [40.0, 40.0 + 3 * s, 40.0 + 10 * s, np.nan])
    assert c[0] == 0.0 and c[1] == pytest.approx(1.0) and c[2] == 1.0 and c[3] == 0.5
    assert place.combine(0.6, 0.5) == pytest.approx((0.6 + 0.2 * 0.5) / 1.2)
