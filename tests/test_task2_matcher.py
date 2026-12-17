"""Unit tests of the task 2 feature matcher: uv run pytest -q tests/test_task2_matcher.py"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task2"))
import dmft_ml  # noqa: E402, F401
import loss as L  # noqa: E402
from cascade_hunters._pseudoexp import gate_to_nu  # noqa: E402
from matcher import MODEL0, FeatureMatcher, as_model  # noqa: E402

NODES = np.round(np.arange(-4, 4.0001, 0.1), 3)
W = L.W0


def feats(nu, tracks, gate=None, se=0.1, prom=None):
    """Feature table of ideal branches. tracks: functions E(nu), NaN = no peak."""
    r = []
    for b, f in enumerate(tracks):
        for j, n in enumerate(nu):
            e = f(n)
            if np.isfinite(e) and abs(e) <= 60:
                r.append((j, e, b))
    r.sort()
    j, E, b = (np.array([x[k] for x in r]) for k in range(3)) if r else (np.zeros(0, int), np.zeros(0), np.zeros(0, int))
    n = len(r)
    d = dict(nu=np.asarray(nu, float), j=j.astype(int), E=E.astype(float), se=np.full(n, se), prom=np.full(n, 0.5) if prom is None else prom[b.astype(int)], cred=np.ones(n, bool),
             why=np.full(n, ""), R=np.ones(n), br=b.astype(int), stable=np.ones(n, bool), thr=np.full(len(nu), 0.02))
    return d | (dict(near=np.arange(81)) if gate is None else dict(gate=np.asarray(gate, float)))


# two incoming branches per side (u falls with h), one companion on the opposite side, no left-right or up-down symmetry
TR = [lambda n: 14 - 20 * n if 0.05 < n < 1.6 else np.nan, lambda n: 26 - 13 * n if 1.2 < n < 3.6 else np.nan, lambda n: -16 + 1.0 * n if 0.4 < n else np.nan,
      lambda n: -(12 - 22 * abs(n)) if -1.5 < n < -0.05 else np.nan, lambda n: 15.0 + 2 * n if n < -0.5 else np.nan]
WRONG = [lambda n, f=f: f(n) * 0.6 + 5 for f in TR]


def scan(p, tracks=TR, n=76):
    """Measured peaks of `tracks` under calibration p, read at the nearest node exactly as the generator does."""
    gate = np.linspace(-37, 37, n)
    nu = np.array([L.gate_nu(g, p) for g in gate])
    k = np.abs(nu) <= 4
    gate, nu = gate[k], nu[k]
    node = NODES[np.abs(nu[:, None] - NODES[None]).argmin(1)]
    at = {round(g, 9): (m, v) for g, m, v in zip(gate, node, nu)}
    T = [lambda g, f=f: f(at[round(g, 9)][0]) + p[3] + p[4] * at[round(g, 9)][1] for f in tracks]
    return feats(gate, T, gate=gate)


P = np.array([0.8, -0.04, 0.06, 0.9, -0.7])
BANK = L.pack_bank([feats(NODES, TR), feats(NODES, WRONG)])


def ev(o, p, c=0, w=W, B=BANK, **k):
    m = as_model(MODEL0 | k)
    cost, unk = np.empty(6), np.empty(6)
    D = L.evaluate(o, B, c, np.asarray(p, float), m["floors"], m["b"], w, m["lam"], 1.0, m["preq"], True, cost, unk, np.empty((0, 3)), np.zeros(1, np.int64))
    return D, cost, unk


def test_gate_inverse_matches_the_generator_and_is_monotone():
    for p in ([0, 0, 0, 0, 0], P, [-1.2, 0.07, -0.12, 0, 0], [0.5, 0.0, 1e-13, 0, 0]):
        g = np.linspace(-36, 36, 101)
        nu = np.array([L.gate_nu(x, np.array(p, float)) for x in g])
        assert np.allclose(nu, gate_to_nu(g, p[0], 9.5 * (1 + p[1]), p[2]), atol=1e-9) and (np.diff(nu) > 0).all()
        assert np.allclose(p[0] + 9.5 * (1 + p[1]) * nu + p[2] * nu**2, g)


@pytest.mark.parametrize("de", [-1.2, 1.2])
@pytest.mark.parametrize("ga", [-1.1, 0.0, 1.1])
def test_signed_bias_shifts(de, ga):
    p = np.array([0.4, 0.02, -0.05, de, ga])
    o = L.pack_obs(scan(p))
    D, cost, _ = ev(o, p)
    assert cost[0] < 0.02 and cost[1] < 0.05 and cost[3] < 1e-6  # doubly empty columns carry the neutral cost
    assert ev(o, p * [1, 1, 1, -1, 1])[1][0] > 0.5 and (ga == 0 or ev(o, p * [1, 1, 1, 1, -1])[1][0] > 0.3)


def test_same_sign_as_the_pixel_renderer():
    """A peak rendered by calib_match at (V_cnp, ..., gamma) must be put back onto its template energy."""
    from dmft_ml.calib_match import _render

    w = np.arange(-90, 90.1, 0.25)
    pos = -12 + 3 * NODES
    B = np.exp(-0.5 * ((w[None] - pos[:, None]) / 2) ** 2)
    gate, V, out = np.linspace(-30, 30, 61), np.linspace(-60, 60, 241), np.empty((241, 61))
    _render(B, -4.0, 0.1, -90.0, 0.25, gate, V, P, False, out)
    for j in range(61):
        nu = L.gate_nu(gate[j], P)
        assert abs(V[out[:, j].argmax()] - P[3] - P[4] * nu - pos[int(np.floor((nu + 4) / 0.1 + 0.5))]) < 0.5


def test_calibration_is_recovered_and_the_right_template_wins():
    fm = FeatureMatcher(MODEL0 | dict(n_start=3), templates=([dict(theta=1.0, eps=4.0, w0w1=0.8, name="a"), dict(theta=1.1, eps=9.0, w0w1=0.7, name="b")], BANK))
    fits, order, _ = fm.fit_pool(L.pack_obs(scan(P)))
    assert order[0] == 0 and fits[0]["D"] < 0.1 < fits[1]["D"]
    assert abs(fits[0]["p"][3] - P[3]) < 0.3 and abs(fits[0]["p"][4] - P[4]) < 0.3
    x = np.linspace(-30, 30, 7)
    nu = lambda p: np.array([L.gate_nu(g, p) for g in x])
    assert np.abs(nu(fits[0]["p"]) - nu(P)).max() < 0.08
    assert (np.abs(fits[1]["p"]) <= 1.2 * np.array([1.3, 0.08, 0.13, 1.3, 1.3]) + 1e-12).all()


def test_side_membership_is_recomputed():
    """An offset that moves columns across nu = 0 changes which side they belong to; a feature-vector shift would not."""
    o = L.pack_obs(scan(np.array([1.2, 0, 0, 0, 0.0])))
    assert ev(o, [1.2, 0, 0, 0, 0])[0] < 0.12 < ev(o, [-1.2, 0, 0, 0, 0])[0]


def test_alignment_equals_hungarian_and_ignores_input_order():
    r = np.random.default_rng(0)
    for _ in range(300):
        a, b = (np.cumsum(r.uniform(2.5, 9, r.integers(0, 7))) - 15 for _ in range(2))  # resolved peaks, >= 2.5 meV apart
        ua, ub = r.integers(0, 2, len(a)), r.integers(0, 2, len(b))
        C = np.array([[L.rho((x - y) / 0.8) for y in b] for x in a]).reshape(len(a), len(b))
        t, den = L.align(C, ua, len(a), ub, len(b), np.empty(max(len(a), 1), int))
        G = np.zeros((len(a) + len(b),) * 2)  # dummy nodes for both sides
        G[: len(a), : len(b)] = (ua[:, None] + ub[None]) * C
        G[: len(a), len(b) :] = ua[:, None]
        G[len(a) :, : len(b)] = ub[None]
        i, k = linear_sum_assignment(G)
        assert den == ua.sum() + ub.sum() and np.isclose(t, G[i, k].sum())
    f = scan(P)
    q = np.random.default_rng(1).permutation(len(f["E"]))
    g = {k: v[q] if isinstance(v, np.ndarray) and len(v) == len(q) else v for k, v in f.items()}
    assert not np.array_equal(f["E"], g["E"]) and np.isclose(ev(L.pack_obs(f), P)[0], ev(L.pack_obs(g), P)[0])


def test_missing_optional_and_outside():
    f = scan(P)
    o = L.pack_obs(f)
    base = ev(o, P)[1]
    drop = {k: v[f["br"] != 2] if isinstance(v, np.ndarray) and len(v) == len(f["E"]) else v for k, v in f.items()}
    lost = ev(L.pack_obs(drop), P)[1]
    assert lost[0] > base[0] + 0.1  # a confidently absent companion costs
    amb = dict(f, R=np.where(f["br"] == 2, 0.5, 1.0))
    assert ev(L.pack_obs(amb), P)[1][0] < 0.02  # an ambiguous one does not
    far = ev(o, [-1.56, -0.09, 0.0, 0, 0])
    assert (np.array([abs(L.gate_nu(g, np.array([-1.56, -0.09, 0.0, 0, 0]))) for g in o.gate]) > 4.05).any() and far[1][0] > base[0]


def test_outside_columns_cost_one():
    f = feats(np.array([60.0, 61.0, 62.0]), [lambda g: 5.0], gate=np.array([60.0, 61.0, 62.0]))
    _, cost, _ = ev(L.pack_obs(f), np.zeros(5))
    assert cost[0] == 1 and cost[1] == 1


def test_empty_support_is_neutral_and_flagged():
    o = L.pack_obs(feats(np.linspace(-9, 9, 19), [lambda g: np.nan], gate=np.linspace(-9, 9, 19)))
    empty = L.pack_bank([feats(NODES, [lambda n: np.nan, lambda n: 5.0 if n == 4.0 else np.nan])])
    _, cost, unk = ev(o, np.zeros(5), B=empty)
    assert np.allclose(cost[[0, 2, 3, 4, 5]], L.B0[[0, 2, 3, 4, 5]]) and (unk[[0, 2, 3, 4, 5]] == 1).all()
    f = scan(P)
    fm = FeatureMatcher(MODEL0 | dict(prior=1), templates=([dict(theta=1.0, eps=4.0, w0w1=0.8, name="a"), dict(theta=1.1, eps=9.0, w0w1=0.7, name="b")], BANK))
    r = fm.predict_features({k: v[:0] if isinstance(v, np.ndarray) and len(v) == len(f["E"]) else v for k, v in f.items()})
    assert r["failed"] and r["theta"] == 1.1
    assert fm.predict_features(dict(error="x"))["failed"]


def test_widths_bounds():
    """Exact width, lower limit, and two limits."""
    ev_, n = np.zeros((2, 3, L.NEV, 5)), np.zeros((2, 3), int)
    h = np.arange(0.1, 1.05, 0.1)
    u = 14 - 20 * h
    one = np.ones(10, int)
    L.track_events(h, u, np.full(10, 0.1), one, np.arange(10), 10, ev_, n, 0)
    assert n[0].tolist() == [1, 1, 1] and np.isclose(ev_[0, 0, 0, 0], 0.5) and np.isclose(ev_[0, 1, 0, 0], 0.4) and np.isclose(ev_[0, 2, 0, 0], 0.4) and ev_[0, 2, 0, 3] == 0
    L.track_events(h[:7], u[:7], np.full(7, 0.1), one, np.arange(7), 7, ev_, n, 1)
    assert ev_[1, 2, 0, 3] == 1 and ev_[1, 2, 0, 0] <= 0.2 + 1e-9  # censored: longest observed stretch
    n[:] = 0
    col = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 10])  # unsupported gap in the middle of the stay
    L.track_events(h, u, np.full(10, 0.1), one, col, 10, ev_, n, 0)
    assert (ev_[0, 2, : n[0, 2], 3] == 1).all() and n[0, 2] >= 1  # no width is interpolated through it


def test_free_mask_and_limits():
    fm = FeatureMatcher(MODEL0, templates=([dict(theta=1.0, eps=4.0, w0w1=0.8, name="a"), dict(theta=1.1, eps=9.0, w0w1=0.7, name="b")], BANK))
    fits, _, _ = fm.fit_pool(L.pack_obs(scan(P)), free=[1, 1, 1, 0, 0])
    assert all((f["p"][3:] == 0).all() for f in fits.values())


def test_pure_path_never_calls_pixels(monkeypatch):
    import dmft_ml.calib_match as cm

    def boom(*a, **k):
        raise AssertionError("pixel similarity used")

    for n in ("_corr", "_render"):
        monkeypatch.setattr(cm, n, boom)
    for n in ("fit_all", "_score", "_refine", "prep_obs", "_build", "predict"):
        monkeypatch.setattr(cm.CalibMatcher, n, boom)
    r = np.random.default_rng(0)
    V, gate = np.linspace(-75, 74.6, 188), np.arange(-36, 37.0)
    M = 0.2 + sum(np.nan_to_num(np.exp(-0.5 * ((V[:, None] - np.array([f(g / 9.5) for g in gate])) / 3) ** 2)) for f in TR) + 0.005 * r.normal(size=(188, 73))
    fm = FeatureMatcher(MODEL0, templates=([dict(theta=1.0, eps=4.0, w0w1=0.8, name="a"), dict(theta=1.1, eps=9.0, w0w1=0.7, name="b")], BANK))
    out = fm.predict(M, V, gate)
    assert not out["failed"] and out["cascade"] == "a"
    T2 = Path(__file__).resolve().parents[1] / "task2"
    src = (T2 / "matcher.py").read_text() + (T2 / "loss.py").read_text()
    assert "import Config" in src and "CalibMatcher(" not in src and "_corr(" not in src
