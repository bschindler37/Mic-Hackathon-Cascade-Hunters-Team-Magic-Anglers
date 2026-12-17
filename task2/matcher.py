"""Feature matcher: calib_match's calibration and search budget, with the feature distance in every stage.

    m = FeatureMatcher(load_model("task2/model.json"))
    out = m.predict(didv, bias, gate)

Uses only Config (search grid, steps, limits) of dmft_ml.calib_match. No correlation and no pixel-fitted parameter enters."""
import json
import pickle
import time
from pathlib import Path

import numpy as np
from dmft_ml.calib_match import Config

import loss as L
from extract import DATA, extract_obs

CFG = Config()
GRID = np.array([[a, b, d, e, 0.0] for a in CFG.coarse_vcnp for b in CFG.coarse_dv for d in CFG.coarse_cnl for e in CFG.coarse_de0])
LIM = 1.2 * np.array(CFG.ranges, float)
STEP = np.array(CFG.refine_step, float)
NAMES = ("V_cnp", "dV_rel", "c_nl", "dE0", "gamma")

MODEL0 = dict(w=L.W0, b=L.B0, floors=L.FLOOR0, lam=0.0, tau=0.02, preq=(1.25, 0.02), coarse_soft=4.0, softs=(3.0, 2.0, 1.5, 1.0, 1.0, 1.0), n_refine=12, n_start=1,
              prior=None)
ARRAYS = ("w", "b", "floors", "softs", "preq")


def as_model(m):
    m = {**MODEL0, **m}
    return {k: np.asarray(v, float) if k in ARRAYS else v for k, v in m.items()}


def save_model(m, path):
    Path(path).write_text(json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in m.items()}, indent=1))


def load_model(path):
    return as_model(json.loads(Path(path).read_text()))


def load_templates():
    T = pickle.loads((DATA / "templates.pkl").read_bytes())
    return T["index"], L.pack_bank(T["feats"])


class FeatureMatcher:
    def __init__(self, model, templates=None):
        self.m = as_model(model)
        self.index, self.B = templates or load_templates()
        self.par = np.array([[r["theta"], r["eps"], r["w0w1"]] for r in self.index])

    # ---------------------------------------------------------------- calibration and shortlist
    def coarse(self, o):
        m = self.m
        return L.coarse_scan(o, self.B, GRID, m["floors"], m["b"], m["w"], m["lam"], m["coarse_soft"], m["preq"])

    def at(self, o, c, p, w=None):
        """D, family costs and unsupported fractions at a given p."""
        m, cost, unk = self.m, np.empty(6), np.empty(6)
        D = L.evaluate(o, self.B, c, np.asarray(p, float), m["floors"], m["b"], m["w"] if w is None else w, m["lam"], 1.0, m["preq"], True, cost, unk, np.empty((0, 3)), np.zeros(1, np.int64))
        return D, cost, unk

    def fit(self, o, c, starts, free=None):
        m, best = self.m, None
        free = np.ones(5, np.int64) if free is None else np.asarray(free, np.int64)
        for p0 in starts:
            cost, unk = np.empty(6), np.empty(6)
            D, p, n = L.refine(o, self.B, c, np.asarray(p0, float), STEP, LIM, free, m["floors"], m["b"], m["w"], m["lam"], m["softs"], m["preq"], cost, unk)
            if best is None or D < best["D"]:
                best = dict(D=D, p=p, cost=cost, unk=unk, n=n)
        return best

    def fit_pool(self, o, extra=(), free=None, everything=False):
        """Coarse scan of all templates, refinement of the best n_refine. extra: more candidates (training only)."""
        C = self.coarse(o)
        order = np.argsort(C.min(1), kind="stable")
        pool = list(order) if everything else list(order[: self.m["n_refine"]]) + [c for c in extra if c not in order[: self.m["n_refine"]]]
        fits = {int(c): self.fit(o, int(c), GRID[np.argsort(C[c], kind="stable")[: self.m["n_start"]]], free) for c in pool}
        return fits, order, C.min(1)

    # ---------------------------------------------------------------- decision
    def decode(self, ids, D, tau=None):
        """calib_match's decoder: softmax(-D / tau), then the most probable value of each parameter separately."""
        ids, D = np.asarray(ids, int), np.asarray(D, float)
        w = np.exp(-(D - D.min()) / (tau or self.m["tau"]))
        w /= w.sum()
        out = {}
        for k, name in enumerate(("theta", "eps", "w0w1")):
            v = self.par[ids, k]
            u = np.unique(v)
            q = np.array([w[v == x].sum() for x in u])
            out[name] = float(u[np.argmax(q)])
            mu = float(w @ v)
            s = float(np.sqrt(w @ (v - mu) ** 2)) if k < 2 else float(np.sqrt(q.max() * (1 - min(q.max(), 1.0)))) * 0.2
            out[name + "_sigma"] = max(s, CFG.floors[k])
        j = int(np.argmin(D))
        s = np.sort(D)
        return out | dict(best=int(ids[j]), cascade=self.index[ids[j]]["name"], score=float(D[j]), gap=float(s[1] - s[0]) if len(s) > 1 else np.nan)

    def prior_only(self):
        c = self.m["prior"] if self.m["prior"] is not None else 0
        r = self.index[c]
        return dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], theta_sigma=0.04, eps_sigma=2.0, w0w1_sigma=0.1, best=c, cascade=r["name"], score=np.nan, gap=np.nan, failed=True)

    def predict_features(self, f, free=None, extra=()):
        """Prediction from one cached extraction. `failed` flags an empty observation (train-only prior prediction)."""
        if "error" in f or not len(f["E"]):
            return self.prior_only() | dict(fits={}, order=[])
        o = L.pack_obs(f)
        if not o.req.any():
            return self.prior_only() | dict(fits={}, order=[])
        fits, order, cmin = self.fit_pool(o, free=free)
        ids = list(fits)
        out = self.decode(ids, [fits[c]["D"] for c in ids])
        b = fits[out["best"]]
        return out | dict(failed=False, nuisance=dict(zip(NAMES, map(float, b["p"]))), at_bound=[n for n, v, l in zip(NAMES, b["p"], LIM) if abs(abs(v) - l) < 1e-9], fits=fits, order=[int(c) for c in order], n_eval=sum(v["n"] for v in fits.values()))

    def predict(self, didv, bias, gate, free=None):
        t = time.perf_counter()
        f = extract_obs(didv, bias, gate)
        t1 = time.perf_counter()
        out = self.predict_features(f, free)
        return out | dict(t_extract=t1 - t, t_match=time.perf_counter() - t1)
