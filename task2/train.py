"""Fit floors, missing costs, weights and temperature on feat_train. Select settings on feat_val. Nothing else is read.

    uv run python task2/train.py            # -> model.json (frozen), model_initial.json, train_log.json

1. floors: robust spread of matched residuals of the CORRECT template at its fitted p (train), minus local uncertainties.
   b_f: mean known mismatch of 3 random WRONG templates per train map at their fitted p.
2. structural settings with the initial weights on validation (weighted near, exact, then listwise loss).
3. for each lam: alternate (a) refinement of all 86 templates on train with the current weights, keeping every start as a
   nuisance hypothesis, (b) weights and temperature by the listwise objective, for three shrinkage strengths.
Generator nuisances, profile and map order are never used. Level only weights the training loss."""
import json
import pickle
import time
from collections import Counter
from multiprocessing import get_context

import numpy as np

import loss as L
from extract import DATA, HERE, load_set
from matcher import GRID, FeatureMatcher, as_model, load_templates, save_model

LW = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
SEED = 20261216
G = {}


# ------------------------------------------------------------------ workers
def init(sets):
    G["tmpl"] = load_templates()
    G["obs"] = {}
    for s in sets:
        F = pickle.loads((DATA / f"feats_{s}.pkl").read_bytes())
        G["obs"][s] = {i: None if "error" in f or not len(f["E"]) else L.pack_obs(f) for i, f in F.items()}


def align_all(a):
    """All 86 templates, every start kept: costs (86, n_start, 6), unk, p."""
    s, i, model = a
    o, fm = G["obs"][s][i], FeatureMatcher(model, G["tmpl"])
    C = fm.coarse(o)
    H = fm.m["n_start"]
    cost, unk, P = np.empty((86, H, 6)), np.empty((86, H, 6)), np.empty((86, H, 5))
    for c in range(86):
        for h, g in enumerate(np.argsort(C[c], kind="stable")[:H]):
            b = fm.fit(o, c, GRID[g : g + 1])
            cost[c, h], unk[c, h], P[c, h] = b["cost"], b["unk"], b["p"]
    return i, cost, unk, P, np.argsort(C.min(1), kind="stable")


def run_pool(a):
    """Evaluation path: exactly FeatureMatcher.predict_features on the packed observation."""
    s, i, model, free = a
    o, fm = G["obs"][s][i], FeatureMatcher(model, G["tmpl"])
    fits, order, _ = fm.fit_pool(o, free=free)
    ids = list(fits)
    D = np.array([fits[c]["D"] for c in ids])
    return i, dict(ids=ids, D=D, order=order, cost=np.array([fits[c]["cost"] for c in ids]), unk=np.array([fits[c]["unk"] for c in ids]), p=np.array([fits[c]["p"] for c in ids]), out=fm.decode(ids, D))


def calib_stats(a):
    s, i, model, y, wrong = a
    o, fm = G["obs"][s][i], FeatureMatcher(model, G["tmpl"])
    C = fm.coarse(o)
    f = {c: fm.fit(o, c, GRID[np.argsort(C[c], kind="stable")[: fm.m["n_start"]]]) for c in [y, *wrong]}
    return L.residuals(o, fm.B, y, f[y]["p"], fm.m), np.array([f[c]["cost"] for c in wrong]), np.array([f[c]["unk"] for c in wrong])


# ------------------------------------------------------------------ statistics
def near_matrix(par):
    d = np.abs(par[:, None] - par[None])
    return (d[..., 0] <= 0.021) & (d[..., 1] <= 1.0001) & (d[..., 2] < 1e-6)


def summary(R, T, par, near):
    """Weighted near, exact, joint-MAP exact, shortlist recall and listwise loss from pool results."""
    lev = {k: [] for k in LW}
    nll = wt = 0.0
    for i, r in R.items():
        y, o = T[i]["y"], r["out"]
        t = par[y]
        hit = abs(o["theta"] - t[0]) <= 0.021 and abs(o["eps"] - t[1]) <= 1.0001 and abs(o["w0w1"] - t[2]) < 1e-6
        ex = abs(o["theta"] - t[0]) < 1e-6 and abs(o["eps"] - t[1]) < 1e-6 and abs(o["w0w1"] - t[2]) < 1e-6
        lev[T[i]["level"]].append((hit, ex, o["best"] == y, y in r["ids"]))
        z = -r["D"] / 0.03  # fixed scale: a loss for comparing alignment settings before tau is fitted
        z -= np.logaddexp.reduce(z)
        w = LW[T[i]["level"]]
        nll -= w * (z[r["ids"].index(y)] if y in r["ids"] else -20.0)
        wt += w
    m = {k: np.mean(v, 0) for k, v in lev.items() if v}
    a = np.concatenate([np.array(v, float) for v in lev.values() if v])
    return dict(near=float(sum(LW[k] * m[k][0] for k in m) / sum(LW[k] for k in m)), exact=float(a[:, 1].mean()), map_exact=float(a[:, 2].mean()), recall12=float(a[:, 3].mean()), nll=float(nll / wt))


def estimate(pool, model, ids, T, rng):
    """(floors, b, residual table)."""
    jobs = [("feat_train", i, model, T[i]["y"], list(rng.choice([c for c in range(86) if c != T[i]["y"]], 3, replace=False))) for i in ids]
    out = pool.map(calib_stats, jobs, chunksize=8)
    rec = np.concatenate([o[0] for o in out])
    cost, unk = np.concatenate([o[1] for o in out]), np.concatenate([o[2] for o in out])
    fl, info = [], {}
    for k, name in enumerate(L.FLOORS):
        r = rec[rec[:, 0] == k]
        sp = 1.4826 * np.median(np.abs(r[:, 1] - np.median(r[:, 1])))
        fl.append(max(np.sqrt(max(sp**2 - np.median(r[:, 2]), 0.0)), L.FLOOR_MIN[k]))
        info[name] = dict(n=len(r), robust_spread=float(sp), median_local_sd=float(np.sqrt(np.median(r[:, 2]))), floor=float(fl[-1]), at_minimum=bool(fl[-1] == L.FLOOR_MIN[k]))
    b = ((cost - model["b"] * unk).sum(0) / np.maximum((1 - unk).sum(0), 1e-9)).clip(0.05, 1.0)
    return np.array(fl), b, info


# ------------------------------------------------------------------ listwise fit
def fit_weights(X, y, lw, near, w0, w_init, tau0, eta):
    """X (n, 86, H, 6) = cost + lam * unk. Softmax weights, positive tau, L2 shrinkage of the logits to the initial table."""
    import torch

    X = torch.as_tensor(X, dtype=torch.float64)
    n = len(y)
    y, lw = torch.as_tensor(y), torch.as_tensor(lw / lw.sum())
    N = torch.as_tensor(near)[y]
    z0 = torch.log(torch.as_tensor(w_init))
    z = torch.log(torch.as_tensor(w0)).clone().requires_grad_(True)
    lt = torch.tensor(float(np.log(tau0)), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([z, lt], max_iter=300, line_search_fn="strong_wolfe", tolerance_grad=1e-9)

    def closure():
        opt.zero_grad()
        D = (X @ torch.softmax(z, 0)).min(2).values
        lp = torch.log_softmax(-D / torch.exp(lt), 1)
        li = -0.7 * lp[torch.arange(n), y] - 0.3 * torch.logsumexp(lp.masked_fill(~N, -torch.inf), 1)
        v = (lw * li).sum() + eta * ((z - z.mean() - z0 + z0.mean()) ** 2).sum()
        v.backward()
        return v

    v = float(opt.step(closure))
    return torch.softmax(z, 0).detach().numpy(), float(torch.exp(lt)), float(closure().detach()), v


def main():
    t0 = time.time()
    log = dict(seed=SEED, numpy=np.__version__)
    index, bank = load_templates()
    par = np.array([[r["theta"], r["eps"], r["w0w1"]] for r in index])
    num = {r["name"]: k for k, r in enumerate(index)}
    near = near_matrix(par)
    T = {}
    for s in ("feat_train", "feat_val"):
        ids, _, tr = load_set(s)
        T[s] = {i: dict(y=num[tr[i]["cascade"]], level=tr[i]["level"]) for i in ids}
    tr, va = T["feat_train"], T["feat_val"]
    prior = Counter(v["y"] for v in tr.values()).most_common(1)[0][0]
    say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
    with get_context("spawn").Pool(7, init, (("feat_train", "feat_val"),)) as pool:
        val = lambda m, free=None: summary(dict(pool.imap_unordered(run_pool, [("feat_val", i, m, free) for i in va], chunksize=4)), va, par, near)
        ids = list(tr)
        ok = ids  # no extraction failures in train (checked by extract.py); kept explicit
        # 1. floors and missing costs
        model = as_model(dict(prior=prior, n_start=3))
        for r in range(2):
            fl, b, info = estimate(pool, model, ok, tr, np.random.default_rng(SEED + r))
            model |= dict(floors=fl, b=b)
            say("floors", fl.round(3), "b", b.round(3))
        log["floors"] = info
        # 2. structural settings, initial weights
        key = lambda s: (round(s["near"], 6), round(s["exact"], 6), -s["nll"])
        best, sb, log["settings"] = model, val(model), []
        say("start", sb)
        for name, opts in (("preq", [(1.25, 0.02), (1.5, 0.03), (1.0, 0.05), (1.0, 0.08)]), ("coarse_soft", [2.0, 3.0, 4.0, 6.0]), ("softs", [(3.0, 2.0, 1.5, 1.0, 1.0, 1.0), (1.0,) * 6, (4.0, 3.0, 2.0, 1.5, 1.0, 1.0, 1.0)]), ("n_start", [1, 3, 6])):
            for v in opts:
                m = as_model(best | {name: v})
                s = val(m)
                log["settings"].append({"name": name, "value": v, **s})
                say(name, v, {k: round(x, 4) for k, x in s.items()})
                if key(s) > key(sb):
                    best, sb = m, s
        model = best
        fl, b, info = estimate(pool, model, ok, tr, np.random.default_rng(SEED + 2))  # floors for the chosen settings
        model |= dict(floors=fl, b=b)
        log["floors"] = info
        say("floors", fl.round(3), "b", b.round(3))
        # 3. weights
        y, lw = np.array([tr[i]["y"] for i in ok]), np.array([LW[tr[i]["level"]] for i in ok])
        cand = []
        for lam in (0.0, 0.1, 0.25):
            w, tau = L.W0.copy(), 0.03
            for r in range(3):
                m = as_model(model | dict(lam=lam, w=w, tau=tau))
                A = {a[0]: a for a in pool.imap_unordered(align_all, [("feat_train", i, m) for i in ok], chunksize=4)}
                X = np.array([A[i][1] + lam * A[i][2] for i in ok])
                if r == 0:  # fixed weights: only the temperature is fitted
                    tau0 = min(np.geomspace(0.003, 0.2, 60), key=lambda t: listwise(X @ L.W0, y, lw, near, t))
                    mi = as_model(m | dict(tau=float(tau0)))
                    s = val(mi)
                    cand.append((s, mi, dict(lam=lam, kind="fixed", round=0)))
                    say("lam", lam, "fixed", {k: round(x, 4) for k, x in s.items()}, "tau", round(float(tau0), 4))
                for eta in (1e-3, 1e-2, 1e-1):
                    we, te, v, _ = fit_weights(X, y, lw, near, w, L.W0, tau, eta)
                    me = as_model(m | dict(w=we, tau=te))
                    s = val(me)
                    cand.append((s, me, dict(lam=lam, kind="learned", round=r, eta=eta, train_objective=v)))
                    say("lam", lam, "round", r, "eta", eta, {k: round(x, 4) for k, x in s.items()}, "w", we.round(3), "tau", round(te, 4), "obj", round(v, 4))
                    if eta == 1e-2:
                        nxt = (we, te)
                w, tau = nxt
                if r == 2:
                    np.savez_compressed(DATA / f"align_train_lam{lam}.npz", X=X, y=y, lw=lw)
        pick = lambda kind: max((c for c in cand if c[2]["kind"] == kind), key=lambda c: key(c[0]))
        for kind, f in (("fixed", "model_initial.json"), ("learned", "model.json")):
            s, m, i = pick(kind)
            save_model(m, HERE / f)
            log[kind] = dict(i, **s)
            say("selected", kind, log[kind], "w", m["w"].round(4))
        log["candidates"] = [dict(i, w=m["w"].tolist(), tau=m["tau"], **s) for s, m, i in cand]
        log["seconds"] = time.time() - t0
    (HERE / "train_log.json").write_text(json.dumps(log, indent=1, default=float))


def listwise(D, y, lw, near, tau):
    D = D.min(2)
    z = -D / tau
    z = z - np.logaddexp.reduce(z, 1)[:, None]
    q = np.logaddexp.reduce(np.where(near[y], z, -np.inf), 1)
    return float((lw * (-0.7 * z[np.arange(len(y)), y] - 0.3 * q)).sum() / lw.sum())


if __name__ == "__main__":
    main()
