"""Choose one peak per filling. The same transparent rule serves the dominant peak and both off-zero branches.

Rule (dynamic programming over fillings, maximise the total):
    score = sum_j (p_j / max p in column j) * (dnu_j / nu_unit)  -  switch_cost * sum_j min(|E_j - E_{j-1}| / cost_scale, 1)
with p = prominence. A rival must therefore be clearly more prominent over a finite filling interval before the track
jumps to it; a one-column glitch is not followed. Weighting by dnu makes the rule independent of gate sampling.
Nothing rewards E = 0 or integer nu. Columns without a candidate stay NaN, and the chain restarts after them."""
import numpy as np


def spacing(nu, cfg):
    d = np.gradient(nu) if len(nu) > 1 else np.array([cfg.nu_unit])
    return np.minimum(d, cfg.nu_unit * 1.5)


def by_column(pk, n, lo, hi):
    """Credible candidates with lo <= E <= hi, as {column: (E, prom, row index)}."""
    if not len(pk):
        return {}
    q = pk[pk.credible.astype(bool) & (pk.E >= lo) & (pk.E <= hi)]
    return {j: (g.E.values, g.prom.values, g.index.values) for j, g in q.groupby("j")}


def select(cand, nu, cfg):
    """Returns the row index into the peak table per column (-1 = no candidate)."""
    n = len(nu); pick = np.full(n, -1); wt = spacing(nu, cfg) / cfg.nu_unit
    j = 0
    while j < n:
        if j not in cand:
            j += 1; continue
        a = j; S = []; B = []
        while j < n and j in cand and (j == a or nu[j] - nu[j - 1] <= cfg.max_gap_nu + 1e-6):
            E, p, _ = cand[j]
            u = p / p.max() * wt[j]
            if j == a:
                S.append(u); B.append(None)
            else:
                c = cfg.switch_cost * np.minimum(np.abs(E[:, None] - cand[j - 1][0][None]) / cfg.cost_scale_meV, 1)
                t = S[-1][None] - c
                B.append(t.argmax(1)); S.append(u + t.max(1))
            j += 1
        k = int(S[-1].argmax())
        for m in range(len(S) - 1, -1, -1):
            pick[a + m] = cand[a + m][2][k]
            if m:
                k = int(B[m][k])
    return pick


def runner_up(cand, pick, pk):
    """Strongest rival per column: energy and prominence relative to the chosen peak."""
    e = np.full(len(pick), np.nan); r = np.zeros(len(pick))
    for j, i in enumerate(pick):
        if i < 0:
            continue
        E, p, ix = cand[j]; o = ix != i
        if o.any():
            k = p[o].argmax(); e[j] = E[o][k]; r[j] = p[o][k] / pk.prom.values[i]
    return e, r


def link_distance(dnu, cfg):
    return np.minimum(cfg.jump_meV, cfg.link_base_meV + cfg.link_slope * np.asarray(dnu))


def segment_branch(E, nu, cand, cfg, cuts=()):
    """Branch IDs: consecutive samples belong together unless there is a missing column, a support gap, a step beyond
    the link distance, an unresolved crossing, or a reset filling in `cuts`. Returns (ids, reason for each break)."""
    ids = np.full(len(nu), -1); why = {}; cur = -1
    for j in range(len(nu)):
        if np.isnan(E[j]):
            continue
        reason = None
        if j == 0 or np.isnan(E[j - 1]):
            reason = "start" if cur < 0 else "missing"
        else:
            d = nu[j] - nu[j - 1]; L = link_distance(d, cfg)
            e, p, _ = cand[j]; mine = np.argmin(np.abs(e - E[j]))
            rival = np.array([k != mine and abs(e[k] - E[j - 1]) <= L and p[k] >= cfg.cross_rel * p[mine] for k in range(len(e))])
            if d > cfg.max_gap_nu + 1e-6: reason = "gap"
            elif abs(E[j] - E[j - 1]) > L: reason = "jump"
            elif rival.any(): reason = "crossing"
            elif any(nu[j - 1] < c <= nu[j] for c in cuts): reason = "reset"
        if reason:
            cur += 1; why[cur] = reason
        ids[j] = cur
    return ids, why
