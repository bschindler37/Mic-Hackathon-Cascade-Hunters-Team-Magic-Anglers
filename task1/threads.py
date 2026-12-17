"""Peak identity without selection: link EVERY credible peak between neighbouring fillings.

A thread is one peak followed while it stays resolved. Threads know nothing about dominance, E_F or integers.
Links: one-to-one assignment of least total |dE| with |dE| <= base + v_max * dnu. A thread ends when its peak is missing in
the next column, when the step in filling is a support gap, or (strict=True) when two assignments are nearly equally good."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def threads(pk, nu, cfg, v_max=None, strict=True):
    """Peak table (credible only) with a 'thread' column. pk: output of peaks.detect."""
    v = cfg.exit_slope if v_max is None else v_max
    q = pk[pk.credible].sort_values(["j", "E"]).copy(); tid = np.full(len(q), -1); E = q.E.values; J = q.j.values
    by = {j: np.flatnonzero(J == j) for j in np.unique(J)}; nxt = 0; ended = {}
    for j in range(len(nu)):
        cur = by.get(j, np.array([], int))
        prev = by.get(j - 1, np.array([], int)) if j and nu[j] - nu[j - 1] <= cfg.max_gap_nu + 1e-6 else np.array([], int)
        if len(cur) and len(prev):
            d = np.abs(E[prev][:, None] - E[cur][None]); L = cfg.link_base_meV + v * (nu[j] - nu[j - 1])
            a, b = linear_sum_assignment(np.where(d <= L, d, 1e6))
            for x, y in zip(a, b):
                if d[x, y] > L:
                    continue
                if strict:                                    # a rival closer than 1 meV to being as good: identity is lost here
                    r = np.r_[np.delete(d[x], y), np.delete(d[:, y], x)]
                    if len(r) and r.min() <= min(L, d[x, y] + 1.0):
                        continue
                tid[cur[y]] = tid[prev[x]]
        for y in cur:
            if tid[y] < 0:
                tid[y] = nxt; nxt += 1
    q["thread"] = tid
    return q


def crossover(a, b, what):
    """Fillings where quantity `what` of two threads changes order, on the columns where both are resolved."""
    m = a[["j", "nu", what]].merge(b[["j", what]], on="j", suffixes=("_a", "_b")).sort_values("nu")
    d = (m[what + "_a"] - m[what + "_b"]).values; n = m.nu.values
    k = np.flatnonzero((d[1:] * d[:-1] < 0) & (np.diff(m.j.values) == 1))
    return [float(n[i] - d[i] * (n[i + 1] - n[i]) / (d[i + 1] - d[i])) for i in k], (float(n.min()), float(n.max()), len(n)) if len(n) else (np.nan, np.nan, 0)
