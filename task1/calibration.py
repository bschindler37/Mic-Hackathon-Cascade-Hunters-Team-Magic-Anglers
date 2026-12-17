"""Gate -> filling maps and anchors. Theory spectra are never used here.

Gate-only relabelling cannot repair tip gating, where the filling depends on bias as well: nu(Vg, Vb)."""
import numpy as np
import pandas as pd


def affine(gate, vm, vp):
    return 8 * (np.asarray(gate, float) - vm) / (vp - vm) - 4


def warp(nu, delta):
    """Published filling x of a true filling nu: x = nu + delta (1 - nu^2/16). Endpoints fixed; delta = x at neutrality."""
    return nu + delta * (1 - np.asarray(nu, float) ** 2 / 16)


def unwarp(x, delta):
    """Inverse of warp on [-4, 4]; NaN outside (no extrapolation). Monotonic while |delta| < 2."""
    assert abs(delta) < 2
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore"):
        nu = 2 * (x - delta) / (1 + np.sqrt(1 - delta * (x - delta) / 4))
    return np.where(np.abs(x) <= 4 + 1e-9, nu, np.nan)


def to_quadratic(vm, vp, delta):
    """(a, b, c) of Vg = a + b nu + c nu^2 for the warp. Monotonic on [-4,4] iff b > 8|c|."""
    s = (vp - vm) / 8
    return (vm + vp) / 2 + s * delta, s, -s * delta / 16


def fit_anchors(nu, V, sigma):
    """Weighted affine and quadratic fits to independent anchors. The quadratic needs > 3 anchors to be tested."""
    nu, V, w = np.asarray(nu, float), np.asarray(V, float), 1 / np.asarray(sigma, float); out = {}
    for name, deg in (("affine", 1), ("quadratic", 2)):
        if len(nu) < deg + 1:
            out[name] = dict(status=f"not determined: {len(nu)} anchors for {deg + 1} parameters"); continue
        A = np.vander(nu, deg + 1, increasing=True); p = np.linalg.lstsq(A * w[:, None], V * w, rcond=None)[0]
        cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
        held = []
        if len(nu) > deg + 1:
            for i in range(len(nu)):
                k = np.arange(len(nu)) != i
                held.append(float(A[i] @ np.linalg.lstsq(A[k] * w[k, None], V[k] * w[k], rcond=None)[0] - V[i]))
        out[name] = dict(coef=p.tolist(), sigma=np.sqrt(np.diag(cov)).tolist(), heldout_V=held,
                         monotonic=bool(deg == 1 or p[1] > 8 * abs(p[2])),
                         status="tested on held-out anchors" if held else "exact fit, no held-out check")
    return out


def discontinuity(s, half=3):
    """How abruptly the whole spectrum changes at each gate step: |mean of `half` columns right - left| / typical norm.
    A band insulator at full filling, or a tip change, gives a spike. No energy or filling is presupposed."""
    M = s.M / np.nanmedian(np.linalg.norm(s.M, axis=0)); n = len(s.nu); D = np.full(n - 1, np.nan)
    for j in range(half - 1, n - half):
        D[j] = np.linalg.norm(M[:, j + 1:j + 1 + half].mean(1) - M[:, j + 1 - half:j + 1].mean(1))
    return 0.5 * (s.nu[1:] + s.nu[:-1]), D


def dropouts(s, frac=0.1):
    """Columns whose total signal collapses to < frac of both neighbours' median: lost tip contact, not physics."""
    n = np.linalg.norm(s.M, axis=0); return np.array([0 < j < len(n) - 1 and n[j] < frac * min(np.median(n[max(j - 4, 0):j]), np.median(n[j + 1:j + 5])) for j in range(len(n))])


def anchor_inventory(s, window=0.35):
    """Where the spectrum changes abruptly near nominal -4, 0, +4. Reported as an INTERVAL: all single gate steps with at least
    half of the largest change, after dead columns are removed. The centre row is a candidate only and never used as an anchor."""
    s0, s = s, s.take(~dropouts(s)); x, D = discontinuity(s, 1); med = np.nanmedian(D); rows = []; sg = (s.meta["vp"] - s.meta["vm"]) / 8
    for c, role in ((-4, "full-filling boundary"), (0, "CNP candidate (not independent of the cascade)"), (4, "full-filling boundary")):
        k = np.flatnonzero((np.abs(x - c) <= window) & np.isfinite(D))
        if not len(k) or s.nu[-1] < c - .1:
            rows.append(dict(key=s.key, anchor=c, role=role, found=False)); continue
        i = k[np.argmax(D[k])]; q = k[D[k] >= .5 * D[i]]; mid = (x[q[0]] + x[q[-1]]) / 2
        rows.append(dict(key=s.key, anchor=c, role=role, found=True, strongest_nu=x[i], interval_lo=x[q[0]], interval_hi=x[q[-1]], nominal_nu=mid, gate_V=np.interp(mid, s.nu, s.gate), offset_nu=mid - c, contrast=D[i] / med,
                         spread_nu=x[q[-1]] - x[q[0]], step_nu=float(np.median(np.diff(s.nu))), n_strong_steps=len(q), published_inside=bool(x[q[0]] - .02 <= c <= x[q[-1]] + .02),
                         weak=bool(D[i] / med < 4), n_dead_columns=int(dropouts(s0)[np.abs(s0.nu - c) <= window].sum())))
    return pd.DataFrame(rows)


def boundary_fit(inv, s):
    """Refit the gate map from the spectral boundaries at nu = -4, +4 alone and compare it with the published axis.
    sigma per anchor = spread of comparably strong changes or one gate step. Two anchors fix an affine map exactly;
    the quadratic stays undetermined because no independent interior anchor exists in the dataset."""
    q = inv[(inv.anchor != 0) & inv.found.astype(bool)]; sg = (s.meta["vp"] - s.meta["vm"]) / 8
    f = fit_anchors(q.anchor, q.gate_V, np.maximum(q.spread_nu, q.step_nu) * sg); r = dict(key=s.key, n_anchors=len(q), quadratic=f["quadratic"]["status"], affine=f["affine"]["status"])
    if "coef" in f["affine"]:
        a, b = f["affine"]["coef"]; nu = (s.gate - a) / b; k = np.abs(s.nu) <= 4
        r |= dict(V0=a, V0_sigma=f["affine"]["sigma"][0], V_per_nu=b, V_per_nu_sigma=f["affine"]["sigma"][1], published_V0=(s.meta["vm"] + s.meta["vp"]) / 2, published_V_per_nu=sg, max_change_nu=np.abs(nu - s.nu)[k].max(), change_at_0=-(a - (s.meta["vm"] + s.meta["vp"]) / 2) / b)
    return r
