"""Position-only features of a cascade map M[E, nu] (peak energies and fillings, never peak heights).

Works on theory (after ``theory_cut`` broadening) and on experiments with the same code. Every feature is NaN when it
cannot be extracted reliably (no peak with enough prominence, peak at the edge of its search window, too few columns).

Per side (``h`` = hole, nu < 0, occupied states at E > 0; ``e`` = electron, nu > 0, occupied states at E < 0) and per integer
interval k = 0..3 (|nu| in k..k+1, columns at least 0.1 from the integers):
  hump energy  E_hump(nu): energy of the most prominent local maximum on the occupied side, 6 meV <= |E| <= E_hi. A straight
               line E(nu) is fitted in the interval (>= 3 valid columns spanning >= 0.3), ``mid_k`` is its value at k + 0.5 and
               ``slope_k`` its slope (meV per unit filling). The side value ``hump`` is the mean of ``mid_k`` over the valid
               intervals (>= 2 needed), ``hump_sym`` the mean over both sides (a bias offset b gives E_hole = H + b,
               E_elec = -(H - b), so the mean cancels it, and ``b_hump`` = (|E_hole| - |E_elec|) / 2 estimates it).
At the charge-neutrality point (|nu| <= 0.08): the peaks below and above E_F, ``cnp_split`` (offset free) and ``b_cnp``
  (their midpoint, to be compared with ``b_hump``).
Resets: the ridge (strongest peak, |E| <= E_r, after removing a slowly varying background) slides to lower energy with
  increasing |nu| on the electron side (higher on the hole side) and jumps back at a reset. Resets are the jumps against
  that direction by >= 10 meV that persist (median of the ridge over 0.2 before and after) in |nu| in [0.5, 3.8] (the reset at
  the CNP is not counted: its position is pinned by the CNP calibration); the position is
  refined between the two columns by the crossing of the heights of the two competing peaks. Scalars per side: number, mean
  spacing, first reset, pinned fraction (share of columns whose ridge lies within 5 meV of the CNP-midpoint bias).
Scale-free combinations (cancel a global energy-scale error): ``hump_over_split``, ``mid_out_over_in`` (mean of mid_2, mid_3
  over mean of mid_0, mid_1), ``slope_over_hump`` (mean |slope_k| / hump), the reset scalars and ``pinned_frac``.
Calibration sensitivity of experiments: ``with_uncertainty`` recomputes with the filling axis shifted by +-0.1 and scaled by
  +-3 %, which is the spread reported as ``cal``.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

NAN = float("nan")
SIDES = {"h": +1.0, "e": -1.0}  # sign of the energy of the occupied states
E_LO = 6.0  # meV, inner edge of the hump window (the E_F peak lives inside)
EDGE = 1.5  # meV, a peak this close to a window edge is rejected
SCALAR_KEYS = None  # filled below


def _noise(s):
    d = np.diff(s, 2)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6.0) + 1e-12


def _best_peak(E, s, lo, hi, min_rel=0.04, min_snr=6.0):
    """Most prominent local maximum of s(E) with lo <= E <= hi (E increasing). Returns (energy, prominence) or (nan, nan)."""
    m = (E >= lo) & (E <= hi)
    if m.sum() < 5:
        return NAN, NAN
    x, y = E[m], s[m]
    pk, pr = find_peaks(np.concatenate([[y.min()], y, [y.min()]]), prominence=0)
    pk = pk - 1
    ok = (pk >= 0) & (pk < len(y))
    pk, prom = pk[ok], pr["prominences"][ok]
    if not len(pk):
        return NAN, NAN
    # parabolic refinement is not needed at the energy resolution used here; reject peaks at the window edges
    good = (
        (x[pk] - x[0] >= EDGE)
        & (x[-1] - x[pk] >= EDGE)
        & (prom >= min_rel * y[pk])
        & (prom >= min_snr * _noise(s))
    )
    if not good.any():
        return NAN, NAN
    j = pk[good][np.argmax(prom[good])]
    return float(x[j]), float(prom[good].max())


def _e_hi(E, e_hi):
    return min(e_hi, float(E.max()) - 2.0, float(-E.min()) - 2.0)


def hump_energies(E, nu, M, e_hi=48.0):
    """Hump energy per column and side: dict side -> array (nan where there is none). Signed energies (not |E|)."""
    hi = _e_hi(E, e_hi)
    out = {}
    for side, sg in SIDES.items():
        col = np.full(len(nu), NAN)
        for i in np.where(np.sign(nu) == -sg)[0]:  # hole side has nu < 0 -> sign(nu) = -1 = -sg
            s = M[:, i]
            if sg > 0:
                x, y = E, s
                e, _ = _best_peak(x, y, E_LO, hi)
            else:
                e, _ = _best_peak(E, s, -hi, -E_LO)
            col[i] = e
        out[side] = col
    return out


def interval_fits(nu, col, side):
    """Per integer interval k = 0..3 of |nu|: dict k -> dict(mid, slope, rms, n); keys missing when too few valid columns."""
    a = np.abs(nu)
    res = {}
    for k in range(4):
        inside = (
            (a > k + 0.1 - 1e-9)
            & (a < k + 0.9 + 1e-9)
            & (np.sign(nu) == (1 if side == "e" else -1))
        )
        m = inside & np.isfinite(col)
        if (
            m.sum() < 3 or np.ptp(a[m]) < 0.3 or m.sum() < 0.4 * inside.sum()
        ):  # too few columns have a hump: not a branch
            continue
        x, y = a[m], col[m]
        c = np.polyfit(x, y, 1)
        r = y - np.polyval(c, x)
        keep = np.abs(r) <= max(
            3 * 1.4826 * np.median(np.abs(r)), 2.0
        )  # drop outlier columns (a different peak picked)
        if keep.sum() >= 3 and np.ptp(x[keep]) >= 0.3:
            c = np.polyfit(x[keep], y[keep], 1)
            r = y[keep] - np.polyval(c, x[keep])
            x = x[keep]
        if np.sqrt(np.mean(r**2)) > 9.0:  # scattered picks, not a smooth branch
            continue
        res[k] = {
            "mid": float(np.polyval(c, k + 0.5)),
            "slope": float(c[0]),
            "rms": float(np.sqrt(np.mean(r**2))),
            "n": len(x),
        }
    return res


def cnp_peaks(E, nu, M, e_hi=48.0, width=0.08):
    m = np.abs(nu) <= width + 1e-9
    if not m.any():
        return NAN, NAN
    s = M[:, m].mean(1)
    hi = _e_hi(E, e_hi)
    a, _ = _best_peak(E, s, -hi, -3.0)
    b, _ = _best_peak(E, s, 3.0, hi)
    return a, b


# ------------------------------------------------------------------------------------------------ resets
def ridge_profile(E, M, e_r=45.0, flat=25.0, smooth=1.0):
    """Ridge energy and the smoothed flattened map. Flattening divides each column by a 25 meV Gaussian background."""
    dE = float(E[1] - E[0])
    e_r = min(e_r, float(E.max()) - 2.0, float(-E.min()) - 2.0)
    Mf = M / (gaussian_filter1d(M, flat / dE, axis=0, mode="nearest") + 1e-12)
    sel = np.abs(E) <= e_r
    Ms = gaussian_filter1d(Mf[sel], smooth / dE, axis=0)
    return E[sel][np.argmax(Ms, 0)], Ms, E[sel]


def resets(E, nu, M, side, jump=10.0, persist=0.2, nu_lo=0.5, nu_hi=3.8, e_r=45.0):
    """Reset positions (|nu|) and jump sizes on one side. Returns (positions, sizes, ridge, ridge_nu)."""
    r, Ms, Es = ridge_profile(E, M, e_r)
    sg = 1 if side == "e" else -1
    idx = np.where((np.sign(nu) == sg) & (np.abs(nu) >= nu_lo - 0.1) & (np.abs(nu) <= nu_hi + 0.1))[
        0
    ]
    idx = idx[np.argsort(np.abs(nu[idx]))]
    a, rr = np.abs(nu[idx]), r[idx]
    if len(idx) < 4:
        return np.array([]), np.array([]), rr, a
    # against the slide: electron side jumps up in energy, hole side jumps down
    d = np.diff(rr) * (1 if side == "e" else -1)
    pos, size = [], []
    for i in np.where(d >= jump)[0]:
        left = rr[(a > a[i] - persist - 1e-9) & (a <= a[i] + 1e-9)]
        right = rr[(a >= a[i + 1] - 1e-9) & (a < a[i + 1] + persist + 1e-9)]
        if (np.median(right) - np.median(left)) * (1 if side == "e" else -1) < jump:
            continue
        # crossing of the heights of the two competing peaks between columns i and i+1
        ia, ib = idx[i], idx[i + 1]
        ja, jb = int(np.argmin(np.abs(Es - rr[i]))), int(np.argmin(np.abs(Es - rr[i + 1])))
        da = Ms[ja, ia] - Ms[jb, ia]
        db = Ms[ja, ib] - Ms[jb, ib]
        f = da / (da - db) if (da - db) > 0 else 0.5
        p = a[i] + float(np.clip(f, 0, 1)) * (a[i + 1] - a[i])
        if p < nu_lo or p > nu_hi:
            continue
        if pos and p - pos[-1] < 0.15:  # same event seen twice
            continue
        pos.append(float(p))
        size.append(float(d[i]))
    return np.array(pos), np.array(size), rr, a


def reset_scalars(pos, ridge, a, bias):
    out = {"n_resets": float(len(pos)) if len(a) >= 4 else NAN}
    out["reset_spacing"] = float(np.median(np.diff(pos))) if len(pos) >= 2 else NAN
    out["reset_first"] = float(pos[0]) if len(pos) else NAN
    inside = (a >= 0.5) & (a <= 3.8)
    out["pinned_frac"] = (
        float(np.mean(np.abs(ridge[inside] - bias) <= 5.0)) if inside.sum() >= 4 else NAN
    )
    return out


# ------------------------------------------------------------------------------------------------ everything
def extract(E, nu, M, e_hi=48.0):
    """All position features of one map. Returns a flat dict of floats (plus ``_resets`` with the raw lists)."""
    E, nu, M = np.asarray(E, float), np.asarray(nu, float), np.asarray(M, float)
    out, cols = {}, hump_energies(E, nu, M, e_hi)
    a, b = cnp_peaks(E, nu, M, e_hi)
    out["cnp_below"], out["cnp_above"] = a, b
    out["cnp_split"] = b - a if np.isfinite(a + b) else NAN
    out["b_cnp"] = 0.5 * (a + b) if np.isfinite(a + b) else NAN
    bias = out["b_cnp"] if np.isfinite(out["b_cnp"]) else 0.0
    raw = {}
    for side, sg in SIDES.items():
        fits = interval_fits(nu, cols[side], side)
        for k in range(4):
            f = fits.get(k)
            out[f"mid_{k}_{side}"] = abs(f["mid"]) if f else NAN
            out[f"slope_{k}_{side}"] = f["slope"] * sg if f else NAN  # >0: |E| grows with |nu|
        mids = [abs(f["mid"]) for f in fits.values()]
        out[f"hump_{side}"] = float(np.mean(mids)) if len(mids) >= 2 else NAN
        out[f"hump_err_{side}"] = (
            float(np.sqrt(np.mean([f["rms"] ** 2 / f["n"] for f in fits.values()]) / len(fits)))
            if len(mids) >= 2
            else NAN
        )
        lo = [out[f"mid_{k}_{side}"] for k in (0, 1)]
        hi = [out[f"mid_{k}_{side}"] for k in (2, 3)]
        out[f"mid_out_over_in_{side}"] = (
            np.nanmean(hi) / np.nanmean(lo)
            if np.isfinite(hi).any() and np.isfinite(lo).any()
            else NAN
        )
        sl = [abs(out[f"slope_{k}_{side}"]) for k in range(4)]
        out[f"slope_over_hump_{side}"] = (
            np.nanmean(sl) / out[f"hump_{side}"]
            if np.isfinite(sl).any() and np.isfinite(out[f"hump_{side}"])
            else NAN
        )
        out[f"hump_over_split_{side}"] = out[f"hump_{side}"] / out["cnp_split"]
        pos, size, ridge, aa = resets(E, nu, M, side)
        raw[side] = {"pos": pos.tolist(), "size": size.tolist()}
        for k, v in reset_scalars(pos, ridge, aa, bias).items():
            out[f"{k}_{side}"] = v
        out[f"reset_offset_{side}"] = float(np.mean(pos - np.round(pos))) if len(pos) else NAN
    hh, he = out["hump_h"], out["hump_e"]
    out["hump_sym"] = 0.5 * (hh + he) if np.isfinite(hh + he) else NAN
    out["b_hump"] = 0.5 * (hh - he) if np.isfinite(hh + he) else NAN
    out["hump_over_split_sym"] = out["hump_sym"] / out["cnp_split"]
    out["_resets"] = raw
    return out


def feature_names():
    """Names of the scalar features (those that have a per-side suffix are listed with _h/_e)."""
    return [
        k
        for k in extract(
            np.linspace(-60, 60, 241),
            np.linspace(-4, 4, 17),
            np.random.default_rng(0).random((241, 17)) + 1.0,
        )
        if not k.startswith("_")
    ]


def calibrate(nu, shift=0.0, scale=0.0):
    return np.asarray(nu, float) * (1.0 + scale) + shift


def with_uncertainty(E, nu, M, cal=((0.1, 0.0), (-0.1, 0.0), (0.0, 0.03), (0.0, -0.03)), **kw):
    """Nominal features plus the spread under filling-calibration variants. Returns (value dict, cal-spread dict).

    The spread of a feature is the largest |variant - nominal| over the variants (NaN variants are ignored; a feature that
    is NaN in a variant but finite in the nominal is reported with ``lost`` count in the second dict under ``"_lost"``).
    """
    base = extract(E, nu, M, **kw)
    var = [extract(E, calibrate(nu, s, c), M, **kw) for s, c in cal]
    spread, lost = {}, {}
    for k, v in base.items():
        if k.startswith("_"):
            continue
        d = [abs(x[k] - v) for x in var if np.isfinite(x[k]) and np.isfinite(v)]
        spread[k] = max(d) if d else NAN
        lost[k] = int(sum(np.isfinite(v) and not np.isfinite(x[k]) for x in var))
    spread["_lost"] = lost
    return base, spread
