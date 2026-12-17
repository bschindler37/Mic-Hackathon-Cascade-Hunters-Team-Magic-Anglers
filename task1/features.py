"""Physics features computed from cached peaks and tracks. Nothing here touches raw spectra or detects peaks.

Add a feature: write f(an) -> DataFrame, decorate it with @feature("name"). It runs in `run.py` and, from the
cache alone, in `run.py --from-cache`. `an` is an Analysis: an.s (Spectra), an.Ms (smoothed map), an.peaks (all
candidates incl. rejected), an.columns (one row per filling), an.cfg, an.breaks (why each branch segment starts)."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from peaks import detect
from starter import starter
from threads import crossover, threads
from tracks import by_column, runner_up, segment_branch, select

FEATURES = {}


def feature(name):
    def deco(f):
        FEATURES[name] = f
        return f
    return deco


@dataclass
class Analysis:
    s: object
    cfg: object
    peaks: pd.DataFrame
    Ms: np.ndarray
    columns: pd.DataFrame
    breaks: dict
    starter: dict
    threads: pd.DataFrame = None

    def get(self, name):
        return FEATURES[name](self)


def linked(nu, j, cfg):
    """Are columns j and j+1 neighbours without missing support?"""
    return nu[j + 1] - nu[j] <= cfg.max_gap_nu + 1e-6


def analyse(s, cfg, shift=None, peaks=None, with_starter=True):
    """s must already be clipped. Returns peaks + the three selected tracks per column."""
    pk, Ms = detect(s, cfg, shift) if peaks is None else peaks
    n, nu = len(s.nu), s.nu
    dom = by_column(pk, n, -cfg.band_meV, cfg.band_meV)
    pick = select(dom, nu, cfg)
    val = lambda c, p: np.where(p >= 0, pk[c].values[np.maximum(p, 0)] if len(pk) else np.nan, np.nan)
    c = pd.DataFrame(dict(j=np.arange(n), col=s.col, nu=nu))
    if s.gate is not None:
        c["gate"] = s.gate
    st = starter(s) if with_starter else None
    if st:
        c["E_starter"] = st["ridge"]; c["pinned_starter"] = st["pinned"]
    c["E_dom"] = val("E", pick)
    for k in ("height", "prom", "fwhm", "snr"):
        c[k] = val(k, pick)
    c["runner_E"], c["runner_rel"] = runner_up(dom, pick, pk)
    c["E_highest"] = [dom[j][0][np.argmax(pk.height.loc[dom[j][2]])] if j in dom else np.nan for j in range(n)]
    c["E_most_prominent"] = [dom[j][0][np.argmax(dom[j][1])] if j in dom else np.nan for j in range(n)]
    c["pinned"] = np.abs(c.E_dom) <= cfg.pin_tol_meV
    c["ambiguous"] = c.runner_rel >= cfg.ambiguous_rel
    near = by_column(pk, n, -cfg.pin_tol_meV, cfg.pin_tol_meV)        # a peak at E_F, dominant or not
    c["E_near_EF"] = [near[j][0][np.argmax(near[j][1])] if j in near else np.nan for j in range(n)]
    c["n_candidates"] = [len(dom[j][0]) if j in dom else 0 for j in range(n)]
    c["E_wide"] = val("E", select(by_column(pk, n, -cfg.detect_meV, cfg.detect_meV), nu, cfg))
    cen = leaves_band(c.E_wide.values, nu, cfg)
    c["censored"] = cen
    c["E_dom_uncensored"] = c.E_dom                       # what the band-limited rule alone would have said
    c.loc[cen, ["E_dom", "height", "prom", "fwhm", "snr"]] = np.nan
    c.loc[cen, ["pinned", "ambiguous"]] = False
    th = threads(pk, nu, cfg)
    tmap = th.thread; c["thread"] = [int(tmap.get(i, -1)) if i >= 0 else -1 for i in pick]; c.loc[cen, "thread"] = -1
    # both off-zero branches, strictly outside the pinning window
    eps = 1e-9; brk = {}
    cuts = [ev["nu"] for ev in jumps_table(nu, c, cfg, th) if ev["kind"].startswith("switch")]
    for name, lo, hi in (("minus", -cfg.branch_meV, -cfg.pin_tol_meV - eps), ("plus", cfg.pin_tol_meV + eps, cfg.branch_meV)):
        cand = by_column(pk, n, lo, hi)
        p = select(cand, nu, cfg)
        e = val("E", p)
        c[f"E_{name}"] = e; c[f"snr_{name}"] = val("snr", p)
        c[f"id_{name}"], brk[name] = segment_branch(e, nu, cand, cfg, cuts)
        c[f"remote_{name}"] = np.abs(e) > cfg.remote_meV
    return Analysis(s, cfg, pk, Ms, c, brk, st, th)


def leaves_band(W, nu, cfg):
    """Columns where the dominant +-detect_meV track sits outside the search band but is continuously connected to
    samples inside it: the cascade peak itself has left the band. Such columns carry no pinning information. A remote
    band that never enters the search band does not censor anything."""
    n = len(nu); out = np.zeros(n, bool); a = 0
    for j in range(1, n + 1):
        ok = j < n and np.isfinite(W[j]) and np.isfinite(W[j - 1]) and linked(nu, j - 1, cfg) and \
            abs(W[j] - W[j - 1]) <= cfg.link_base_meV + cfg.exit_slope * (nu[j] - nu[j - 1])
        if not ok:
            far = np.abs(W[a:j]) > cfg.band_meV
            if far.any() and (~far).any() and np.isfinite(W[a:j]).all():
                out[a:j] = far
            a = j
    return out


def run_length(nu, state, E, j, step, cfg):
    """Samples in a row (from j, walking by step) in the same state, unbroken by NaN, gap or jump. Also why it ended."""
    n = 1; k = j + step; unit = float(np.median(np.diff(nu)))
    ok = lambda m: m >= cfg.persist and m * unit >= cfg.persist_nu - 1e-6
    while 0 <= k < len(nu):
        if np.isnan(E[k]) or not linked(nu, min(k, k - step), cfg):
            return ok(n), n, "missing"
        if state[k] != state[j] or abs(E[k] - E[k - step]) > cfg.jump_meV:
            return ok(n), n, "change"
        n += 1; k += step
    return ok(n), n, "edge"


def jumps_table(nu, c, cfg, th):
    """Every place where the SELECTED energy changes by > jump between neighbouring columns, read outward in |nu|.

    This is first of all a statement about the selection. What happened to the peaks is read from the threads:
      both_visible  the old and the new peak are both resolved next to the switch; nothing moved by dE
      nu_height / nu_prom  where their heights / prominences really change order (NaN = never, while both are resolved)
    Kinds: switch_off_EF   old peak within pin_tol of E_F, new one not
           switch_onto_EF  the reverse
           switch_to_flat  new peak, away from E_F, belongs to a thread that barely disperses (flat_nu, flat_slope)
           branch_switch   neither at E_F;  displaced  > jump and the two peaks are never resolved together
           isolated, low_coverage, censored, neutrality: not interpreted."""
    cen = c.censored.values; E = c.E_dom.values; W = np.where(cen, c.E_wide.values, E)
    st = np.where(np.abs(E) <= cfg.pin_tol_meV, 0, np.sign(E)); out = []
    col = {j: g for j, g in th.groupby("j")}; T = {k: g.sort_values("nu") for k, g in th.groupby("thread")}

    def thread_at(j, e):
        g = col.get(j)
        return None if g is None else int(g.thread.values[np.argmin(np.abs(g.E.values - e))])

    for j in range(len(nu) - 1):
        if not (np.isfinite(W[j]) and np.isfinite(W[j + 1])) or not linked(nu, j, cfg) or (cen[j] and cen[j + 1]):
            continue
        if not abs(W[j + 1] - W[j]) > cfg.jump_meV:
            continue
        mid = 0.5 * (nu[j] + nu[j + 1]); i, o = (j, j + 1) if mid > 0 else (j + 1, j)
        (oki, ni, wi), (oko, no, wo) = run_length(nu, st, E, i, i - o, cfg), run_length(nu, st, E, o, o - i, cfg)
        ta, tb = thread_at(i, W[i]), thread_at(o, W[o]); A, B = T[ta], T[tb]
        both = ta != tb and bool({i, o} & set(A.j) & set(B.j))
        near = lambda x: min(x, key=lambda v: abs(v - mid)) if len(x) else np.nan
        (h, span), (p, _) = crossover(A, B, "height"), crossover(A, B, "prom")
        slope = np.polyfit(B.nu, B.E, 1)[0] if len(B) > 3 else np.nan; ext = float(np.ptp(B.nu))
        short = [w for ok, w in ((oki, wi), (oko, wo)) if not ok]
        if nu[j] * nu[j + 1] <= 0 or abs(mid) <= cfg.neutral_nu: kind = "neutrality"
        elif cen[i] or cen[o]: kind = "censored"
        elif any(w != "change" for w in short): kind = "low_coverage"
        elif short: kind = "isolated"
        elif not both and ta != tb: kind = "displaced"
        elif st[o] == 0: kind = "switch_onto_EF"
        elif ext >= cfg.flat_nu and abs(slope) < cfg.flat_slope: kind = "switch_to_flat"
        elif st[i] == 0: kind = "switch_off_EF"
        else: kind = "branch_switch"
        out.append(dict(kind=kind, nu=mid, nu_lo=nu[j], nu_hi=nu[j + 1], E_inner=W[i], E_outer=W[o], dE_outward=W[o] - W[i], n_inner=ni, n_outer=no,
                        both_visible=both, thread_inner=ta, thread_outer=tb, overlap_lo=span[0], overlap_hi=span[1], nu_height=near(h), nu_prom=near(p), n_cross=len(h) + len(p),
                        target_slope=slope, target_extent=ext, ambiguous=bool(c.ambiguous.values[i] or c.ambiguous.values[o])))
    return out


@feature("windows")
def pinned_windows(an):
    """Contiguous pinned runs. width = last - first sample (a lower bound); width_max reaches the neighbouring samples."""
    c, cfg, nu = an.columns, an.cfg, an.s.nu
    E, pin = c.E_dom.values, c.pinned.values
    out = []; j = 0; n = len(nu)
    while j < n:
        if not pin[j]:
            j += 1; continue
        a = j
        while j + 1 < n and pin[j + 1] and linked(nu, j, cfg):
            j += 1
        def end(k, m):
            if not 0 <= m < n: return "data_edge", np.nan
            if not linked(nu, min(k, m), cfg): return "gap", np.nan
            if c.censored.values[m]: return "left_band", nu[m]
            if np.isnan(E[m]): return "missing", nu[m]
            return ("jump" if abs(E[m] - E[k]) > cfg.jump_meV else "gradual"), nu[m]
        (la, na), (lb, nb) = end(a, a - 1), end(j, j + 1)
        s = slice(a, j + 1)
        out.append(dict(nu_lo=nu[a], nu_hi=nu[j], width=nu[j] - nu[a], n=j - a + 1, singleton=j == a,
                        bracket_lo=na, bracket_hi=nb, width_max=nb - na, width_mid=(nu[j] - nu[a] + nb - na) / 2, end_lo=la, end_hi=lb,
                        censored=not {la, lb} <= {"jump", "gradual", "left_band"}, E_lo=E[a], E_hi=E[j],
                        ambiguous_frac=float(c.ambiguous.values[s].mean()), median_snr=float(np.median(c.snr.values[s]))))
        j += 1
    return pd.DataFrame(out, columns=["nu_lo", "nu_hi", "width", "n", "singleton", "bracket_lo", "bracket_hi", "width_max", "width_mid", "end_lo",
                                      "end_hi", "censored", "E_lo", "E_hi", "ambiguous_frac", "median_snr"])


@feature("events")
def events(an):
    """All jumps (classified) plus gradual exits/entries of pinned windows, seen outward in |nu|."""
    c, nu = an.columns, an.s.nu
    ev = jumps_table(nu, c, an.cfg, an.threads)
    for _, w in pinned_windows(an).iterrows():
        for side in ("lo", "hi"):
            if w[f"end_{side}"] != "gradual":
                continue
            a, b = w[f"nu_{side}"], w[f"bracket_{side}"]
            if a * b <= 0:
                continue
            ja, jb = np.searchsorted(nu, a), np.searchsorted(nu, b)
            exit_ = abs(b) > abs(a); i, o = (ja, jb) if exit_ else (jb, ja)
            E = c.E_dom.values
            ev.append(dict(kind="gradual_exit" if exit_ else "gradual_entry", nu=(a + b) / 2, nu_lo=min(a, b), nu_hi=max(a, b),
                           E_inner=E[i], E_outer=E[o], dE_outward=E[o] - E[i],
                           ambiguous=bool(c.ambiguous.values[i] or c.ambiguous.values[o])))
    cols = ["kind", "nu", "nu_lo", "nu_hi", "E_inner", "E_outer", "dE_outward", "n_inner", "n_outer", "both_visible", "thread_inner", "thread_outer", "overlap_lo",
            "overlap_hi", "nu_height", "nu_prom", "n_cross", "target_slope", "target_extent", "ambiguous"]
    return pd.DataFrame(ev, columns=cols).sort_values("nu", ignore_index=True)


@feature("branches")
def branches(an):
    """Per supported segment of E_minus / E_plus: signed curve statistics, then depth = 90th percentile of |E|."""
    c, cfg, nu = an.columns, an.cfg, an.s.nu; out = []
    for name in ("minus", "plus"):
        ids = c[f"id_{name}"].values; E = c[f"E_{name}"].values
        for k in np.unique(ids[ids >= 0]):
            j = np.flatnonzero(ids == k); e = E[j]; after = an.breaks[name].get(k + 1) if ids.max() > k else "end"
            lim = cfg.branch_meV - cfg.jump_meV; near_data = min(an.s.E[-1], -an.s.E[0]) - cfg.jump_meV
            # fig4ref convention: the away-from-zero ridge is on the minus side for nu > 0, plus side for nu < 0
            out.append(dict(branch=name, segment=int(k), nu_lo=nu[j[0]], nu_hi=nu[j[-1]], n=len(j), E_at_lo=e[0], E_at_hi=e[-1],
                            E_min=e.min(), E_max=e.max(), depth_p90=np.percentile(np.abs(e), 90),
                            slope=np.polyfit(nu[j], e, 1)[0] if len(j) > 2 else np.nan,
                            starts=an.breaks[name][k], ends=after, fig4ref_side=(name == "minus") == (nu[j].mean() > 0),
                            truncated=bool(after == "missing" or an.breaks[name][k] in ("missing", "gap") or after == "gap" or j[0] == 0
                                           or j[-1] == len(nu) - 1 or np.abs(e).max() > min(lim, near_data)),
                            remote_frac=float(c[f"remote_{name}"].values[j].mean()), median_snr=float(np.median(c[f"snr_{name}"].values[j]))))
    return pd.DataFrame(out)


@feature("ef_peak")
def ef_peak(an):
    """Runs where ANY credible peak sits within pin_tol of E_F, and how often it is also the dominant one.
    A subdominant E_F peak is physically a pinned peak hidden under a stronger feature; dominance-based windows miss it."""
    c, nu = an.columns, an.s.nu; on = c.E_near_EF.notna().values; out = []; j = 0
    while j < len(nu):
        if not on[j]:
            j += 1; continue
        a = j
        while j + 1 < len(nu) and on[j + 1] and linked(nu, j, an.cfg):
            j += 1
        out.append(dict(nu_lo=nu[a], nu_hi=nu[j], width=nu[j] - nu[a], n=j - a + 1, dominant_frac=float(c.pinned.values[a:j + 1].mean())))
        j += 1
    return pd.DataFrame(out, columns=["nu_lo", "nu_hi", "width", "n", "dominant_frac"])


@feature("threads")
def thread_table(an):
    """One row per peak followed by identity. Dominance plays no role. nu_cross: where it passes E = 0. pinned_*: where it lies within pin_tol."""
    out = []; unit = float(np.median(np.diff(an.s.nu)))
    for k, g in an.threads.groupby("thread"):
        g = g.sort_values("nu"); E, n = g.E.values, g.nu.values; z = np.flatnonzero(E[1:] * E[:-1] < 0); p = np.abs(E) <= an.cfg.pin_tol_meV
        out.append(dict(thread=k, nu_lo=n[0], nu_hi=n[-1], n=len(g), E_at_lo=E[0], E_at_hi=E[-1], max_step=np.abs(np.diff(E)).max() if len(g) > 1 else 0., slope=np.polyfit(n, E, 1)[0] if len(g) > 2 else np.nan,
                        nu_cross=n[z[0]] - E[z[0]] * (n[z[0] + 1] - n[z[0]]) / (E[z[0] + 1] - E[z[0]]) if len(z) else np.nan, pinned_lo=n[p].min() if p.any() else np.nan,
                        pinned_hi=n[p].max() if p.any() else np.nan, pinned_width=np.ptp(n[p]) + unit if p.any() else 0.))
    return pd.DataFrame(out)


WHY = ("accepted", "too_few_points", "too_small_change", "too_scattered", "moves_away")


@feature("slopes")
def slopes(an):
    """Straight-line fit to ALL points of a thread inside slope_lo < |E| <= slope_hi on the approaching side (E > 0 for nu > 0,
    E < 0 for nu < 0), split at missing columns by construction. Nothing is trimmed to extrema. Rejected candidates are kept with the reason."""
    c, out = an.cfg, []
    for side, sg in (("hole", -1), ("electron", 1)):
        q = an.threads[(an.threads.nu * sg > 0) & (an.threads.E * sg > c.slope_lo_meV) & (an.threads.E * sg <= c.slope_hi_meV)]
        for k, g in q.groupby("thread"):
            g = g.sort_values("nu"); n, E = g.nu.values, g.E.values
            d = dict(side=side, thread=k, nu_lo=n[0], nu_hi=n[-1], n=len(g), E_at_lo=E[0], E_at_hi=E[-1], slope=np.nan, slope_se=np.nan, rms=np.nan, change=np.nan)
            if len(g) < max(c.slope_min_n, 3) or np.ptp(n) < c.slope_min_nu - 1e-9:
                d["status"] = "too_few_points"
            else:
                x = n - n.mean(); s = (x * E).sum() / (x ** 2).sum(); r = E - E.mean() - s * x; rms = np.sqrt((r ** 2).sum() / (len(g) - 2)); ch = abs(s) * np.ptp(n)
                # neighbouring residuals are correlated (curvature), so shrink the sample number accordingly
                rho = np.clip((r[1:] * r[:-1]).sum() / max((r ** 2).sum(), 1e-12), 0, .95); d |= dict(slope=s, slope_se=rms / np.sqrt((x ** 2).sum()) * np.sqrt((1 + rho) / (1 - rho)), rms=rms, change=ch)
                d["status"] = "moves_away" if s > 0 else "too_small_change" if ch < c.slope_min_drop else "too_scattered" if ch < c.slope_min_snr * rms or rms > c.slope_max_rms else "accepted"
            out.append(d)
    return pd.DataFrame(out, columns=["side", "thread", "nu_lo", "nu_hi", "n", "E_at_lo", "E_at_hi", "slope", "slope_se", "rms", "change", "status"])
