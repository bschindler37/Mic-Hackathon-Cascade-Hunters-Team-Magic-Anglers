"""Theory against experiment with everything that can be matched, matched. Each function returns a table."""
from dataclasses import replace
import numpy as np
import pandas as pd
import cascade_hunters as ch
from scipy.ndimage import gaussian_filter1d
import data
from features import analyse

BAND = {"ipt_01": 60., "ipt_tot": 60.}
SWITCH_VARIANTS = {"baseline": {}, "cost 0": dict(switch_cost=0.), "cost 0.25": dict(switch_cost=.25), "cost 1": dict(switch_cost=1.), "cost 2": dict(switch_cost=2.), "smooth 0": dict(smooth_meV=0.), "smooth 0.5": dict(smooth_meV=.5),
                   "smooth 2": dict(smooth_meV=2.), "band 30": dict(band_meV=30.), "band 40": dict(band_meV=40.), "prom 2": dict(prom_sigma=2.), "prom 5": dict(prom_sigma=5.), "jump 6": dict(jump_meV=6.), "jump 10": dict(jump_meV=10.),
                   "persist 0.15": dict(persist_nu=.15)}


def broaden(s, sigma):
    """Extra Gaussian broadening (meV) on a trace resampled to <= 0.5 meV, returned on the native energies."""
    if sigma <= 0: return s
    g = np.arange(s.E[0], s.E[-1], min(.5, s.dE)); M = np.array([np.interp(g, s.E, c) for c in s.M.T]); M = gaussian_filter1d(M, sigma / (g[1] - g[0]), axis=1, mode="nearest")
    return replace(s, M=np.array([np.interp(s.E, g, m) for m in M]).T)


def thinned(s, step, offset):
    """Nearest native columns to a regular grid of pitch `step` shifted by `offset`. No averaging."""
    g = np.arange(-4 + offset, 4 + 1e-9, step); j = [int(np.argmin(np.abs(s.nu - x))) for x in g if np.abs(s.nu - x).min() <= step / 2]
    return s.take(np.unique(j))


def instrument_sigma(T_K, vrms_mV):
    """Gaussian-equivalent energy broadening of dI/dV: thermal tip FWHM 3.5 kT and lock-in FWHM 2.5 V_rms in quadrature."""
    return float(np.hypot(3.5 * .08617 * T_K, 2.5 * vrms_mV) / 2.355)


def switch_audit(cfg, keys=("wong_low", "wong_high", "wong_3a", "oh_1c", "choi_4a", "qmc")):
    """Every baseline switch to / from E_F (or to a flat line): does it appear under other conventions, how far does it move, and where is the local crossover?"""
    rows = []
    for k in keys:
        s = data.load(k).clip(cfg.nu_max); runs = {n: analyse(s, cfg.but(band_meV=v.get("band_meV", BAND.get(k, cfg.band_meV)), **{a: b for a, b in v.items() if a != "band_meV"}), with_starter=False).get("events") for n, v in SWITCH_VARIANTS.items()}
        b = runs["baseline"]
        for e in b[b.kind.isin(["switch_off_EF", "switch_onto_EF", "switch_to_flat"])].itertuples():
            x, lost = [], []
            for n, r in runs.items():
                r = r[r.kind == e.kind].nu.values; d = np.abs(r - e.nu)
                (x.append(r[d.argmin()]) if len(d) and d.min() <= .15 else lost.append(n))
            c0 = runs["cost 0"]; c0 = c0[(~c0.kind.str.startswith("grad")) & (np.abs(c0.nu - e.nu) <= .15)]
            rows.append(dict(key=k, kind=e.kind, nu=e.nu, E_inner=e.E_inner, E_outer=e.E_outer, both_visible=e.both_visible, overlap=f"{e.overlap_lo:.2f}..{e.overlap_hi:.2f}", nu_height=e.nu_height, nu_prom=e.nu_prom, found_in=f"{len(x)}/{len(runs)}", nu_min=min(x), nu_max=max(x),
                             switches_at_zero_cost=len(c0), ambiguous=e.ambiguous, lost_in="; ".join(lost)))
    return pd.DataFrame(rows)


def _widths(an, tag):
    w = an.get("windows"); w = w[~w.singleton.astype(bool)]; t = an.get("threads"); e = w[~w.censored]
    inner = t[(t.n > 2) & (t.pinned_width > 0) & (t.pinned_lo > t.nu_lo + 1e-6) & (t.pinned_hi < t.nu_hi - 1e-6)]      # enters AND leaves +-pin while resolved
    return [tag | dict(measure="selected", nu=(a.nu_lo + a.nu_hi) / 2, lo=a.width, mid=a.width_mid, hi=a.width_max, censored=bool(a.censored), end_lo=a.end_lo, end_hi=a.end_hi, n=a.n) for a in w.itertuples()] + \
           [tag | dict(measure="thread", nu=(a.pinned_lo + a.pinned_hi) / 2, lo=a.pinned_hi - a.pinned_lo, mid=a.pinned_width, hi=2 * a.pinned_width - (a.pinned_hi - a.pinned_lo), censored=False, end_lo="resolved", end_hi="resolved", n=a.n) for a in inner.itertuples()]


def widths(cfg, offsets=(0, .025, .05, .075)):
    """Pinned widths at native sampling and on a common 0.1 grid with several offsets, for pin 3/4/5, QMC also with Wong's instrument broadening."""
    rows = []; sw = instrument_sigma(6, 1.0)
    for k in ("wong_low", "wong_high", "wong_3a", "oh_1c", "choi_4a", "qmc", "ipt_01"):
        s = data.load(k).clip(cfg.nu_max); c = cfg.but(band_meV=BAND.get(k, cfg.band_meV)); versions = [("as given", s)] + ([("+ Wong broadening", broaden(s, sw))] if k in ("qmc", "ipt_01") else [])
        for res, q in versions:
            for pin in (3., 4., 5.):
                rows += _widths(analyse(q, c.but(pin_tol_meV=pin), with_starter=False), dict(key=k, resolution=res, pin=pin, sampling="native", offset=np.nan))
                for o in offsets if k != "ipt_01" else ():
                    rows += _widths(analyse(thinned(q, .1, o), c.but(pin_tol_meV=pin), with_starter=False), dict(key=k, resolution=res, pin=pin, sampling="0.1", offset=o))
    return pd.DataFrame(rows)


SLOPE_VARIANTS = {"baseline": {}, "window 4-15": dict(slope_hi_meV=15.), "window 4-25": dict(slope_hi_meV=25.), "window 6-20": dict(slope_lo_meV=6.), "span 0.2": dict(slope_min_nu=.2), "span 0.08": dict(slope_min_nu=.08), "rms 1": dict(slope_max_rms=1.),
                  "link 80": dict(exit_slope=80.), "link 200": dict(exit_slope=200.), "smooth 2": dict(smooth_meV=2.), "prom 5": dict(prom_sigma=5.)}


def slope_table(cfg):
    """All slope candidates with status, for every source under every variant; plus sampling and broadening."""
    out = []; sw = instrument_sigma(6, 1.0)
    for k in ("wong_low", "wong_high", "wong_3a", "oh_1c", "choi_4a", "qmc", "ipt_01"):
        s = data.load(k).clip(cfg.nu_max); c = cfg.but(band_meV=BAND.get(k, cfg.band_meV))
        for n, v in SLOPE_VARIANTS.items(): out.append(analyse(s, c.but(**v), with_starter=False).get("slopes").assign(key=k, variant=n))
        if np.median(np.diff(s.nu)) < .03:
            for o in (0, .025): out.append(analyse(thinned(s, .05, o), c, with_starter=False).get("slopes").assign(key=k, variant=f"sampled 0.05 +{o}"))
        if k == "qmc": out.append(analyse(broaden(s, sw), c, with_starter=False).get("slopes").assign(key=k, variant="+ Wong broadening"))
    return pd.concat(out, ignore_index=True)


def grid_attrition(cfg, cuts=None):
    """86 IPT maps, computed (electron) side: what happens to every slope candidate, and peak-following coverage."""
    rows = []
    for r in ch.theory_index():
        an = analyse(data.load_ipt(r["name"]).clip(cfg.nu_max), cfg.but(band_meV=60., **(cuts or {})), with_starter=False); t = an.get("slopes"); t = t[t.side == "electron"]; n = t.status.value_counts()
        rows.append({k: r[k] for k in ("name", "theta", "eps", "w0w1")} | dict(candidates=len(t), **{w: int(n.get(w, 0)) for w in ("accepted", "too_few_points", "too_small_change", "too_scattered", "moves_away")}, most_points=int(t.n.max()) if len(t) else 0,
                    median_slope=t.slope[t.status == "accepted"].median()))
    return pd.DataFrame(rows)


def separations(cfg):
    """Energy distance between the peak nearest E_F (within 5 meV) and the next credible peak on each side at ONE gate. A constant bias offset and the filling axis drop out."""
    rows = []
    for k in ("wong_low", "wong_high", "wong_3a", "oh_1c", "choi_4a", "qmc"):
        an = analyse(data.load(k).clip(cfg.nu_max), cfg, with_starter=False)
        for j, g in an.threads.groupby("j"):
            E = np.sort(g.E.values[np.abs(g.E.values) <= cfg.band_meV]); i = np.argmin(np.abs(E)) if len(E) else 0
            if len(E) < 2 or abs(E[i]) > 5: continue
            rows.append(dict(key=k, nu=an.s.nu[j], E_near=E[i], below=E[i] - E[i - 1] if i else np.nan, above=E[i + 1] - E[i] if i + 1 < len(E) else np.nan))
    return pd.DataFrame(rows)


def flow(an):
    """Sense of motion of every well-followed thread that passes through +-10 meV: sign of dE/d|nu| and how far each side of E_F it is followed.
    weight_in / weight_out: median height (relative to the highest peak of that filling) on the approaching / departing side."""
    t = an.threads.copy(); t["rel"] = t.height / t.groupby("j").height.transform("max"); out = []
    for k, g in t.groupby("thread"):
        g = g.sort_values("nu"); sg = np.sign(g.nu.median())
        if len(g) < 5 or np.ptp(g.nu) < .25 or np.abs(g.E).min() > 4 or (np.abs(g.nu) < .05).any(): continue
        into, past = g[g.E * sg > 4], g[g.E * sg < -4]                        # approaching side: E has the sign of nu
        out.append(dict(thread=k, nu_lo=g.nu.min(), nu_hi=g.nu.max(), slope_outward=np.polyfit(g.nu * sg, g.E, 1)[0] * sg, E_first=g.E.iloc[0 if sg > 0 else -1], E_last=g.E.iloc[-1 if sg > 0 else 0], n_in=len(into), n_out=len(past), weight_in=into.rel.median(), weight_out=past.rel.median()))
    return pd.DataFrame(out)


FLOW_VARIANTS = {"baseline": {}, "smooth 0.5": dict(smooth_meV=.5), "smooth 2": dict(smooth_meV=2.), "prom 5": dict(prom_sigma=5.), "link 80": dict(exit_slope=80.), "link 200": dict(exit_slope=200.)}


def motion(an, near=10., span=.25, n=5, flat=5.):
    """dE/dnu of EVERY thread that comes within `near` meV of E_F and is followed over >= span in filling. No side, no selection."""
    t = [g.sort_values("nu") for _, g in an.threads.groupby("thread") if len(g) >= n and np.ptp(g.nu) >= span and g.E.abs().min() <= near]
    s = np.array([np.polyfit(g.nu, g.E, 1)[0] for g in t]); return dict(n_peaks=len(s), n_sinking=int((s < -flat).sum()), n_flat=int((np.abs(s) <= flat).sum()), n_rising=int((s > flat).sum()), steepest_rise=s.max() if len(s) else np.nan)


def direction_check(cfg):
    """Which way do the peaks near E_F move when electrons are added? Under detection, linking, sampling, broadening and projection changes.
    Also the typical height of the approaching / departing part relative to the highest credible peak of the same filling."""
    rows = []
    for k in ("wong_low", "wong_high", "wong_3a", "oh_1c", "choi_4a", "qmc", "ipt_01", "ipt_tot"):
        s = data.load(k).clip(cfg.nu_max); c = cfg.but(band_meV=BAND.get(k, cfg.band_meV)); runs = {n: (s, c.but(**v)) for n, v in FLOW_VARIANTS.items()}
        if np.median(np.diff(s.nu)) < .03: runs["sampled 0.05"] = (thinned(s, .05, 0), c)
        if k in ("qmc", "ipt_01", "ipt_tot"): runs["+ Wong broadening"] = (broaden(s, instrument_sigma(6, 1.)), c)
        for n, (q, cc) in runs.items():
            an = analyse(q, cc, with_starter=False); t = an.threads; rel = t.height / t.groupby("j").height.transform("max"); in35 = t.prom.where(t.E.abs() <= 35); relp = in35 / in35.groupby(t.j).transform("max"); e = t.E * np.sign(t.nu); w = lambda m: float(rel[m].median()) if m.any() else np.nan
            rows.append(dict(key=k, variant=n) | motion(an) | dict(rel_height_in=w((e > 4) & (e <= 20)), rel_prom_in=float(relp[(e > 4) & (e <= 20)].median()), rel_prom_in_q25=float(relp[(e > 4) & (e <= 20)].quantile(.25)), rel_prom_in_q75=float(relp[(e > 4) & (e <= 20)].quantile(.75)), rel_prom_out=float(relp[(e < -4) & (e >= -20)].median()), rel_height_out=w((e < -4) & (e >= -20)), n_in=int(((e > 4) & (e <= 20)).sum()), n_out=int(((e < -4) & (e >= -20)).sum())))
    return pd.DataFrame(rows)


def ablation(cfg, key="wong_high"):
    """Which change of the rule matters? Same columns, one ingredient at a time."""
    from cascade_hunters import features as F
    s = data.load(key).clip(cfg.nu_max); a = analyse(s, cfg); z = analyse(s, cfg.but(switch_cost=0.), with_starter=False); m = np.abs(s.E) <= cfg.band_meV
    rules = {"highest value, ±60 meV (starter)": a.starter["ridge"], "highest value, ±35 meV": F.ridge(s.M[m], s.E[m]), "highest true peak, ±35": a.columns.E_highest.values, "most prominent peak, ±35": z.columns.E_dom.values, "+ continuity (used here)": a.columns.E_dom.values}
    return pd.DataFrame([dict(key=key, rule=n, n=len(e), pinned=int((np.abs(e) <= cfg.pin_tol_meV).sum()), at_crop_edge=int((np.abs(e) >= (58 if "60" in n else 34)).sum()), n_jumps=int((np.abs(np.diff(e)) > 8).sum()), missing=int(np.isnan(e).sum())) for n, e in rules.items()])
