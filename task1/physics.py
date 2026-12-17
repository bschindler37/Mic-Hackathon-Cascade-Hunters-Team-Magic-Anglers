"""Physics per branch: stays near zero energy, dispersions, and how intensity moves between coexisting branches.

Branch sets (decided after the pilot review): dense STM = C; Wong low and CT-QMC = A, cross-checked with C; IPT = links shared by A and C.
Every quantity is recomputed for nine detection settings (smoothing x threshold). Reliable and uncertain branches are never mixed."""
from itertools import product
import numpy as np
import pandas as pd
import data, peaks
from compare import broaden
from config import Config
from pilot_eval import steps
from pilot_link import Link, components, link

METHOD = {"wong_high": "C", "oh_1c": "C", "choi_4a": "C", "wong_low": "A", "qmc": "A", "qmc_b": "A", "ipt_01": "A&C", "ipt_b": "A&C"}
NAME = {"wong_high": "Wong high", "wong_low": "Wong low", "oh_1c": "Oh", "choi_4a": "Choi (AB)", "qmc": "CT-QMC", "qmc_b": "CT-QMC, broadened", "ipt_01": "IPT", "ipt_b": "IPT, broadened"}
LINK = Link(order=1, sigma=1., slope=40., hist=.15)                  # tuned in the pilot
SETTINGS = list(product((.7, 1., 1.5), (2., 3., 4.)))               # smoothing (meV), threshold (noise sigmas); (1, 3) is the base
TOL = 4.0


def load(key, r_c=.1):
    """'_b' = theory broadened like the 6 K Wong measurement (tip temperature and lock-in)."""
    k = key.removesuffix("_b"); s = load_run(k) if k in RUNS and k != "qmc" else data.load({"ipt": "ipt_01"}.get(k, k)).clip(4.)
    return broaden(s, SIG) if key.endswith("_b") else s


SIG = 1.31                                                          # meV, from compare.instrument_sigma for Wong


def branches(s, key, cfg, p=LINK):
    """Candidate table with a 'br' column (-1 = rejected) following the method chosen for this map, plus the edge table of the linker."""
    pk, Ms = peaks.detect(s, cfg); P, ed = link(pk, s.nu, cfg, p); m = METHOD.get(key, "A")
    if m == "A&C":
        i = np.flatnonzero(P.credible); inv = {r: k for k, r in enumerate(i)}; A, C = (set(zip(*steps(P, c)[:2])) for c in "AC"); P["br"] = -1; P.loc[i, "br"] = components(len(i), [(inv[a], inv[b]) for a, b in A & C])
    else: P["br"] = P[m]
    return P, ed, Ms


def stays(P, tol=TOL):
    """Runs of one branch inside +-tol: first and last observed filling, and whether each end is measured or only a limit."""
    out = []
    for t, g in P[P.br >= 0].sort_values("nu").groupby("br"):
        k = np.flatnonzero(g.E.abs() <= tol); n, e = g.nu.values, g.E.values
        for r in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1) if len(k) else []:
            a, b = r[0], r[-1]; cross = lambda i, j: n[i] + (n[j] - n[i]) * (np.sign(e[j]) * tol - e[i]) / (e[j] - e[i])
            out.append(dict(br=t, n=len(r), lo=cross(a, a - 1) if a else n[a], hi=cross(b, b + 1) if b < len(g) - 1 else n[b], lo_ok=a > 0, hi_ok=b < len(g) - 1, E_lo=e[a], E_hi=e[b]))
    return pd.DataFrame(out, columns=["br", "n", "lo", "hi", "lo_ok", "hi_ok", "E_lo", "E_hi"])


def match(g, R):
    """Branch of R that shares most points with g (same column, within 1.5 meV), and the share of points found again at all."""
    m = g[["j", "E"]].merge(R.loc[R.br >= 0, ["j", "E", "br"]], on="j"); m = m[(m.E_x - m.E_y).abs() <= 1.5]
    return (int(m.br.mode().iloc[0]), m.j.nunique() / len(g)) if len(m) else (-1, 0.)


def analyse(key, cfg=Config(), p=LINK):
    s = load(key); P, ed, Ms = branches(s, key, cfg, p); V = {q: branches(s, key, cfg.but(smooth_meV=q[0], prom_sigma=q[1]), p)[0] for q in SETTINGS}; rows = []
    unc = set(ed.a[ed.status == "uncertain"]) | set(ed.b[ed.status == "uncertain"]); dn = np.median(np.diff(s.nu))
    for t, g in P[P.br >= 0].groupby("br"):
        f = [match(g, V[q])[1] for q in SETTINGS]; n_min = 4 if dn > .05 else 8
        rel = len(g) >= n_min and np.median(f) >= .8 and min(f) >= .5; rows.append(dict(map=key, br=t, n=len(g), nu_lo=g.nu.min(), nu_hi=g.nu.max(), E_lo_nu=g.E.iloc[0], E_hi_nu=g.E.iloc[-1], found_median=np.median(f), found_worst=min(f), uncertain_ends=sum(i in unc for i in g.index), reliable=rel))
    return dict(key=key, s=s, P=P, ed=ed, Ms=Ms, V=V, B=pd.DataFrame(rows), cfg=cfg)


# ---------------------------------------------------------------- 1. pinning
def pinning(m):
    """Stays of every branch with the spread over settings. An end is 'measured' only if it is seen crossing +-tol in at least 7 of 9 settings."""
    out = []
    for r in stays(m["P"]).itertuples():
        if r.n < 2: continue
        g = m["P"][m["P"].br == r.br]; q = g[(g.nu >= r.lo - 1e-9) & (g.nu <= r.hi + 1e-9)]; L = []
        for v in m["V"].values():
            S = stays(v); S = S[(S.n > 1) & (S.lo < r.hi) & (S.hi > r.lo)]; b, f = match(q, v); S = S[S.br == b]
            if len(S): k = (np.minimum(S.hi, r.hi) - np.maximum(S.lo, r.lo)).idxmax(); L.append(S.loc[k])
        L = pd.DataFrame(L); n = len(L); dn = float(np.median(np.diff(m["s"].nu))); end = lambda c: "measured" if n and L[c].sum() >= 7 else "limit"
        out.append(dict(map=m["key"], br=r.br, reliable=bool(m["B"].set_index("br").reliable[r.br]), lo=r.lo, hi=r.hi, lo_min=L.lo.min(), lo_max=L.lo.max(), hi_min=L.hi.min(), hi_max=L.hi.max(), lo_end=end("lo_ok"), hi_end=end("hi_ok"), width=r.hi - r.lo, width_min=(L.hi - L.lo).min(), width_max=(L.hi - L.lo).max(), settings_found=n, step=dn))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 2. dispersion
def local(nu, e, x, half, deg):
    k = np.abs(nu - x) <= half + 1e-9
    if k.sum() < deg + 3 or not (nu[k].min() < x - .3 * half and nu[k].max() > x + .3 * half): return None
    A = np.vander(nu[k] - x, deg + 1, increasing=True); c, *_ = np.linalg.lstsq(A, e[k], rcond=None); r = e[k] - A @ c; s2 = r @ r / (k.sum() - deg - 1); se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * max(s2, .05 ** 2))
    return c, se, np.sqrt(s2), int(k.sum())


def dispersion(m, half=None):
    """Local slope (straight line) and curvature (parabola) along each reliable branch. A value is kept only if its spread over the detection
    settings and its fit error together stay below 25% or 5 meV per filling (slope), or leave it above 3 sigma (curvature)."""
    s = m["s"]; dn = np.median(np.diff(s.nu)); half = half or max(.1, 2.01 * dn); out = []
    for t in m["B"].br[m["B"].reliable]:
        g = m["P"][m["P"].br == t]; T = [v[v.br == match(g, v)[0]] for v in m["V"].values()]
        for x in np.arange(np.ceil(g.nu.min() / .05) * .05, g.nu.max(), .05):
            a = local(g.nu.values, g.E.values, x, half, 1)
            if a is None: continue
            S = [local(q.nu.values, q.E.values, x, half, 1) for q in T]; S = np.array([q[0][1] for q in S if q]); b = local(g.nu.values, g.E.values, x, 2 * half, 2); C = [local(q.nu.values, q.E.values, x, 2 * half, 2) for q in T]; C = np.array([q[0][2] * 2 for q in C if q])
            err = np.hypot(a[1][1], S.std() if len(S) > 1 else np.inf); ce = np.hypot(2 * b[1][2], C.std()) if b and len(C) > 1 else np.nan
            out.append(dict(map=m["key"], br=t, nu=x, E=a[0][0], slope=a[0][1], slope_err=err, rms=a[2], n=a[3], slope_ok=bool(len(S) >= 7 and err <= max(5, .25 * abs(a[0][1]))), curvature=2 * b[0][2] if b else np.nan, curvature_err=ce, curvature_ok=bool(b and len(C) >= 7 and abs(2 * b[0][2]) > 3 * ce)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 3. intensity
def weights(s, Ms, P, half=3.0):
    """Three measures per accepted peak. Only ratios inside ONE spectrum are used, so the tip height (setpoint) cancels.
    prom: height above the higher flanking valley. area: area above the straight line between the neighbouring valleys (at most 12 meV away).
    raw: plain integral within +-3 meV of the peak, background included."""
    w = pd.DataFrame(index=P.index, columns=["area", "raw"], dtype=float)
    for j, g in P[P.credible].groupby("j"):
        y = Ms[:, j]; e = np.sort(g.E.values)
        for i, E in zip(g.index, g.E.values):
            k = np.searchsorted(e, E); L, R = (max(E - 12, e[k - 1]) if k else E - 12), (min(E + 12, e[k + 1]) if k < len(e) - 1 else E + 12); l = np.flatnonzero((s.E >= L) & (s.E <= E)); r = np.flatnonzero((s.E >= E) & (s.E <= R))
            if len(l) < 2 or len(r) < 2: continue
            a, b = l[np.argmin(y[l])], r[np.argmin(y[r])]; q = slice(a, b + 1); base = np.interp(s.E[q], [s.E[a], s.E[b]], [y[a], y[b]]); w.loc[i, "area"] = max(np.trapezoid(y[q] - base, s.E[q]), 0); g_ = np.linspace(E - half, E + half, 25); w.loc[i, "raw"] = np.trapezoid(np.interp(g_, s.E, s.M[:, j]), g_)
    return w


def transfer(m, reach=30.):
    """Pairs of branches seen in the same spectra, one of them within +-4 meV at some filling, both inside +-30 meV and on the same side or at zero.
    share = weight of the branch that is nearer zero / sum of both, per filling. Returns the long table."""
    out = []; s = m["s"]
    for q, P in [((m["cfg"].smooth_meV, m["cfg"].prom_sigma), m["P"])] + [(q, v) for q, v in m["V"].items() if q != (1., 3.)]:
        Ms = peaks.smooth(s.M, s.dE, m["cfg"].but(smooth_meV=q[0])); P = P.join(weights(s, Ms, P)); out.append(P[P.br >= 0].assign(smooth=q[0], thr=q[1], map=m["key"]))
    return pd.concat(out)


# ---------------------------------------------------------------- the other CT-QMC runs: what does strain, temperature, order or the model change?
RUNS = {"qmc1": "CT-QMC #1: 8-band, 5.8 K", "qmc": "CT-QMC #2: 11.6 K", "qmc3": "CT-QMC #3: strain + relax., 11.6 K", "qmc5": "CT-QMC #5: ordered, 5.8 K", "qmc6": "CT-QMC #6: 46 K"}


def load_run(key):
    """Native energies are resampled to 0.5 meV within +-150 meV (linear). #5 is given for nu <= 0 only and is left like that."""
    D = data.dmft_ml.LOCAL_DATASET / "theory/qmc"; g = np.arange(-150, 150.1, .5)
    if key == "qmc1": w, nu, M = (np.loadtxt(D / "cascade_plot_1" / f) for f in ("w.dat", "nu.dat", "cascades_full.dat"))
    else:
        f, o = {"qmc": ("cascade_plot_2/aw_tot.dat", 12), "qmc3": ("cascade_plot_3/aw_tot.dat", 12), "qmc5": ("cascade_plot_5/A_tot.csv", 0), "qmc6": ("cascade_plot_6/Aw_tot.dat", 12)}[key]
        d = np.loadtxt(D / f, delimiter="," if key == "qmc5" else None, skiprows=int(key == "qmc5")); nu = np.unique(d[:, 0]); S = [d[d[:, 0] == x] for x in nu]; S = [q[np.argsort(q[:, 1])] for q in S]; return data.Spectra(key, "qmc", g, nu - o, np.array([np.interp(g, q[:, 1], q[:, 2]) for q in S]).T, np.arange(len(nu)), None, dict(name=RUNS[key])).clip(4.)
    i = np.unique(nu, return_index=True)[1]                              # a filling listed twice is used once
    return data.Spectra(key, "qmc", g, nu[i], np.array([np.interp(g, w, M[k]) for k in i]).T, i, None, dict(name=RUNS[key])).clip(4.)


def sided(s, side):
    """Hole view for both sides: h >= 0 and energies as on the hole side. The electron side is turned by (nu, E) -> (-nu, -E)."""
    if side == "hole": return s.take(np.flatnonzero(s.nu <= 1e-9))
    q = s.take(np.flatnonzero(s.nu >= -1e-9)); return data.Spectra(s.key, s.kind, -q.E[::-1], -q.nu[::-1], q.M[::-1, ::-1], q.col[::-1], None, s.meta)


def table(s, cfg):
    pk, Ms = peaks.detect(s, cfg); return pk.join(weights(s, Ms, pk))


def profile(s, cfg, N=1, half=.5, tol=TOL, reach=25., pk=None):
    """Per filling near h = N, without any linking: are there accepted peaks near zero / on the incoming (negative) side, and how is their weight shared?
    share_in = incoming / (incoming + near zero), strongest peak of each class. 0 = only a near-zero peak, 1 = only an incoming one, NaN = neither."""
    pk = table(s, cfg) if pk is None else pk; q = pk[pk.credible & pk.nu.between(-N - half - .001, -N + half + .001)]; out = []
    for j in np.flatnonzero((s.nu >= -N - half - .001) & (s.nu <= -N + half + .001)):
        g = q[q.j == j]; z, i, o = g[g.E.abs() <= tol], g[(g.E >= -reach) & (g.E < -tol)], g[(g.E > tol) & (g.E <= reach)]; r = dict(h=-s.nu[j], zero=len(z) > 0, inc=len(i) > 0, out=len(o) > 0, E_zero=z.E[z.prom.idxmax()] if len(z) else np.nan, E_in=i.E[i.prom.idxmax()] if len(i) else np.nan)
        for w in ("prom", "area", "raw"):
            a, b, c = (g_[w].max() if len(g_) else 0. for g_ in (i, z, o)); r[f"in_{w}"] = a / (a + b) if a + b > 0 else np.nan; r[f"out_{w}"] = c / (c + b) if c + b > 0 else np.nan
        out.append(r)
    return pd.DataFrame(out)


def summary(t, N=1):
    """Position numbers and intensity numbers from one profile, both by simple integration so that neither depends on a single column."""
    h = t.h.values; i = np.argsort(h); t = t.iloc[i]; h = h[i]; k = np.abs(h - N) <= .3 + 1e-6; mean = lambda v: np.nanmean(v[k]) if np.isfinite(v[k]).any() else np.nan; e = ~t.zero.values; r = dict(bare=float(np.mean(e[k])))
    run = np.split(np.flatnonzero(e), np.flatnonzero(np.diff(np.flatnonzero(e)) > 1) + 1) if e.any() else []; run = max(run, key=len) if len(run) else []      # longest stretch without a near-zero peak
    d = np.median(np.diff(h)); r |= dict(bare_lo=h[run[0]] - d / 2, bare_hi=h[run[-1]] + d / 2, bare_mid=(h[run[0]] + h[run[-1]]) / 2, bare_width=h[run[-1]] - h[run[0]] + d, touches=bool(run[0] == 0 or run[-1] == len(h) - 1)) if len(run) else dict(bare_lo=np.nan, bare_hi=np.nan, bare_mid=np.nan, bare_width=0., touches=False)
    both = t.zero.values & t.inc.values; r["coexist"] = float(np.mean(both[k]))
    for w in ("prom", "area", "raw"): r[f"in_{w}"] = mean(t[f"in_{w}"].values); r[f"pair_{w}"] = float(np.median(t[f"in_{w}"].values[both & k])) if (both & k).any() else np.nan; r[f"out_{w}"] = mean(t[f"out_{w}"].values)
    return r


def pairs(m, N=1, half=.5):
    """Spectra near h = N (hole side) in which a near-zero and an incoming branch are both seen, for the base setting and the other eight.
    both_reliable: both peaks belong to reliable branches. Branches of another setting inherit the class of the base branch they match."""
    out = []; s = m["s"]; B = m["B"].set_index("br").reliable
    for q, P in m["V"].items():
        c = m["cfg"].but(smooth_meV=q[0], prom_sigma=q[1]); P = P[P.credible & P.nu.between(-N - half, -N + half)]; P = P.join(weights(s, peaks.smooth(s.M, s.dE, c), P))
        base = m["P"]; base = base[base.br >= 0]
        for j, g in P.groupby("j"):
            z, i = g[g.E.abs() <= TOL], g[(g.E < -TOL) & (g.E >= -25)]
            if not len(z) or not len(i): continue
            z, i = z.loc[z.prom.idxmax()], i.loc[i.prom.idxmax()]; b = base[base.j == j]; rel = [bool(len(b) and (b.E - x.E).abs().min() <= 1.5 and B[b.br[(b.E - x.E).abs().idxmin()]]) for x in (z, i)]
            out.append(dict(map=m["key"], smooth=q[0], thr=q[1], h=-s.nu[j], E_zero=z.E, E_in=i.E, both_reliable=all(rel), **{w: i[w] / (i[w] + z[w]) for w in ("prom", "area", "raw")}))
    return pd.DataFrame(out, columns=["map", "smooth", "thr", "h", "E_zero", "E_in", "both_reliable", "prom", "area", "raw"]).astype({"both_reliable": bool})


# ---------------------------------------------------------------- test: is intensity transfer a better discriminator than position?
POSITION = {"bare_mid": "centre of the interval without a peak near zero", "bare_hi": "filling where the next peak reaches zero", "bare_width": "width of that interval"}
INTENSITY = {"pair": "incoming share where both peaks are seen", "in": "incoming share, mean over h = N ± 0.3"}
STM = ["wong_high", "wong_low", "oh_1c", "choi_4a"]


def variants(s, N=1, cfg=Config()):
    """The same numbers under every reasonable convention: 9 detection settings x limit of 3, 4, 5 meV; intensity also x 3 measures."""
    out = []
    for sm, th in SETTINGS:
        c = cfg.but(smooth_meV=sm, prom_sigma=th); pk = table(s, c)
        for tol in (3., 4., 5.):
            t = profile(s, c, N, tol=tol, pk=pk); q = summary(t, N); b = dict(smooth=sm, thr=th, tol=tol); ok = q["bare_width"] > 0 and not q["touches"]
            out += [b | dict(measure="", observable=o, value=q[o] if ok else (0. if o == "bare_width" and q["bare_width"] == 0 else np.nan)) for o in POSITION]
            out += [b | dict(measure=w, observable=o, value=q[f"{o}_{w}"]) for o in INTENSITY for w in ("prom", "area", "raw")]
    return pd.DataFrame(out)


GATE = .05                                                          # assumed error of the STM filling axis near h = 1, 2 (Wong: ticks read to +-0.5 V = 0.05)


def moved(s, d): return data.Spectra(s.key, s.kind, s.E, s.nu + d, s.M, s.col, s.gate, s.meta)


def all_variants(N=1, broad=SIG, gate=GATE):
    """Hole side. Theory is broadened like Wong; STM is used as measured, with its filling axis moved by -gate, 0, +gate."""
    out = [variants(moved(sided(data.load(k).clip(4.), "hole"), d), N).assign(map=k, group="STM", shift=d) for k in STM for d in ((-gate, 0., gate) if gate else (0.,))]
    out += [variants(sided(broaden(load_run(k), broad), "hole"), N).assign(map=k, group="theory") for k in RUNS]; return pd.concat(out, ignore_index=True)


def discrimination(V, fixed=None):
    """signal = sd of the map medians; noise = rms over maps of the sd across conventions. ratio > 1 means maps differ by more than our choices matter.
    fixed: keep only one intensity measure, to see how much of the noise is the choice of measure."""
    if fixed: V = V[V.measure.isin(["", fixed])]
    rows = []
    for o, g in V.groupby("observable", sort=False):
        q = g.groupby("map").value.agg(["median", "std", "count", "size"]); q = q[q["count"] >= .5 * q["size"]]; n = np.sqrt((q["std"] ** 2).mean())
        rows.append(dict(observable=o, kind="position" if o in POSITION else "intensity", measure=fixed or "all", maps=len(q), signal=q["median"].std(), noise=n, ratio=q["median"].std() / n))
    return pd.DataFrame(rows)


def ipt_grid(N=1):
    """All 86 IPT maps, broadened: can theta, eps, w0/w1 be read from each observable? Leave-one-out R2 of a quadratic fit in the three parameters."""
    import cascade_hunters as ch
    rows = []
    for r in ch.theory_index():
        s = sided(broaden(data.load_ipt(r["name"]).clip(4.), SIG), "hole")
        for sm in (.7, 1., 1.5):
            c = Config().but(smooth_meV=sm); pk = table(s, c)
            for tol in (3., 4., 5.):
                q = summary(profile(s, c, N, tol=tol, pk=pk), N); ok = q["bare_width"] > 0 and not q["touches"]
                rows += [dict(name=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], smooth=sm, tol=tol, thr=3., measure="", observable=o, value=q[o] if ok else np.nan) for o in POSITION]
                rows += [dict(name=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], smooth=sm, tol=tol, thr=3., measure=w, observable=o, value=q[f"{o}_{w}"]) for o in INTENSITY for w in ("prom", "area", "raw")]
    return pd.DataFrame(rows)


def readable(G):
    """Leave-one-out R2 of each observable against the model parameters, one value per map (median over conventions)."""
    out = []
    for (o, w), g in G.groupby(["observable", "measure"], sort=False):
        q = g.groupby(["name", "theta", "eps", "w0w1"]).value.median().dropna().reset_index(); n = g.name.nunique()
        if len(q) < 25: out.append(dict(observable=o, measure=w, maps=len(q), of=n, r2=np.nan)); continue
        X = q[["theta", "eps", "w0w1"]].values; X = (X - X.mean(0)) / X.std(0); A = np.c_[np.ones(len(X)), X, X ** 2, X[:, :1] * X[:, 1:2], X[:, :1] * X[:, 2:], X[:, 1:2] * X[:, 2:]]
        H = A @ np.linalg.pinv(A); y = q.value.values; e = (y - H @ y) / (1 - np.diag(H)); out.append(dict(observable=o, measure=w, maps=len(q), of=n, r2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- entry into the pinned range, and agreement of branch energies
def entries(m, tols=(3., 4., 5.)):
    """Filling h where a reliable hole-side branch, followed from below, reaches -tol. Measured crossings only. One row per setting and tol."""
    rel = m["B"].br[m["B"].reliable]; out = []
    for t in rel:
        g = m["P"][m["P"].br == t]
        if g.nu.min() > .05: continue
        for q, v in m["V"].items():
            b, f = match(g, v); w = v[v.br == b]
            for tol in tols:
                S = stays(w, tol); S = S[(S.n > 1) & S.hi_ok.astype(bool) & (S.E_hi < 0) & (S.hi < .05) & (S.hi > -1.95)]; out += [dict(map=m["key"], br=t, smooth=q[0], thr=q[1], tol=tol, h=-x) for x in S.hi.astype(float).nlargest(1)]
    d = pd.DataFrame(out, columns=["map", "br", "smooth", "thr", "tol", "h"]); n = d.groupby("br").h.transform("size"); return d[n >= .6 * 9 * len(tols)]


def curves(m, side="hole", lo=-20., hi=TOL):
    """Reliable branches below +tol in the hole view: list of (h, E). On the electron side energies and fillings are turned first."""
    sg = 1 if side == "hole" else -1; P, rel = m["P"], m["B"].br[m["B"].reliable]; out = []
    for t in rel:
        g = P[P.br == t]; h, e = -sg * g.nu.values, sg * g.E.values; i = np.argsort(h); h, e = h[i], e[i]; k = (h >= 0) & (e >= lo) & (e <= hi)
        if k.sum() >= 3: out.append((h[k], e[k]))
    return out


def agreement(a, b, side="hole", rng=(.1, 1.9), near=3., shift=0.):
    """How well the branches of b lie on those of a. On a grid of h every peak of a takes the nearest peak of b (and the reverse).
    Nothing is fitted. found = share within `near` meV in both directions; med = median distance where both have a branch."""
    H = np.arange(rng[0], rng[1] + 1e-9, .02); at = lambda C, h: [np.interp(h, x, y) for x, y in C if x[0] <= h <= x[-1]]; A, B = curves(a, side), [(x + shift, y) for x, y in curves(b, side)]; d, n, ok = [], 0, 0
    for h in H:
        p, q = at(A, h), at(B, h)
        for u, v in ((p, q), (q, p)):
            for x in u: n += 1; z = min((abs(x - y) for y in v), default=np.inf); ok += z <= near; d += [z] if np.isfinite(z) else []
    return dict(stm=a["key"], run=b["key"], side=side, compared=n, found=ok / n if n else np.nan, med=float(np.median(d)) if d else np.nan)


def handover(Q, lo=.6, hi=1.01, least=4):
    """Growth of the incoming share per hole on the way to h = 1 (straight line through spectra with both peaks), per map, setting and measure."""
    out = []
    for (m, s, t), g in Q[Q.h.between(lo, hi)].groupby(["map", "smooth", "thr"], sort=False):
        if len(g) < least or np.ptp(g.h) < .1: continue
        out += [dict(map=m, smooth=s, thr=t, measure=w, n=len(g), reliable_share=g.both_reliable.mean(), growth=np.polyfit(g.h.astype(float), g[w].astype(float), 1)[0]) for w in ("prom", "area", "raw")]
    return pd.DataFrame(out, columns=["map", "smooth", "thr", "measure", "n", "reliable_share", "growth"])


def overlap(G, w="area"):
    """Share of the averaged incoming share that a linear fit in the two position numbers explains, over the IPT maps."""
    p = G[G.measure.isin(["", w])].groupby(["name", "observable"]).value.median().unstack().dropna(subset=["bare_hi", "bare_width", "in"]); A = np.c_[np.ones(len(p)), p[["bare_hi", "bare_width"]]]; y = p["in"].values
    return dict(maps=len(p), r2=1 - ((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
