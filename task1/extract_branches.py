"""Stage 1: one map in, every resolved peak and branch out. No feature is computed here and no physics is assumed.

    from extract_branches import extract_branches, save, load
    bundle = extract_branches(dict(source_id="my_map", modality="stm", E_meV=E, nu=nu, M=M, bias_sign="E = e*V_sample",
                                   units=dict(E="meV", nu="carriers per moire cell", M="nS")))
    save(bundle, "my_map_bundle.npz")

    python task1/extract_branches.py my_map.npz my_map_bundle.npz --modality stm --bias-sign "E = e*V_sample" --units-m nS

Detection and linking are frozen: peaks.detect, pilot_link.link and the nine settings of physics.SETTINGS."""
import argparse
import hashlib
import json
from dataclasses import dataclass
import numpy as np
import pandas as pd
import physics  # noqa: F401  (imports dmft_ml first)
import peaks
from cascade_hunters import features as starter
from catalogue_config import CFG, DEFAULT_METHOD, sampling_rule
from compare import broaden
from config import Config
from data import Spectra
from pilot_eval import steps
from pilot_link import Link, components, link

SCHEMA = "branch-bundle-1"
PEAK = ["j", "nu", "E", "E_sample", "height", "prom", "fwhm", "noise", "snr", "floor", "credible", "reject", "valley_lo_E", "valley_lo", "valley_hi_E", "valley_hi", "area", "raw", "area_ok", "raw_ok", "raw_overlap", "native_dE", "A", "B", "C", "br"]
LINKS = ["a", "b", "br", "dj", "dnu", "dE", "in_A", "in_B", "in_C", "bridge", "mid_is"]
EDGES = ["a", "b", "status", "why", "z_up", "z_down", "margin_up", "margin_down", "mid_row", "mid_E", "mid_z"]


@dataclass
class BranchBundle:
    meta: dict          # everything about the source, the conventions and the processing
    E: np.ndarray       # meV, uniform
    nu: np.ndarray      # carriers per moire cell, ascending
    M: np.ndarray       # processed map (n_E, n_nu), NaN = masked
    arrays: dict        # column index, gate, native and untrimmed axes, masks, starter ridge per smoothing
    peaks: dict         # setting -> table of all maxima, accepted or not
    links: dict         # setting -> links of the adopted branches
    edges: dict         # setting -> evidence of every considered link (firm, bridge, uncertain)
    branches: pd.DataFrame


# ---------------------------------------------------------------- input
def need(ok, msg):
    if not ok: raise ValueError("extract_branches: " + msg)


def from_spectra(s, **k):
    """A data.Spectra object as plain input. Missing declarations must be given as keywords."""
    d = dict(source_id=s.key, modality=s.kind, E_meV=s.E, nu=s.nu, M=s.M, gate=s.gate, original_columns=s.col, meta=dict(s.meta)); return d | k


def prepare(x, cfg):
    """Validate, sort axes together with their values, move a non-uniform energy grid onto a uniform one, broaden theory on request, trim filling."""
    need(isinstance(x, dict), "give a dict of arrays or a data.Spectra object")
    for k in ("source_id", "modality", "E_meV", "nu", "M", "units", "bias_sign"): need(x.get(k) is not None, f"'{k}' is missing" + (" (say whether E < 0 means occupied states)" if k == "bias_sign" else ""))
    need(isinstance(x["units"], dict) and {"E", "nu", "M"} <= set(x["units"]), "'units' needs entries for E, nu and M")
    need(any(u in str(x["units"]["E"]) for u in ("meV", "mV")), f"energy unit '{x['units']['E']}' is not meV or mV; convert first"); scale = 1.
    E, nu, M = np.asarray(x["E_meV"], float) * scale, np.asarray(x["nu"], float), np.asarray(x["M"], float)
    need(E.ndim == nu.ndim == 1 and M.ndim == 2, "E_meV and nu are 1D, M is 2D"); need(M.shape == (len(E), len(nu)), f"M has shape {M.shape}, expected (n_energy, n_filling) = ({len(E)}, {len(nu)})" + ("; it looks transposed" if M.shape == (len(nu), len(E)) else ""))
    need(not (len(E) == len(nu) and not x.get("orientation_checked")), "n_energy equals n_filling, so the orientation cannot be checked; set orientation_checked=True if M is (n_energy, n_filling)")
    need(np.isfinite(E).all() and np.isfinite(nu).all(), "axes contain NaN"); need(len(np.unique(E)) == len(E), "energy axis repeats values"); need(len(np.unique(nu)) == len(nu), "a filling is listed twice; keep one spectrum per filling")
    need(len(E) >= 20 and len(nu) >= 1, "fewer than 20 energies"); need(E.min() < 0 < E.max(), "the energy axis must include E = 0")
    col = np.asarray(x.get("original_columns") if x.get("original_columns") is not None else np.arange(len(nu))); gate = None if x.get("gate") is None else np.asarray(x["gate"], float); need(gate is None or gate.shape == nu.shape, "gate and nu differ in length")
    dE, dn = np.diff(E), np.diff(nu); acquired = dict(E="ascending" if (dE > 0).all() else "descending" if (dE < 0).all() else "mixed", nu="ascending" if (dn > 0).all() else "descending" if (dn < 0).all() else "mixed")
    i, o = np.argsort(E), np.argsort(nu); E, nu, M, col = E[i], nu[o], M[np.ix_(i, o)], col[o]; gate = None if gate is None else gate[o]; M = np.where(np.isfinite(M), M, np.nan)
    native = E.copy(); d = np.diff(E); tr = dict(kind="none"); near = (native[1:] >= -60) & (native[:-1] <= 60); need(d[near].max() <= cfg["max_native_gap_meV"], f"energy grid has a hole of {d[near].max():.1f} meV inside |E| <= 60 meV")
    if np.ptp(d) >= 1e-3 * d.mean():
        h = cfg["resample_meV"]; g = np.arange(np.ceil(E[0] / h), np.floor(E[-1] / h) + 1) * h; g = g[np.abs(g) <= max(150., 0)] ; M = np.array([np.interp(g, E, c) for c in M.T]).T; E = g; tr = dict(kind="linear interpolation", step_meV=h, range_meV=[float(g[0]), float(g[-1])], why="the detector needs a uniform energy grid", native_step_min=float(d.min()), native_step_max=float(d.max()))
    full = dict(nu_full=nu.copy(), gate_full=np.full(len(nu), np.nan) if gate is None else gate.copy(), col_full=col.copy()); s = Spectra(x["source_id"], x["modality"], E, nu, M, col, gate, {})
    if x.get("broaden_meV"): need(x["modality"] in ("ipt", "qmc", "nca"), "extra broadening is allowed for theory only"); s = broaden(s, x["broaden_meV"])
    return s.clip(cfg["detection"]["nu_max"]), native, full, acquired, tr


# ---------------------------------------------------------------- measurements per peak
def measure(s, Ms, P, native, half=3.):
    """Same area and raw integral as physics.weights, plus the two valleys and flags. Area: above the line joining the valleys, at most 12 meV away."""
    n = len(P); W = {k: np.full(n, np.nan) for k in ("valley_lo_E", "valley_lo", "valley_hi_E", "valley_hi", "area", "raw")}; aok, rok, ov = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool); EE, cr, J = P.E.values, P.credible.values, P.j.values; pos = np.arange(n)
    for j in np.unique(J[cr]):
        ix = pos[cr & (J == j)]; ix = ix[np.argsort(EE[ix])]; e = EE[ix]; y = Ms[:, j]
        for k, (i, x) in enumerate(zip(ix, e)):
            L, R = (max(x - 12, e[k - 1]) if k else x - 12), (min(x + 12, e[k + 1]) if k < len(e) - 1 else x + 12); l = np.flatnonzero((s.E >= L) & (s.E <= x)); r = np.flatnonzero((s.E >= x) & (s.E <= R)); ov[i] = (k and x - e[k - 1] < 2 * half) or (k < len(e) - 1 and e[k + 1] - x < 2 * half)
            if len(l) < 2 or len(r) < 2: continue
            a, b = l[np.argmin(y[l])], r[np.argmin(y[r])]; q = slice(a, b + 1); line = np.interp(s.E[q], [s.E[a], s.E[b]], [y[a], y[b]]); W["valley_lo_E"][i], W["valley_lo"][i], W["valley_hi_E"][i], W["valley_hi"][i] = s.E[a], y[a], s.E[b], y[b]
            W["area"][i] = max(np.trapezoid(y[q] - line, s.E[q]), 0); aok[i] = (L >= s.E[0]) and (R <= s.E[-1]); g = np.linspace(x - half, x + half, 25); W["raw"][i] = np.trapezoid(np.interp(g, s.E, s.M[:, j]), g); rok[i] = x - half >= s.E[0] and x + half <= s.E[-1]
    W["area"][~aok] = np.nan; W["raw"][~rok] = np.nan                                                     # truncated integrals are masked, not shortened
    d = np.diff(native); c = np.clip(np.searchsorted(native, EE) - 1, 0, len(d) - 1); ej = np.abs(s.E[:, None] - EE[None]).argmin(0) if n else np.array([], int)
    return P.assign(**W, area_ok=aok, raw_ok=rok, raw_overlap=ov, native_dE=d[c] if n else [], E_sample=s.E[ej] if n else [])


def adopt(P, ed, method):
    """Adopted branch ids. A or C: taken over. A&C: connected parts of the links that A and C share."""
    if method in ("A", "B", "C"): P["br"] = P[method]; return P
    need(method == "A&C", f"unknown linking method '{method}'"); i = np.flatnonzero(P.credible); inv = {r: k for k, r in enumerate(i)}; A, C = (set(zip(*steps(P, c)[:2])) for c in "AC"); P["br"] = -1; P.loc[i, "br"] = components(len(i), [(inv[a], inv[b]) for a, b in A & C]); return P


def linked(P, ed):
    """Links of the adopted branches with the methods that also make them."""
    S = {c: set(zip(*steps(P, c)[:2])) for c in "ABC"}; a, b, dj = steps(P, "br"); br = {(r.a, r.b): r.why for r in ed[ed.status == "bridge"].itertuples()}; e, nu = P.E.values, P.nu.values
    return pd.DataFrame(dict(a=a, b=b, br=P.br.values[a], dj=dj, dnu=nu[b] - nu[a], dE=e[b] - e[a], in_A=[x in S["A"] for x in zip(a, b)], in_B=[x in S["B"] for x in zip(a, b)], in_C=[x in S["C"] for x in zip(a, b)], bridge=dj > 1, mid_is=[br.get(x, "") for x in zip(a, b)]), columns=LINKS)


def one_setting(s, q, cfg, method, native, unobs):
    c = Config(**cfg["detection"]).but(smooth_meV=q[0], prom_sigma=q[1]); pk, Ms = peaks.detect(s, c)
    if unobs: k = pk.credible & (pk.E.abs() < unobs["E_abs_below"]); pk.loc[k, "credible"] = False; pk.loc[k, "reject"] = "unobservable"          # an artefact region: maxima are kept but never linked
    if len(pk) == 0 or not pk.credible.any(): P = pk.sort_values(["j", "E"]).reset_index(drop=True).assign(A=-1, B=-1, C=-1, br=-1); ed = pd.DataFrame(columns=EDGES)
    else: P, ed = link(pk, s.nu, c, Link(**cfg["link"])); P = adopt(P, ed, method)
    P = measure(s, Ms, P, native)[PEAK]; return P, linked(P, ed), ed.reindex(columns=EDGES), Ms


def found_again(g, R, tol):
    """Share of the columns of branch g in which R has any accepted peak within tol (the older reliability rule)."""
    m = g[["j", "E"]].merge(R.loc[R.br >= 0, ["j", "E"]], on="j"); return m.j[(m.E_x - m.E_y).abs() <= tol].nunique() / len(g)


def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def extract_branches(spectrum, config=CFG, **declared):
    """Single map -> BranchBundle. `spectrum` is a dict of arrays (see module text) or a data.Spectra plus keywords units=, bias_sign=, method=."""
    x = from_spectra(spectrum, **declared) if isinstance(spectrum, Spectra) else dict(spectrum) | declared; cfg = config; s, native, full, acquired, tr = prepare(x, cfg); need(len(s.nu) > 0, "no filling inside |nu| <= 4")
    dn = float(np.median(np.diff(s.nu))) if len(s.nu) > 1 else np.nan; m = x.get("method") or DEFAULT_METHOD.get(x["modality"]); need(m is not None, f"no linking method given and no default for modality '{x['modality']}' (defaults: {DEFAULT_METHOD})"); how = "given" if x.get("method") else f"default for {x['modality']}: {m}"
    if m == "sampling rule": m = sampling_rule(dn); how += f", median step {dn:.4f}"
    un = x.get("unobservable"); R = {tuple(q): one_setting(s, q, cfg, m, native, un) for q in cfg["settings"]}; b = tuple(cfg["base"]); P, L, ed, Ms = R[b]
    valid = np.isfinite(s.M).all(0); rows = []; unc = set(ed.a[ed.status == "uncertain"]) | set(ed.b[ed.status == "uncertain"]); n_min = 4 if not dn <= .05 else 8; other = {"A": "in_C", "C": "in_A", "B": "in_A", "A&C": "in_B"}[m]
    for t, g in P[P.br >= 0].groupby("br"):
        f = [found_again(g, R[tuple(q)][0], cfg["match_meV"]) for q in cfg["settings"]]; l = L[L.br == t]
        rows.append(dict(br=int(t), n=len(g), nu_lo=g.nu.min(), nu_hi=g.nu.max(), E_at_nu_lo=g.E.iloc[0], E_at_nu_hi=g.E.iloc[-1], E_min=g.E.min(), E_max=g.E.max(), n_links=len(l), n_bridges=int(l.bridge.sum()), other_linker=other[-1], linker_agreement=float(l[other].mean()) if len(l) else np.nan, uncertain_ends=sum(i in unc for i in g.index), found_median=np.median(f), found_worst=min(f), legacy_reliable=bool(len(g) >= n_min and np.median(f) >= .8 and min(f) >= .5)))
    rid = {}
    for sm in sorted({q[0] for q in cfg["settings"]}):                                                  # organisers' ridge, block by block so that NaN cannot spread
        r = np.full(len(s.nu), np.nan); k = np.flatnonzero(valid)
        for blk in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1) if len(k) else []: r[blk] = starter.ridge(s.M[:, blk], s.E, 60., sm)
        rid[f"ridge_{sm:g}"] = r
    meta = dict(schema=SCHEMA, config=cfg, source_id=x["source_id"], modality=x["modality"], units=x["units"], bias_sign=x["bias_sign"], method=m, method_choice=how, median_step=dn, acquired_order=acquired, energy_transform=tr, broaden_meV=x.get("broaden_meV", 0), unobservable=un, independent_sides=bool(x.get("independent_sides", True)), mirrored_side=x.get("mirrored_side"),
                source=x.get("meta", {}), native_energy_step=float(np.median(np.diff(native))), input_sha256=sha(np.r_[np.ravel(x["E_meV"]), np.ravel(x["nu"]), np.ravel(x["M"])].astype(float)), noise_note="noise scale = robust spread of raw minus smoothed; on theory maps it only describes the numerical detection")
    arr = dict(col=s.col, gate=np.full(len(s.nu), np.nan) if s.gate is None else s.gate, valid=valid, E_native=native, Ms=Ms, **full, **rid)
    return BranchBundle(meta, s.E, s.nu, s.M, arr, {q: v[0] for q, v in R.items()}, {q: v[1] for q, v in R.items()}, {q: v[2] for q, v in R.items()}, pd.DataFrame(rows, columns=["br", "n", "nu_lo", "nu_hi", "E_at_nu_lo", "E_at_nu_hi", "E_min", "E_max", "n_links", "n_bridges", "other_linker", "linker_agreement", "uncertain_ends", "found_median", "found_worst", "legacy_reliable"]))


# ---------------------------------------------------------------- storage: one npz, readable without this code
def pack(t):
    out = {}
    for c in t.columns: v = t[c].to_numpy(); out[c] = v.astype(str) if v.dtype == object or not isinstance(v.dtype, np.dtype) or v.dtype.kind not in "biuf" else v
    return out


def save(b, path):
    z = dict(meta=json.dumps(b.meta, default=lambda v: v.item() if hasattr(v, "item") else v.tolist() if hasattr(v, "tolist") else str(v)), E=b.E, nu=b.nu, M=b.M) | {f"arr/{k}": v for k, v in b.arrays.items()}
    for kind in ("peaks", "links", "edges"):
        for (sm, th), t in getattr(b, kind).items(): z |= {f"{kind}/{sm:g}_{th:g}/{c}": v for c, v in pack(t).items()}
    z |= {f"branches/{c}": v for c, v in pack(b.branches).items()}; np.savez_compressed(path, **z)


def load(path):
    with np.load(path, allow_pickle=False) as z: d = {k: z[k] for k in z.files}
    meta = json.loads(str(d["meta"])); need(meta.get("schema") == SCHEMA, f"not a {SCHEMA} file"); text = {"reject", "status", "why", "mid_is", "other_linker"}
    def tab(pre): return pd.DataFrame({k[len(pre):]: (v.astype(str).astype(object) if k[len(pre):] in text else v) for k, v in d.items() if k.startswith(pre)})
    Q = [tuple(q) for q in meta["config"]["settings"]]; T = {kind: {q: tab(f"{kind}/{q[0]:g}_{q[1]:g}/") for q in Q} for kind in ("peaks", "links", "edges")}
    for q in Q:
        for c in ("z_up", "z_down", "margin_up", "margin_down", "mid_row", "mid_E", "mid_z"): T["edges"][q][c] = pd.to_numeric(T["edges"][q][c], errors="coerce").astype(float)
    return BranchBundle(meta, d["E"], d["nu"], d["M"], {k[4:]: v for k, v in d.items() if k.startswith("arr/")}, T["peaks"], T["links"], T["edges"], tab("branches/"))


def main():
    a = argparse.ArgumentParser(description="Stage 1: extract branches from an NPZ with arrays E_meV, nu, M[n_energy, n_filling] and optionally gate."); a.add_argument("input"); a.add_argument("output"); a.add_argument("--id"); a.add_argument("--modality", required=True, choices=list(DEFAULT_METHOD)); a.add_argument("--bias-sign", required=True); a.add_argument("--units-m", required=True); a.add_argument("--method", choices=["A", "B", "C", "A&C"]); a = a.parse_args()
    with np.load(a.input, allow_pickle=False) as z: d = {k: z[k] for k in ("E_meV", "nu", "M", "gate") if k in z.files}
    b = extract_branches(d | dict(source_id=a.id or a.input, modality=a.modality, bias_sign=a.bias_sign, units=dict(E="meV", nu="carriers per moire cell", M=a.units_m), method=a.method)); save(b, a.output); print(f"{len(b.branches)} branches, method {b.meta['method']}, {len(b.nu)} fillings -> {a.output}")


if __name__ == "__main__":
    main()
