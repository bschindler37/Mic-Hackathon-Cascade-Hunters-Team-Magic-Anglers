"""Line-cut features of cascades, the same for experiment and theory (section "Why the spectra look so different").

Per integer interval (n, n+1) on each side, columns at least 0.08 away from the integers:
  hump    = brightest point on the *occupied* side, 8..45 meV from E_F (nu > 0: E < 0; nu < 0: E > 0)
  ef      = brightest point within |E| <= 8 meV (tolerates bias offsets of a few meV)
  ratio   = ef / hump per column. We report the *maximum* over the interval (the most-pinned column, robust to a
            0.1-0.3 error in the filling calibration) and the median hump position over the interval.
At the CNP (|nu| <= 0.08): the peaks below and above E_F (3..45 meV), their splitting and midpoint.
Theory is broadened like an STM (thermal T + lock-in + Gaussian sigma) before the features are taken.

    uv run python task1/spectra_features.py      # prints the table, writes task1/results/spectra_features.json
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

import dmft_ml  # noqa: F401  (before cascade_hunters)
import cascade_hunters as ch
from cascade_hunters._pseudoexp import broaden
from cascade_hunters.io import gate_to_nu

D = ch.io.data_dir()
QMC = D / "theory/qmc"
HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- loaders -> (E, nu, M[E, nu])
def _uniform(nu, w, A, dw=0.25, wmax=150.0):
    wu = np.arange(-wmax, wmax + 1e-9, dw)
    return nu, wu, np.array([np.interp(wu, w, a) for a in A])


def _triplets(path, offset):
    d = np.loadtxt(path, delimiter="," if str(path).endswith(".csv") else None, skiprows=1 if str(path).endswith(".csv") else 0)
    nu, w = np.unique(d[:, 0]), np.unique(d[:, 1])
    return nu - offset, w, d[:, 2].reshape(len(nu), len(w))


def load_qmc(k):
    if k == 1:
        nu = np.loadtxt(QMC / "cascade_plot_1/nu.dat")
        w = np.loadtxt(QMC / "cascade_plot_1/w.dat")
        A = np.loadtxt(QMC / "cascade_plot_1/cascades_full.dat")
        o = np.argsort(nu, kind="stable")
        return _uniform(nu[o], w, A[o])
    path = {2: "cascade_plot_2/aw_tot.dat", 3: "cascade_plot_3/aw_tot.dat", 5: "cascade_plot_5/A_tot.csv", 6: "cascade_plot_6/Aw_tot.dat"}[
        k
    ]
    nu, w, A = _triplets(QMC / path, 0.0 if k == 5 else 12.0)
    return _uniform(nu, w, A)


def theory_cut(nu, w, A, T=6.0, V_mod=1.0, sigma=0.5):
    sel = np.abs(w) <= 100
    L = broaden(A, w, T, V_mod, sigma)
    return w[sel], nu, L[:, sel].T


def load_ipt(name, r_cf):
    c = ch.load_theory(name)  # mirrored to nu < 0
    return c.nu, c.w, c.Af + r_cf * c.Ac


def load_exp(ds, panel):
    e = ch.load_experiment(ds, panel)
    E, M = e["bias"].astype(float), e["didv"].astype(float)
    if np.median(M) < 0:
        M = -M
    M = gaussian_filter1d(M, 0.5 / (E[1] - E[0]), axis=0)
    return E, gate_to_nu(e["gate"], e["panel_meta"]), M


# ----------------------------------------------------------------------------- features
def features(E, nu, M):
    out = {"intervals": {}}
    for n in range(-4, 4):
        m = (nu > n + 0.08) & (nu < n + 1 - 0.08)
        if m.sum() < 2:
            continue
        occ = (E <= -8) & (E >= -45) if n >= 0 else (E >= 8) & (E <= 45)
        ef = np.abs(E) <= 8
        if not occ.any() or not ef.any():
            continue
        cols = M[:, m]
        hump_h, hump_e = cols[occ].max(0), E[occ][np.argmax(cols[occ], 0)]
        ratio = cols[ef].max(0) / (hump_h + 1e-12)
        out["intervals"][f"{n}..{n + 1}"] = dict(
            ratio_max=round(float(ratio.max()), 2),
            ratio_median=round(float(np.median(ratio)), 2),
            hump_meV=round(float(np.median(np.abs(hump_e))), 1),
        )
    m0 = np.abs(nu) <= 0.08
    if m0.any():
        s = M[:, m0].mean(1)
        lo, hi = (E >= -45) & (E <= -3), (E >= 3) & (E <= 45)
        a, b = E[lo][np.argmax(s[lo])], E[hi][np.argmax(s[hi])]
        out["cnp"] = dict(
            below=round(float(a), 1), above=round(float(b), 1), splitting=round(float(b - a), 1), midpoint=round(float((a + b) / 2), 1)
        )
    iv = out["intervals"].values()
    if iv:
        out["summary"] = dict(
            ratio_max_median=round(float(np.median([x["ratio_max"] for x in iv])), 2),
            hump_median=round(float(np.median([x["hump_meV"] for x in iv])), 1),
        )
    return out


def sources(r_cf_exp=0.15):
    """name -> (E, nu, M). Theory spectra broadened like a 6 K STM."""
    S = {}
    for ds, p, lab in (
        ("wong2020", "fig1c_low_res", "exp Wong 1c (AA, 6 K)"),
        ("wong2020", "fig3a", "exp Wong 3a (AB, 6 K)"),
        ("choi2021natphys", "fig4a", "exp Choi 4a (AB, 0.4 K)"),
        ("oh2021", "fig1c", "exp Oh 1c (AA, 0.25 K)"),
    ):
        S[lab] = load_exp(ds, p)
    for name in ("th1.06_xi10_eps6", "th1.06_xi10_eps8", "th1.06_xi10_eps10", "th1.06_w0.7_xi10_eps10"):
        S[f"IPT {name.replace('_xi10', '')} (A_f+{r_cf_exp}A_c)"] = theory_cut(*load_ipt(name, r_cf_exp))
        S[f"IPT {name.replace('_xi10', '')} (A_f+A_c)"] = theory_cut(*load_ipt(name, 1.0))
    for k, lab in (
        (2, "QMC #2 THF 11.6 K symmetric"),
        (3, "QMC #3 THF 11.6 K strain 0.15%"),
        (5, "QMC #5 THF 5.8 K ordered K-IVC"),
        (6, "QMC #6 THF 46.4 K symmetric"),
        (1, "QMC #1 8-band 5.8 K symmetric"),
    ):
        S[lab] = theory_cut(*load_qmc(k))
    return S


if __name__ == "__main__":
    S = sources()
    res = {k: features(*v) for k, v in S.items()}
    print(f"{'source':48s} {'EF/hump (max per interval, median)':>36s} {'hump meV':>9s}  CNP split / midpoint")
    for k, r in res.items():
        s = r.get("summary", {})
        c = r.get("cnp", {})
        print(
            f"{k:48s} {s.get('ratio_max_median', float('nan')):36.2f} {s.get('hump_median', float('nan')):9.1f}  "
            f"{c.get('splitting', '')} / {c.get('midpoint', '')}"
        )
    # broadening sensitivity of the theory E_F peak
    sens = {}
    for lab, args in (
        ("QMC #2", load_qmc(2)),
        ("IPT th1.06 eps10 (A_f+0.15A_c)", load_ipt("th1.06_xi10_eps10", 0.15)),
        ("IPT th1.06 eps6 (A_f+0.15A_c)", load_ipt("th1.06_xi10_eps6", 0.15)),
    ):
        sens[lab] = {sig: features(*theory_cut(*args, sigma=sig))["summary"]["ratio_max_median"] for sig in (0.5, 2.0, 4.0, 8.0)}
    print("broadening sensitivity (sigma_E meV -> EF/hump):", json.dumps(sens))
    # per-side summaries for experiments
    for k, r in res.items():
        if k.startswith("exp"):
            print(k, {i: (x["ratio_max"], x["hump_meV"]) for i, x in r["intervals"].items()})
    out = HERE / "results/spectra_features.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(features=res, broadening=sens), indent=1))
