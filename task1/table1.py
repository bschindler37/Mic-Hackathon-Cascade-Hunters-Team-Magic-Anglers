"""Table 1 of the report (task 1): the five features of the cascade in experiment, CT-QMC (no strain / strain) and IPT.

    uv run python task1/table1.py [--refresh]

Prints Table 1 and the numbers quoted in the text, writes task1/results/table1.json.
The scan over the 86 IPT cascades (about 10 min on 4 cores) is cached in data/task1/ipt_agreement.json; --refresh recomputes it.

Rows
1  lines within 3 meV: share of the branch points of the measured Wong 1c hole-side lines (high resolution) that have a
   branch of the other map within 3 meV, and the reverse (`physics.agreement`; nothing is fitted). Experiment = Wong high against
   Wong low resolution, theory = Wong high against the broadened CT-QMC runs / the best of all 86 broadened IPT cascades.
2  energy of the line at constant energy (`flat_line_strain.flat_energy`, mean of hole and electron side)
3  splitting of the two peaks at nu = 0 (`spectra_features.features`)
4  width of the pinned window |E| <= 4 meV (`pinned_windows`, `line_tracking`)
5  delay of the jumps after +1, +2, +3 (`compressibility`: maxima of dmu/dnu; CT-QMC: line at the Gamma point)
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import dmft_ml
import cascade_hunters as ch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compressibility as K
import data
import ef_peak_tracking as T
import flat_line_strain as FL
import line_tracking as LT
import physics as F
import pinned_windows as PW
import spectra_features as SF
from compare import broaden

from dmft_ml import placement as P

CACHE = dmft_ml.DATA_DIR / "task1" / "ipt_agreement.json"
RESULTS = HERE / "results"
STM = F.STM  # wong_high, wong_low, oh_1c, choi_4a
RUN = ["qmc1_b", "qmc_b", "qmc3_b", "qmc5_b", "qmc6_b"]
NPROC = 4


def pct(x):
    return None if x is None or not np.isfinite(x) else round(100 * float(x))


# ----------------------------------------------------------------------------------------------- row 1: agreement of branch energies
def analyse_ipt(name):
    """Branches of one IPT cascade, built like `physics.analyse("ipt_b")`: A_f + 0.1 A_c, |nu| <= 4, broadened like the 6 K measurement."""
    key = "ipt:" + name
    F.METHOD[key] = F.METHOD["ipt_b"]
    orig = F.load
    F.load = lambda k: broaden(data.load_ipt(name).clip(4.0), F.SIG) if k == key else orig(k)
    try:
        return F.analyse(key)
    finally:
        F.load = orig


def _init(stm):
    global _STM
    _STM = stm


def _ipt_job(name):
    m = analyse_ipt(name)
    return name, {
        f"{a}|{s}": F.agreement(_STM[a], m, s)["found"]
        for a in STM
        for s in ("hole", "electron")
        if not (a == "wong_high" and s == "electron")
    }


def _analyse(key):
    return key, F.analyse(key)


def agreement_runs(pool):
    M = dict(pool.map(_analyse, STM + RUN + ["ipt_b"]))
    A = {f"{a}|{b}|{s}": F.agreement(M[a], M[b], s)["found"]
         for a in STM for b in RUN + ["ipt_b"] for s in ("hole", "electron")
         if not (a == "wong_high" and s == "electron") and not (b == "qmc5_b" and s == "electron")}  # fmt: skip
    return M, A


def ipt_scan(M, refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    names = [r["name"] for r in ch.theory_index()]
    with Pool(NPROC, initializer=_init, initargs=({k: M[k] for k in STM},)) as pool:
        out = dict(pool.map(_ipt_job, names))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out))
    return out


# ----------------------------------------------------------------------------------------------- rows 2-5
def constant_energy(view):
    """Energy of the constant-energy line (mean of both sides); nan if one side has no maximum inside the search range."""
    e = FL.flat_energy(view)
    return float(0.5 * sum(e.values())) if all(np.isfinite(list(e.values()))) else float("nan")


def splitting():
    S = SF.sources()
    pick = {"Wong 1c": "exp Wong 1c (AA, 6 K)", "Wong 3a": "exp Wong 3a (AB, 6 K)", "Choi 4a": "exp Choi 4a (AB, 0.4 K)", "Oh 1c": "exp Oh 1c (AA, 0.25 K)",
            "CT-QMC #2": "QMC #2 THF 11.6 K symmetric", "CT-QMC #3": "QMC #3 THF 11.6 K strain 0.15%",
            "IPT th1.06 eps6": "IPT th1.06_eps6 (A_f+0.15A_c)", "IPT th1.06 eps10": "IPT th1.06_eps10 (A_f+0.15A_c)"}  # fmt: skip
    return {k: SF.features(*S[v])["cnp"]["splitting"] for k, v in pick.items()}


def pinned_widths():
    """Width (in nu) of the pinned window in each integer interval 1..3, tolerance 4 meV; theory on the electron side."""
    q = PW.qmc_all(4.0)
    out = {}
    for lab, f in (("CT-QMC #2", q["QMC2 11.6K"]), ("CT-QMC #3", q["QMC3 strain"])):
        out[lab] = [round(f[k]["width"], 3) for k in (1, 2, 3)]
    for lab, name in (("IPT eps 6", "th1.06_xi10_eps6"), ("IPT eps 10", "th1.06_xi10_eps10")):
        f, _ = PW.window_features(*PW.electron_side(*P.load_node_view(name)), 4.0)
        out[lab] = [round(f[k]["width"], 3) for k in (1, 2, 3)]
    return out


def measured_windows():
    """Pinned windows of the measured maps: widths of the lines that cross E_F (class 'cascade'), Wong 1c high resolution first."""
    out = {}
    for lab, load, kind in T.SOURCES:
        if kind != "exp":
            continue
        res = LT.analyse(load())[-1]
        out[lab] = [
            dict(window=[round(r["win"][0], 2), round(r["win"][1], 2)], width=round(r["width"], 2), cls=r["cls"])
            for r in res
            if r["cls"] in ("cascade", "persistent")
        ]
    return out


def delays():
    """Delay (filling of the maximum minus the integer) of the electron-side jumps."""
    import fig2

    ex = K.measured()
    out = {
        "measured": {l: {n: [round(abs(x) - n, 2), round(p, 1)] for n, (x, p) in K.maxima(y).items() if n > 0} for l, y in ex.items()}
    }  # [delay, prominence]
    th = K.theory()
    out["theory"] = {l: {n: round(x - n, 2) for n, (x, p) in K.maxima(y).items() if n > 0} for l, y in th.items() if l.startswith("IPT")}
    _, _, r, _ = fig2.gamma_line(ND_qmc4(), lambda n: 50 - 6.9 * (n + 4), lambda n: 78 - 6.9 * (n + 4), 1.0)
    out["ct_qmc_strain_jumps"] = [round(float(x), 2) for x in r if x > 0.5]
    w3a = {l: f for l, f, _ in T.SOURCES}["Wong 2020 Fig. 3a"]()
    _, _, rw, _ = fig2.band_edge(w3a, lambda n: 54 - 8.5 * n, lambda n: 82 - 8.5 * n)
    out["wong3a_jumps"] = [round(float(x), 2) for x in rw if x > 0.5]
    return out


def ND_qmc4():
    import new_data as ND

    return ND.qmc4_view("G")


def rng(v, nd=0):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return f"{min(v):.{nd}f}-{max(v):.{nd}f}" if v else "none"


def main(refresh=False):
    RESULTS.mkdir(exist_ok=True)
    with Pool(NPROC) as pool:
        M, A = agreement_runs(pool)
    shifts = {f"{d:+.2f}": F.agreement(M["wong_high"], M["qmc3_b"], shift=d)["found"] for d in (-0.1, -0.05, 0.05, 0.1)}
    scan = ipt_scan(M, refresh)
    ref = scan["th1.06_xi10_eps6"]
    check = {k: (round(ref[k], 6), round(A[f"{k.split('|')[0]}|ipt_b|{k.split('|')[1]}"], 6)) for k in ref}
    best_ipt = {k: max(v[k] for v in scan.values()) for k in ref}
    best_ipt_name = {k: max(scan, key=lambda n: scan[n][k]) for k in ref}
    row1 = {
        "exp": F.agreement(M["wong_high"], M["wong_low"])["found"],
        "qmc": A["wong_high|qmc_b|hole"], "qmc_strain": A["wong_high|qmc3_b|hole"],
        "ipt_best": best_ipt["wong_high|hole"], "ipt_best_name": best_ipt_name["wong_high|hole"],
        "ipt_ref_node": ref["wong_high|hole"], "ipt_ref_node_check_ipt_b": A["wong_high|ipt_b|hole"],
        "strain_shifted_by_0.1": shifts, "choi4a_vs_qmc1": A["choi_4a|qmc1_b|hole"], "oh1c_best_ipt_hole": best_ipt["oh_1c|hole"],
        "best_ipt_all": best_ipt, "best_ipt_name": best_ipt_name,
        "best_electron_ctqmc": max((v, k) for k, v in A.items() if k.endswith("electron") and "ipt" not in k),
        "best_electron_ipt": max((v, k) for k, v in best_ipt.items() if k.endswith("electron")),
        "ipt_ref_node_vs_ipt_b": check,
    }  # fmt: skip
    row1["all_runs"] = A

    views = {"CT-QMC #2": P.load_qmc_view(2), "CT-QMC #3": P.load_qmc_view(3)} | {l: v() for l, v, k in T.SOURCES if k == "exp"}
    row2 = {l: constant_energy(v) for l, v in views.items()}
    row3 = splitting()
    row4 = dict(theory=pinned_widths(), measured=measured_windows())
    row5 = delays()

    res = dict(row1=row1, row2=row2, row3=row3, row4=row4, row5=row5)
    (RESULTS / "table1.json").write_text(json.dumps(res, indent=1, default=lambda x: None if not np.isfinite(x) else float(x)))

    # ------------------------------------------------------------------------------------------- print
    exp2 = [v for l, v in row2.items() if "CT-QMC" not in l]
    mw = [w for w in row4["measured"]["Wong 2020 Fig. 1c high-res"] if w["cls"] == "cascade" and w["width"] >= 0.1]
    e5 = [d for l, v in row5["measured"].items() for n, (d, p) in v.items() if p >= K.WEAK]
    th = row4["theory"]
    ipt5 = [d for v in row5["theory"].values() for d in v.values()]
    q = row5["ct_qmc_strain_jumps"]
    cells = [
        ("Lines within 3 meV (Wong 1c, holes)", f"{pct(row1['exp'])} %", f"{pct(row1['qmc'])} %", f"{pct(row1['qmc_strain'])} %", f"<= {pct(row1['ipt_best'])} %"),
        ("Constant-energy line (meV)", rng(exp2, 1), "none" if np.isnan(row2["CT-QMC #2"]) else f"{row2['CT-QMC #2']:.0f}", f"{row2['CT-QMC #3']:.0f}", "unclear"),
        ("Splitting at nu = 0 (meV)", rng([row3[k] for k in ("Choi 4a", "Oh 1c")], 1), f"{row3['CT-QMC #2']:.1f}", f"{row3['CT-QMC #3']:.1f}",
         f"{row3['IPT th1.06 eps6']:.1f} ({row3['IPT th1.06 eps10']:.1f} at eps = 10)"),
        ("Pinned window (width in nu)", ", ".join(f"{w['width']:.2f}" for w in mw), f"{np.nanmean(th['CT-QMC #2']):.2f} ({rng(th['CT-QMC #2'], 2)} per interval)",
         rng(th["CT-QMC #3"][:2], 2), f"{np.mean(th['IPT eps 6']):.2f} ({rng(th['IPT eps 6'], 2)} per interval)"),
        ("Jump delay, electrons (nu)", rng(e5, 1), "-", rng([x - n for x, n in zip(q, (1, 2, 3))], 1), rng(ipt5, 1)),
    ]  # fmt: skip
    print("\n| Feature | Exp. | CT-QMC | CT-QMC, strain | IPT |\n|---|---|---|---|---|")
    for c in cells:
        print("| " + " | ".join(c) + " |")
    print("\nNumbers quoted in the text")
    print(f"  CT-QMC strain, filling axis shifted: {{{', '.join(f'{k}: {pct(v)} %' for k, v in shifts.items())}}}")
    print(f"  Choi 4a vs CT-QMC #1: {pct(row1['choi4a_vs_qmc1'])} %")
    print(
        f"  best electron side: CT-QMC {pct(row1['best_electron_ctqmc'][0])} % ({row1['best_electron_ctqmc'][1]}), IPT {pct(row1['best_electron_ipt'][0])} % ({row1['best_electron_ipt'][1]})"
    )
    print(f"  best IPT per map and side (%): { {k: pct(v) for k, v in best_ipt.items()} }")
    print(f"  Wong 3a jumps at nu = {row5['wong3a_jumps']} (delay {[round(x - n, 2) for x, n in zip(row5['wong3a_jumps'], (1, 2, 3))]})")
    print(f"  CT-QMC strain, Gamma line jumps at nu = {q}")
    print(f"  IPT reference node vs ipt_b (must agree): {row1['ipt_ref_node']:.4f} / {row1['ipt_ref_node_check_ipt_b']:.4f}")
    print(f"  measured windows (high-res Wong 1c): {mw}")
    print(f"  jump delay, IPT: {row5['theory']}; measured [delay, prominence]: {row5['measured']}")
    print(f"  best IPT agreement, exact (%): { {k: round(100 * v, 1) for k, v in best_ipt.items()} }")
    print("results in", RESULTS / "table1.json")


if __name__ == "__main__":
    main("--refresh" in sys.argv)
