"""One extraction per map with the frozen Task 1 detector and linker, stored in measured coordinates.

    uv run python task2/extract.py            # templates, feat_train, feat_val, big, dev -> data/task2/

Adapters to Task 1 (nothing in task1/ is edited):
* energy axis = bias, filling axis = NOMINAL gate/9.5. Detection is per column and linking only uses filling steps, so
  neither needs the calibration. nu_max is raised to 6, so that no measured column is lost to a wrong nominal map.
* base setting = (1.5 meV, 3 noise scales), one of the nine frozen settings. 1.5 meV is the smoothing of calib_match, here
  applied once, by the detector. Templates get Af + 0.15 Ac with T = 2.5 K, V_mod = 1.25 mV, sigma_E = 1 meV first, so both
  sides of a comparison carry the same final filter.
* linker "A&C" (the Task 1 rule for 0.1-spaced IPT) for both sides: the pseudo maps have the same spacing.
* peak reliability R = share of the nine settings with an accepted peak within 1.5 meV in the same column (exact mask R >= 7/9).
  Stable parent = Task 1 legacy_reliable.
* rejected maxima stay in the cache as ambiguous candidates. They can excuse a missing peak, never create evidence."""
import copy
import json
import os
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import dmft_ml  # noqa: E402  (before any data access)
import cascade_hunters as ch  # noqa: E402
import numpy as np  # noqa: E402
from cascade_hunters._pseudoexp import broaden  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task1"))
from catalogue_config import CFG  # noqa: E402
from extract_branches import extract_branches  # noqa: E402

DATA = dmft_ml.DATA_DIR / "task2"
SIM = dmft_ml.DATA_DIR / "sim"
BASE = (1.5, 3.0)
R_MIN = 7 / 9 - 1e-9
DV0 = 9.5
NU_GRID = np.round(np.arange(-4, 4.0001, 0.1), 3)
TCFG = copy.deepcopy(CFG)
TCFG["base"] = list(BASE)
TCFG["detection"]["nu_max"] = 6.0
UNITS = dict(E="meV", nu="carriers per moire cell", M="arbitrary")


def compact(b):
    """Bundle -> flat arrays sorted by (column, energy)."""
    P = b.peaks[BASE].sort_values(["j", "E"]).reset_index(drop=True)
    E, j, n = P.E.values.astype(float), P.j.values.astype(int), len(b.nu)
    R = np.zeros(len(P))
    for q in b.peaks:
        Q = b.peaks[q]
        Q = Q[Q.credible]
        qj, qe = Q.j.values, Q.E.values
        for c in np.unique(j):
            k = np.flatnonzero(j == c)
            e = qe[qj == c]
            if len(e):
                R[k] += np.abs(E[k][:, None] - e[None]).min(1) <= TCFG["match_meV"]
    R /= len(b.peaks)
    ptp = P.floor.values / TCFG["detection"]["prom_rel"]
    thr = np.full(n, 0.02)
    thr[j] = np.maximum(TCFG["detection"]["prom_sigma"] * P.noise.values / ptp, 0.02)
    stable = set(b.branches.br[b.branches.legacy_reliable])
    br = P.br.values.astype(int)
    return dict(nu=b.nu, j=j, E=E, se=(P.fwhm / 2.355 / np.maximum(P.snr, 1.0)).values.astype(float),
                prom=(P.prom.values / ptp).astype(float), cred=P.credible.values.astype(bool), why=P.reject.values.astype(str),
                R=R, br=br, stable=np.array([t in stable for t in br], bool), thr=thr)


def extract_obs(didv, bias, gate, sid="obs"):
    didv, bias, gate = (np.asarray(a, float) for a in (didv, bias, gate))
    b = extract_branches(dict(source_id=sid, modality="stm", E_meV=bias, nu=gate / DV0, M=np.clip(didv, 0, None), gate=gate, bias_sign="E = e*V_sample",
                              units=UNITS, method="A&C", orientation_checked=True), TCFG)
    return compact(b) | dict(gate=b.nu * DV0, n_col=len(gate))


def extract_template(name):
    th = ch.load_theory(name)
    k = np.abs(th.w) <= 90
    L = broaden(th.Af + 0.15 * th.Ac, th.w, 2.5, 1.25, 1.0)[:, k].T
    b = extract_branches(dict(source_id=name, modality="ipt", E_meV=th.w[k], nu=th.nu, M=L, bias_sign="E < 0 occupied", units=UNITS,
                              method="A&C", orientation_checked=True), TCFG)
    return compact(b) | dict(near=np.abs(NU_GRID[:, None] - th.nu[None]).argmin(1))


def load_set(name):
    """(ids, maps, truth). Truth is returned separately and only used for supervision and scoring."""
    if name == "dev":
        ids = ch.pseudo_ids("dev")
        ans = ch.dev_answers()
        pe = {i: ch.load_pseudo(i, "dev") for i in ids}
        return ids, {i: tuple(pe[i][k] for k in ("didv", "bias", "gate")) for i in ids}, {i: dict(ans[i], id=i) for i in ids}
    Z = np.load(SIM / name / "maps.npz")
    T = json.loads((SIM / name / "truth.json").read_text())
    return [t["id"] for t in T], {t["id"]: tuple(Z[f"{t['id']}_{k}"] for k in ("didv", "bias", "gate")) for t in T}, {t["id"]: t for t in T}


def _obs(a):
    i, m = a
    try:
        return i, extract_obs(*m, sid=i)
    except Exception as e:  # counted as a failure, gets the prior prediction
        return i, dict(error=repr(e))


def main(sets):
    DATA.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(7) as pool:
        f = DATA / "templates.pkl"
        if not f.exists():
            idx = ch.theory_index()
            f.write_bytes(pickle.dumps(dict(index=idx, feats=pool.map(extract_template, [r["name"] for r in idx]))))
            print("templates done", flush=True)
        for s in sets:
            f = DATA / f"feats_{s}.pkl"
            if f.exists():
                continue
            t = time.time()
            ids, maps, _ = load_set(s)
            F = dict(pool.imap_unordered(_obs, list(maps.items()), chunksize=8))
            f.write_bytes(pickle.dumps({i: F[i] for i in ids}))
            print(s, len(F), "failures", sum("error" in v for v in F.values()), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["feat_train", "feat_val", "big", "dev"])
