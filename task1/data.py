"""Load and audit the maps. Every map is returned as Spectra with M.shape == (len(E), len(nu)), both axes ascending."""
from dataclasses import dataclass, field
import dmft_ml  # first: points cascade_hunters at the shared dataset
import numpy as np
import cascade_hunters as ch

EXPERIMENTS = {                                  # key -> (dataset, panel)
    "wong_low": ("wong2020", "fig1c_low_res"), "wong_high": ("wong2020", "fig1c_high_res"),
    "oh_1c": ("oh2021", "fig1c"), "choi_4a": ("choi2021natphys", "fig4a"), "wong_3a": ("wong2020", "fig3a"),
    "oh_1d": ("oh2021", "fig1d"),                # limited range, cross-check only
}
IPT_REF = "th1.06_xi10_eps6"
LABEL = {
    "wong_low": "Wong 2020 1c low (AA, 1.06°, 6 K)", "wong_high": "Wong 2020 1c high (AA, 1.06°, 6 K)",
    "oh_1c": "Oh 2021 1c (AA, 1.13°, 0.25 K)", "choi_4a": "Choi 2021 4a (AB, 1.06°, 0.4 K)",
    "wong_3a": "Wong 2020 3a (AB, 1.05°, 6 K)", "oh_1d": "Oh 2021 1d (AA, 1.13°, 0.2 K)",
    "qmc": "CT-QMC #2 (total A, 11.6 K)", "ipt_01": "IPT 1.06°/ε6 (A_f+0.1A_c)", "ipt_tot": "IPT 1.06°/ε6 (A_f+A_c)",
}


@dataclass
class Spectra:
    key: str
    kind: str                # 'stm' | 'ipt' | 'qmc' | 'pseudo' | 'toy'
    E: np.ndarray            # meV
    nu: np.ndarray
    M: np.ndarray            # raw, as supplied (NaN = masked)
    col: np.ndarray          # original column index in the source file
    gate: np.ndarray = None  # V (experiments)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.E, self.nu, self.M = (np.asarray(x, float) for x in (self.E, self.nu, self.M))
        assert self.M.shape == (len(self.E), len(self.nu)), (self.key, self.M.shape)
        assert np.all(np.diff(self.E) > 0) and np.all(np.diff(self.nu) > 0), f"{self.key}: axes must ascend"
        assert np.ptp(np.diff(self.E)) < 1e-3 * np.diff(self.E).mean(), f"{self.key}: non-uniform energy grid"
        self.M = np.where(np.isfinite(self.M), self.M, np.nan)

    @property
    def dE(self):
        return (self.E[-1] - self.E[0]) / (len(self.E) - 1)

    def take(self, k):
        return Spectra(self.key, self.kind, self.E, self.nu[k], self.M[:, k], self.col[k],
                       None if self.gate is None else self.gate[k], self.meta)

    def clip(self, nu_max):
        return self.take(np.abs(self.nu) <= nu_max + 0.002)   # the last QMC filling is 4.0005


def calib_of(panel_meta):
    """Both published endpoints, or an error: never fall back to Vg/9.5."""
    c = panel_meta.get("gate_to_filling") or {}
    if not {"V_g_nu_minus4", "V_g_nu_plus4"} <= set(c):
        raise ValueError("panel has no published nu = -4/+4 gate endpoints")
    return float(c["V_g_nu_minus4"]), float(c["V_g_nu_plus4"])


def load_experiment(key):
    e = ch.load_experiment(*EXPERIMENTS[key])
    pm = e["panel_meta"]
    vm, vp = calib_of(pm)
    nu = ch.io.gate_to_nu(e["gate"], pm)
    assert np.allclose(nu, 8 * (e["gate"] - vm) / (vp - vm) - 4)
    meta = dict(dataset=EXPERIMENTS[key][0], panel=EXPERIMENTS[key][1], vm=vm, vp=vp, doi=e["meta"]["doi"],
                data_doi=e["meta"]["data_doi"], site=pm.get("site"), T_K=pm.get("temperature_K"),
                theta=pm.get("twist_angle_deg"), strain_pct=pm.get("heterostrain_percent"), setpoint=pm.get("setpoint"),
                lockin=pm.get("lockin"), units=pm.get("units", {}).get("didv"), gate_to_filling=pm["gate_to_filling"])
    return Spectra(key, "stm", e["bias"], nu, e["didv"], np.arange(len(nu)), e["gate"].astype(float), meta)


def load_ipt(name=IPT_REF, r_c=0.1, key=None):
    t = ch.load_theory(name, mirror=True)
    meta = dict(name=name, r_c=r_c, T_K=t.meta["T"], strain_pct=0, mirrored="nu < 0 is A(w,-nu) = A(-w,nu), not computed",
                projection=f"A_f + {r_c} A_c", units="1/meV")
    return Spectra(key or name, "ipt", t.w, t.nu, (t.Af + r_c * t.Ac).T, np.arange(len(t.nu)), None, meta)


def load_qmc():
    """CT-QMC cascade #2. Whole spectra are reordered together with their occupation; energies likewise."""
    d = np.loadtxt(dmft_ml.LOCAL_DATASET / "theory/qmc/cascade_plot_2/aw_tot.dat")
    occ = d[:, 0]
    start = np.r_[0, np.flatnonzero(np.diff(occ) != 0) + 1, len(occ)]
    fill, spec = [], []
    E0 = np.sort(d[start[0]:start[1], 1])
    for a, b in zip(start[:-1], start[1:]):
        o = np.argsort(d[a:b, 1])
        assert np.array_equal(d[a:b, 1][o], E0)
        fill.append(occ[a]); spec.append(d[a:b, 2][o])
    fill = np.array(fill)
    o = np.argsort(fill)
    assert len(np.unique(fill)) == len(fill) == 325 and len(E0) == 1001
    meta = dict(T_K=11.6, strain_pct=0, projection="total local A", units="as supplied", mirrored="no",
                file_order_reversals=int((np.diff(fill) < 0).sum()), note="THF parameters not stated; not assumed equal to the IPT grid")
    return Spectra("qmc", "qmc", E0, fill[o] - 12, np.array(spec)[o].T, o, None, meta)


def load(key):
    if key in EXPERIMENTS:
        return load_experiment(key)
    if key == "qmc":
        return load_qmc()
    if key == "ipt_01":
        return load_ipt(r_c=0.1, key=key)
    if key == "ipt_tot":
        return load_ipt(r_c=1.0, key=key)
    return load_ipt(key)


def audit(s):
    """One row of facts about a loaded map."""
    d = np.diff(s.nu)
    return dict(key=s.key, kind=s.kind, n_E=len(s.E), n_nu=len(s.nu), E_min=s.E[0], E_max=s.E[-1], dE=s.dE, nu_min=s.nu[0],
                nu_max=s.nu[-1], dnu_median=np.median(d), dnu_max=d.max(), n_gaps_gt_0p15=int((d > 0.1501).sum()),
                n_nonfinite=int(np.isnan(s.M).sum()), min=np.nanmin(s.M), max=np.nanmax(s.M), units=s.meta.get("units"),
                T_K=s.meta.get("T_K"), site_or_projection=s.meta.get("site") or s.meta.get("projection"),
                strain_pct=s.meta.get("strain_pct"), theta=s.meta.get("theta"))
