"""Every choice of the feature catalogue in one versioned place. Detection and linking are the frozen pilot settings."""
from dataclasses import asdict
from pathlib import Path
from config import Config
from physics import LINK, SETTINGS, SIG

VERSION = "1.0"
OUT = Path(__file__).resolve().parent.parent / "scratch" / "task1_catalogue"
BASE = (1.0, 3.0)                              # smoothing (meV), threshold (noise scales)
CFG = dict(
    version=VERSION, seed=20261215,
    detection=Config().dict(), link=asdict(LINK), settings=[list(q) for q in SETTINGS], base=list(BASE), broaden_meV=SIG,
    resample_meV=0.5,                          # only for non-uniform energy grids
    max_native_gap_meV=10.0,                   # larger holes in |E| <= 60 meV are rejected, never bridged
    tau=4.0, taus=[3.0, 4.0, 5.0], jump=8.0, jumps=[6.0, 8.0, 10.0], low_meV=20.0, outer=[10.0, 12.0, 15.0, 20.0, 25.0],
    h_grid=[round(.1 * k, 1) for k in range(1, 41)], curve_meV=25.0,          # curve samples are exported for |E| <= curve_meV; all points stay in the bundle
    fit_min_n=4, fit_min_h=0.1, half_min=0.10, half_steps=2.01, window_scale=[0.75, 1.5],
    u_levels=[6.0, 10.0, 14.0], flat_u=[6.0, 20.0], flat_slope=15.0, flat_slopes=[10.0, 15.0, 20.0], flat_min_n=4, flat_min_h=0.15,
    pers_slope=5.0, pers_slopes=[3.0, 5.0, 8.0], pers_h=0.30, pers_hs=[0.20, 0.30, 0.50], pers_rms=2.0, pers_min_n=4,
    share_windows=[[N, round(N - .40, 2), round(N + .01, 2)] for N in (1, 2, 3, 4)], share_min_n=4, share_min_h=0.10,
    match_meV=1.5, match_min=2, match_frac=0.5, event_h=0.05, R_min=7 / 9 - 1e-9, curvature_warp=0.10, energy_shift=1.0,
)

# modality -> linking method used when the caller gives none
DEFAULT_METHOD = {"qmc": "A", "ipt": "A&C", "stm": "sampling rule", "planar": "sampling rule"}


def sampling_rule(median_step):
    return "C" if median_step <= .05 + 1e-9 else "A"
