"""All analysis conventions in one place. Saved as config.json next to every result."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "scratch" / "task1_v2"      # the first run stays untouched in scratch/task1


@dataclass(frozen=True)
class Config:
    # shared with the organisers' starter
    smooth_meV: float = 1.0        # Gaussian sigma along energy only
    pin_tol_meV: float = 4.0       # pinned iff |E_peak| <= pin_tol (inclusive)
    jump_meV: float = 8.0          # jump iff |dE| > jump (strict)
    nu_max: float = 4.0            # nominal |nu| range analysed (calibration audit keeps all columns)
    # peak detection
    detect_meV: float = 60.0       # local maxima are listed up to here
    prom_sigma: float = 3.0        # credible iff prominence >= prom_sigma * noise ...
    prom_rel: float = 0.02         # ... and >= prom_rel * (range of the smoothed trace inside detect_meV)
    edge_sigma: float = 2.0        # maxima closer than this many smoothing sigmas to the data end are rejected
    # dominant cascade peak
    band_meV: float = 35.0         # search band
    switch_cost: float = 0.5       # cost of a full jump, see tracks.select
    cost_scale_meV: float = 8.0    # |dE| at which the cost saturates
    nu_unit: float = 0.1           # filling over which relative prominence accumulates to 1
    # off-zero branches
    branch_meV: float = 60.0
    remote_meV: float = 40.0       # branch samples beyond this are flagged as possible remote bands
    link_base_meV: float = 2.0     # branch link distance = min(jump, base + slope*dnu)
    link_slope: float = 80.0       # meV per filling
    exit_slope: float = 120.0      # meV per filling: link distance used only to see a track leave the search band
    cross_rel: float = 0.7         # a rival at least this prominent inside the link distance = unresolved crossing
    # support and events
    max_gap_nu: float = 0.15       # larger steps between neighbouring columns are missing support
    persist: int = 2               # samples required on both sides of a classified switch ...
    persist_nu: float = 0.05       # ... that must also span this much filling, so dense maps are not favoured
    neutral_nu: float = 0.10       # events within this of nu = 0 are neutrality crossings
    flat_nu: float = 0.5           # a switch target is called flat if its thread spans this much filling ...
    flat_slope: float = 5.0        # ... with |dE/dnu| below this (meV per filling)
    ambiguous_rel: float = 0.5     # runner-up with at least this relative prominence makes a column ambiguous
    # branch slopes: every point of a thread inside a fixed energy window, no trimming
    slope_lo_meV: float = 4.0
    slope_hi_meV: float = 20.0
    slope_min_n: int = 4
    slope_min_drop: float = 6.0    # meV of fitted change inside the window
    slope_min_snr: float = 3.0     # fitted change / rms residual
    slope_min_nu: float = 0.12     # span in filling, so a run of noisy neighbours on a dense map is not a branch
    slope_max_rms: float = 2.0     # meV; jitter beyond two bias steps is not a resolved line
    # comparison
    match_nu: float = 0.10         # one-to-one event matching tolerance

    def but(self, **k):
        return replace(self, **k)

    def dict(self):
        return asdict(self)
