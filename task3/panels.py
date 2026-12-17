"""Loader of the four measured maps used in task 3."""

import numpy as np

import dmft_ml  # noqa: F401  (first: points cascade_hunters at the dataset)
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu


def load_panel(ds, panel):
    """(didv, bias, gate) of a measured panel, |nu| <= 4, gate axis = 9.5 x nominal filling (the matcher's volts per filling);
    the matcher then fits offset, lever arm, non-linearity, bias offset and tilt."""
    e = ch.load_experiment(ds, panel)
    bias, gate, didv = e["bias"].astype(float), e["gate"].astype(float), e["didv"].astype(float)
    if np.median(didv) < 0:
        didv = -didv
    nu = gate_to_nu(gate, e["panel_meta"])
    k = np.abs(nu) <= 4.0
    return didv[:, k], bias, 9.5 * nu[k]
