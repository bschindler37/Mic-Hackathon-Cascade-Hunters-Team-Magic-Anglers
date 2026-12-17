"""Peak detection only: every local maximum of the energy-smoothed trace, credible or not, with its numbers.

Physical reading: a local maximum in dI/dV (or A) is a band edge / van Hove / quasiparticle feature at that energy.
'prominence' is how far it rises above the higher of its two flanking valleys, so a small peak on a large sloping
background (remote bands, tip DOS) still counts, while a point on the slope does not."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

COLS = ["j", "nu", "E", "height", "prom", "fwhm", "noise", "floor", "snr", "credible", "reject"]


def smooth(M, dE, cfg):
    return gaussian_filter1d(M, max(cfg.smooth_meV / dE, 1e-3), axis=0)


def noise_scale(raw, sm, dE, cfg):
    """Point noise sigma from the robust spread of raw - smoothed, corrected for the part the filter keeps."""
    r = raw - sm
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    s = max(cfg.smooth_meV / dE, 1e-3)
    n = int(np.ceil(4 * s)); k = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2); k /= k.sum()
    return mad / np.sqrt(max(1 - 2 * k[n] + (k ** 2).sum(), 0.05))


def detect(s, cfg, shift=None):
    """Table of all maxima with |E| <= detect_meV. Found on the FULL trace, so the crop cannot create maxima.
    shift: optional energy offset per column (known dE0 + gamma*nu, or a +-1 meV stress test), subtracted from E."""
    Ms = smooth(s.M, s.dE, cfg)
    shift = np.zeros(len(s.nu)) if shift is None else np.broadcast_to(np.asarray(shift, float), s.nu.shape)
    rows = []
    for j in range(len(s.nu)):
        y = Ms[:, j]
        if not np.isfinite(y).all():
            continue                                           # masked column: no support
        sel = np.abs(s.E - shift[j]) <= cfg.detect_meV
        noise = noise_scale(s.M[sel, j], y[sel], s.dE, cfg)
        floor = cfg.prom_rel * np.ptp(y[sel])
        p, q = find_peaks(y, prominence=0)
        if not len(p):
            continue
        wid = peak_widths(y, p, rel_height=0.5, prominence_data=(q["prominences"], q["left_bases"], q["right_bases"]))[0]
        for i, prom, w in zip(p, q["prominences"], wid):
            if not sel[i]:
                continue
            # parabola through three points: sub-grid energy
            a, b, c = y[i - 1], y[i], y[i + 1]
            den = a - 2 * b + c
            e = s.E[i] + (0.5 * (a - c) / den if den < 0 else 0) * s.dE
            edge = min(e - s.E[0], s.E[-1] - e) < cfg.edge_sigma * cfg.smooth_meV
            why = "edge" if edge else "noise" if prom < cfg.prom_sigma * noise else "floor" if prom < floor else ""
            rows.append((j, s.nu[j], e - shift[j], b, prom, w * s.dE, noise, floor, prom / max(noise, 1e-300), why == "", why))
    return pd.DataFrame(rows, columns=COLS).astype({"credible": bool}), Ms
