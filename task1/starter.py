"""The organisers' definitions, called verbatim. Suspect results are kept on purpose."""
import numpy as np
from cascade_hunters import features as F


def starter(s):
    """s: Spectra already clipped to |nu| <= 4."""
    r = F.ridge(s.M, s.E)
    mask = F.pinned(s.M, s.E)
    win = [(float(a), float(b)) for a, b in F.windows(mask, s.nu)]
    res = [float(x) for x in F.resets(s.M, s.E, s.nu)]
    return dict(ridge=r, pinned=mask, windows=win, resets=res)


EXPECTED = {"wong_low": (76, 0, 7), "wong_high": (266, 0, 5), "wong_3a": (157, 1, 26), "oh_1c": (485, 5, 35),
            "choi_4a": (515, 3, 19), "ipt_01": (77, 8, 15), "qmc": (325, 8, 7)}   # brief: columns, windows, jumps


def check(key, s, st):
    got = (len(s.nu), len(st["windows"]), len(st["resets"]))
    return dict(key=key, columns=got[0], windows=got[1], jumps=got[2], expected=EXPECTED.get(key),
                outside_40meV=int((np.abs(st["ridge"]) > 40).sum()), ok=got == EXPECTED.get(key, got))
