"""Task 1, step 3: follow each sharp line across filling and separate cascade lines from persistent flat lines near E_F.

Builds on `ef_peak_tracking.py` (same preparation and sharp-peak detection, imported from there). The closest-peak-per-column
view of that script cannot tell two lines apart when both are near E_F (Choi 4a, Oh 1c: a cascade line that comes down and resets,
and a line that stays at about +2 meV over several integer intervals). Here every line is followed on its own.

1. Linking: a peak in column j continues to the closest peak in the next column (one missing column allowed) if the energy moved
   down by at most max(JUMP_MIN, SLOPE_MAX * dnu) or up by at most JUMP_MIN. Cascade lines only move down with increasing nu
   (theory and data), and a reset is a new line appearing above, so this stops a line from hopping across a reset.
   Greedy matching, smallest moves first, each peak used once.
2. Lines shorter than MIN_SPAN in nu are dropped. Lines are restricted to |E| <= E_WIN (the cascade region).
3. Classes:
   - "cascade": passes within TOL of E_F and spans >= CASCADE_ESPAN meV in energy (it comes from or goes to well away from E_F).
   - "flat": energy span <= FLAT_ESPAN meV over >= FLAT_NUSPAN in nu (longer than any theory window), anywhere within E_WIN.
   - "persistent": a cascade-class line whose stay at E_F is longer than MAX_WINDOW (1.0 in nu): longer than any pinned window in
     theory, so it is not counted as a window (Choi / Oh hole side).
   - "branch": spans >= CASCADE_ESPAN like a cascade line but never comes within TOL of E_F (e.g. Wong 3a below E_F).
   - "other": everything else (short pieces, flat-band edges far from E_F, ...).
   Hysteresis: peaks are detected down to PROM_LOW (2 x noise) so a line can follow a fading cascade line, but a line is only kept
   if it has >= 3 peaks above PROM_HIGH (4 x noise). Gaps up to MAX_GAP in nu are bridged.
   Split peaks (two maxima closer than MERGE_E in one column) are merged before linking.
4. Per cascade line: E_F window along the line = longest run of its points with |E| <= TOL (enter, exit, width), its energy at the
   start and end, and the integer interval of the window centre.

Run:  uv run python task1/line_tracking.py
Out:  task1/figures/line_tracking.png (experiments + two references), line_tracking_theory.png (theory only), table on stdout, data/task1/line_tracking.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ef_peak_tracking as T

FIGS = HERE / "figures"
CACHE = T.CACHE

SLOPE_MAX = 150.0  # meV per unit nu: steepest line we still follow column to column (drops near the resets are steep)
MAX_GAP = 0.06  # nu: a line may skip missing / too weak columns over this range (at least one column)
PROM_HIGH = T.PROM  # a line needs >= 3 peaks this prominent (in noise units) to be kept ...
PROM_LOW = 2.0  # ... but may continue through weaker, fading peaks down to this (hysteresis)
JUMP_MIN = 1.5  # meV: always allow this much movement between neighbouring columns (energy grid, noise)
MIN_SPAN = 0.08  # nu: drop shorter lines
E_WIN = 25.0  # meV: only lines in the cascade region
TOL = T.TOL  # meV: "at E_F" (3 meV, as before)
CASCADE_ESPAN = 8.0  # meV
FLAT_ESPAN = 5.0  # meV
FLAT_NUSPAN = 1.0  # nu
MERGE_E = 1.5  # meV: two sharp peaks closer than this in one column are one split peak (keep the more prominent)
MAX_WINDOW = 1.0  # nu: a stay at E_F longer than this (longer than any theory window) is "persistent", not a pinned window


def merge_split(pk):
    """Within each column keep only the most prominent of peaks closer than MERGE_E (one line split by noise/smoothing)."""
    out = []
    for n in np.unique(pk[:, 0]):
        c = pk[pk[:, 0] == n]
        c = c[np.argsort(-c[:, 2])]
        keep = []
        for row in c:
            if all(abs(row[1] - k[1]) >= MERGE_E for k in keep):
                keep.append(row)
        out.extend(keep)
    return np.array(out).reshape(-1, 3)


def link(pk, nu):
    """Greedy column-to-column linking of sharp peaks into lines. Returns a list of (n, 3) arrays (nu, E, prominence), sorted in nu."""
    cols = [pk[pk[:, 0] == n, 1] for n in nu]
    prom = [pk[pk[:, 0] == n, 2] for n in nu]
    dnu = np.median(np.diff(nu))
    lim = max(JUMP_MIN, SLOPE_MAX * dnu)
    nstep = max(2, int(round(MAX_GAP / dnu)) + 1)
    owner = [np.full(len(c), -1) for c in cols]
    lines = []
    for j in range(len(nu)):
        for i in range(len(cols[j])):  # start new lines for unlinked peaks
            if owner[j][i] < 0:
                owner[j][i] = len(lines)
                lines.append([(nu[j], cols[j][i], prom[j][i])])
        for step in range(1, nstep + 1):  # next column, then skip missing / weak columns for lines that did not continue
            k = j + step
            if k >= len(nu):
                break
            free_k = owner[k] < 0
            cand = []
            for i, e in enumerate(cols[j]):
                ln = owner[j][i]
                if lines[ln][-1][0] != nu[j]:  # line already continued
                    continue
                for m, e2 in enumerate(cols[k]):
                    # lines move down with increasing nu (theory and data); upward only by noise: no hopping across a reset
                    if free_k[m] and -lim * step <= e2 - e <= JUMP_MIN * step:
                        cand.append((abs(e2 - e), i, m))
            used_i, used_m = set(), set()
            for d, i, m in sorted(cand):
                if i in used_i or m in used_m:
                    continue
                used_i.add(i)
                used_m.add(m)
                ln = owner[j][i]
                owner[k][m] = ln
                lines[ln].append((nu[k], cols[k][m], prom[k][m]))
    out = []
    for ln in lines:
        a = np.array(ln)
        a = a[np.abs(a[:, 1]) <= E_WIN]
        if len(a) >= 3 and a[-1, 0] - a[0, 0] >= MIN_SPAN and (a[:, 2] >= PROM_HIGH).sum() >= 3:
            out.append(a)
    return out


def drop_duplicates(lines, overlap=0.7, de=3.0):
    """Two lines that share >= `overlap` of the shorter one's nu range and stay within `de` meV there follow the same feature:
    keep the longer one."""
    lines = sorted(lines, key=lambda a: -(a[-1, 0] - a[0, 0]))
    keep = []
    for a in lines:
        dup = False
        for b in keep:
            lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
            if hi <= lo or (hi - lo) < overlap * (a[-1, 0] - a[0, 0]):
                continue
            m = (a[:, 0] >= lo) & (a[:, 0] <= hi)
            eb = np.interp(a[m, 0], b[:, 0], b[:, 1])
            if np.median(np.abs(a[m, 1] - eb)) <= de:
                dup = True
                break
        if not dup:
            keep.append(a)
    return keep


def classify(a):
    E = a[:, 1]
    espan = E.max() - E.min()
    nuspan = a[-1, 0] - a[0, 0]
    near = np.abs(E) <= TOL
    if near.any() and espan >= CASCADE_ESPAN:
        return "cascade"
    if espan <= FLAT_ESPAN and nuspan >= FLAT_NUSPAN:
        return "flat"
    if espan >= CASCADE_ESPAN:
        return "branch"  # dispersing like a cascade line, but never within TOL of E_F
    return "other"


def ef_window(a):
    near = np.abs(a[:, 1]) <= TOL
    best, i = None, 0
    while i < len(near):
        if near[i]:
            j = i
            while j + 1 < len(near) and near[j + 1]:
                j += 1
            if best is None or a[j, 0] - a[i, 0] > best[1] - best[0]:
                best = (float(a[i, 0]), float(a[j, 0]))
            i = j + 1
        else:
            i += 1
    return best


def analyse(view):
    E, nu, Mn, hp = T.prepare(*view)
    old, T.PROM = T.PROM, PROM_LOW  # detect down to the low threshold; link() keeps lines with enough strong peaks
    pk, _ = T.detect(E, nu, hp)
    T.PROM = old
    lines = drop_duplicates(link(merge_split(pk), nu))
    res = []
    for a in lines:
        c = classify(a)
        ent = dict(
            cls=c,
            nu0=float(a[0, 0]),
            nu1=float(a[-1, 0]),
            E0=float(a[0, 1]),
            E1=float(a[-1, 1]),
            Emin=float(a[:, 1].min()),
            Emax=float(a[:, 1].max()),
            Emean=float(a[:, 1].mean()),
            pts=a.tolist(),
        )
        if c == "cascade":
            w = ef_window(a)
            ent.update(win=w, width=w[1] - w[0], centre=0.5 * (w[0] + w[1]))
            if w[1] - w[0] > MAX_WINDOW:
                ent["cls"] = "persistent"  # stays at E_F longer than any theory window
        res.append(ent)
    return E, nu, Mn, hp, res


def run(sources, fname, jname):
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    n = len(sources)
    fig, axs_all = plt.subplots(3, n, figsize=(3.3 * n, 11), layout="constrained", sharey=True, sharex="col")
    axs = axs_all[1:]  # rows 1-2: the extracted lines; row 0: the original map
    for c, (lab, load, kind) in enumerate(sources):
        E, nu, Mn, hp, res = analyse(load())
        out[lab] = res
        casc = sorted([r for r in res if r["cls"] == "cascade"], key=lambda r: r["centre"])
        flat = [r for r in res if r["cls"] == "flat"]
        pers = sorted([r for r in res if r["cls"] == "persistent"], key=lambda r: r["centre"])
        nbr = sum(r["cls"] == "branch" for r in res)
        print(
            f"\n== {lab}: {len(res)} lines, {len(casc)} cascade, {len(pers)} persistent at E_F, {nbr} branch (not at E_F), {len(flat)} flat"
        )
        for r in casc:
            print(
                f"   cascade  nu {r['nu0']:+.2f}..{r['nu1']:+.2f}  E {r['E0']:+6.1f} -> {r['E1']:+6.1f} meV"
                f"   E_F window {r['win'][0]:+.2f}..{r['win'][1]:+.2f}  width {r['width']:.2f}"
            )
        for r in pers:
            a = np.array(r["pts"])
            m = (a[:, 0] >= r["win"][0]) & (a[:, 0] <= r["win"][1])
            print(
                f"   PERSIST  nu {r['nu0']:+.2f}..{r['nu1']:+.2f}  at E_F over {r['win'][0]:+.2f}..{r['win'][1]:+.2f} ({r['width']:.2f})"
                f"  mean E there {a[m, 1].mean():+.1f} meV"
            )
        for r in sorted(flat, key=lambda r: r["nu0"]):
            print(
                f"   flat     nu {r['nu0']:+.2f}..{r['nu1']:+.2f}  E mean {r['Emean']:+5.1f} meV (range {r['Emin']:+.1f}..{r['Emax']:+.1f})"
            )
        # figure: top = high-passed map with classified lines, bottom = cascade lines only with their E_F windows
        sel = np.abs(E) <= E_WIN + 5
        ax = axs_all[0, c]
        Mo = Mn[sel]
        ax.pcolormesh(
            nu, E[sel], Mo, shading="auto", cmap="magma", vmin=np.percentile(Mo, 2), vmax=np.percentile(Mo, 99.5), rasterized=True
        )
        ax.axhline(0, color="c", lw=0.5)
        ax.set_title(lab, fontsize=9)
        for row in (0, 1):
            ax = axs[row, c]
            ax.pcolormesh(nu, E[sel], hp[sel], shading="auto", cmap="Greys", vmin=0, vmax=2 * np.percentile(hp, 99.5), rasterized=True)
            ax.axhspan(-TOL, TOL, color="C0", alpha=0.12, lw=0)
            ax.axhline(0, color="c", lw=0.5)
        for r in res:
            a = np.array(r["pts"])
            if r["cls"] == "other":
                axs[0, c].plot(a[:, 0], a[:, 1], "-", color="0.6", lw=0.6)
            elif r["cls"] == "flat":
                axs[0, c].plot(a[:, 0], a[:, 1], "-", color="C0", lw=1.6)
            elif r["cls"] == "branch":
                axs[0, c].plot(a[:, 0], a[:, 1], "-", color="C4", lw=1.2)
                axs[1, c].plot(a[:, 0], a[:, 1], "-", color="C4", lw=0.8, alpha=0.6)
            elif r["cls"] == "persistent":
                axs[0, c].plot(a[:, 0], a[:, 1], "-", color="C2", lw=1.8)
                axs[1, c].plot(a[:, 0], a[:, 1], "-", color="C2", lw=1.0, alpha=0.6)
        for i, r in enumerate(casc):
            a = np.array(r["pts"])
            col = plt.cm.tab10(i % 10)
            axs[0, c].plot(a[:, 0], a[:, 1], "-", color="C3", lw=1.2)
            axs[1, c].plot(a[:, 0], a[:, 1], "-", color=col, lw=1.4)
            axs[1, c].axvspan(*r["win"], color=col, alpha=0.2, lw=0)
        axs[1, c].set_xlabel("ν (paper calibration)")
    axs_all[0, 0].set_ylabel("E (meV)\noriginal map (column-normalised)")
    axs[0, 0].set_ylabel("E (meV)\ncascade (red), persistent at E_F (green),\nbranch not at E_F (purple), flat (blue), other (grey)")
    axs[1, 0].set_ylabel("E (meV)\ncascade lines (colours), shaded: E_F window;\npersistent faint green, branches faint purple")
    axs[0, 0].set_ylim(-E_WIN - 5, E_WIN + 5)
    fig.savefig(FIGS / fname, dpi=130)
    (CACHE / jname).write_text(json.dumps(out))
    print(f"\nfigure: {FIGS / fname}")


def main():
    run(T.SOURCES, "line_tracking.png", "line_tracking.json")
    run(T.THEORY, "line_tracking_theory.png", "line_tracking_theory.json")


if __name__ == "__main__":
    main()
