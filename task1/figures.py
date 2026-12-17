"""Figures 1 and 2 of the report (task 1), written to task1/figures/ as png and pdf.

    uv run python task1/figures.py

Figure 1  the seven kinds of features on one simulated dev map (pe_0741), drawn by `make_figures.py` and redrawn flat:
          `fig1_features_wide` (7.0 x 2.1 in) and `fig1_features_narrow` (5.1 x 1.8 in).
          Needs the template cache data/task2/templates.pkl (built on first use, about 30 s).
Figure 2  `fig2_compare` (7.0 x 2.6 in), drawn by `fig2.py`: CT-QMC and Wong 3a maps, speed of the drop, jump fillings.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figures"
PID = "pe_0741"  # simulated dev map of Figure 1 (hard, miscalibrated: theta 1.02, eps 7, w0/w1 0.8)


def figure1():
    sys.path.insert(0, str(HERE))
    import make_figures as F
    import matplotlib.figure as mf

    FIGS.mkdir(exist_ok=True)
    save = mf.Figure.savefig

    def flat(fig, name, size, names, fs):
        ax = fig.axes[0]
        fig.set_size_inches(*size)
        ax.set(
            ylim=(-42, 42), yticks=(-40, -20, 0, 20, 40), xlabel="filling $\\nu$ (after correcting the gate axis)", ylabel="energy (meV)"
        )
        ax.xaxis.labelpad = ax.yaxis.labelpad = 1
        h = ax.get_legend().legend_handles
        ax.legend(
            h,
            names,
            loc="lower center",
            bbox_to_anchor=(0.48, 1.0),
            ncol=7,
            fontsize=fs,
            columnspacing=0.9,
            handletextpad=0.35,
            handlelength=1.3,
            borderaxespad=0.1,
        )
        for ext in ("png", "pdf"):
            save(fig, FIGS / f"{name}.{ext}", dpi=300)

    def both(fig):
        long = ["line", "zero-bias band (±4 meV)", "line enters band", "line crosses ±6 meV", "pinned window", "jump", "splitting"]
        short = ["line", "±4 meV band", "enters band", "crosses ±6 meV", "pinned window", "jump", "splitting"]
        flat(fig, "fig1_features_wide", (7.0, 2.1), long, 6.5)
        ax = fig.axes[0]
        ax.tick_params(labelsize=7, length=2.5, pad=2)
        ax.xaxis.label.set_size(7), ax.yaxis.label.set_size(7)
        flat(fig, "fig1_features_narrow", (5.1, 1.8), short, 6)

    with tempfile.TemporaryDirectory() as tmp:
        F.PID, F.OUT = PID, Path(tmp)  # the other figures of make_figures go to a temporary folder

        def savefig(fig, name, **kw):
            save(fig, name, **kw)
            if Path(name).name == "features_task1.png":
                both(fig)

        mf.Figure.savefig = savefig
        try:
            F.main()
        finally:
            mf.Figure.savefig = save


def figure2():
    sys.path.insert(0, str(HERE))
    import fig2

    fig2.figure2()


if __name__ == "__main__":
    if "--only" in sys.argv:  # each module sets its own plot style: separate processes
        {"1": figure1, "2": figure2}[sys.argv[-1]]()
        sys.exit()
    for k in "12":
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--only", k], check=True)
