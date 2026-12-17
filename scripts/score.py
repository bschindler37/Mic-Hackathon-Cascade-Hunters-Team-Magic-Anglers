"""Score a dev submission CSV with the official scorer, using the local dataset copy.

uv run python scripts/score.py submission/task2_dev.csv
"""

import runpy
import sys

import dmft_ml  # noqa: F401  (sets CASCADE_HUNTERS_DATA)

sys.argv = ["cascade_hunters.score", *sys.argv[1:]]
runpy.run_module("cascade_hunters.score", run_name="__main__")
