"""Shared package of the submission (Cascade Hunters, Team Magic Anglers).

Importing it points ``cascade_hunters`` at the local dataset copy ``data/cascade-hunters`` (``scripts/get_data.py``)
unless CASCADE_HUNTERS_DATA is already set. Import ``dmft_ml`` before the first ``cascade_hunters`` data access.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
LOCAL_DATASET = DATA_DIR / "cascade-hunters"

if "CASCADE_HUNTERS_DATA" not in os.environ and (LOCAL_DATASET / "theory").is_dir():
    os.environ["CASCADE_HUNTERS_DATA"] = str(LOCAL_DATASET)
