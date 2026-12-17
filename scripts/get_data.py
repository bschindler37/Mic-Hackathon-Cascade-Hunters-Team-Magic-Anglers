"""Download the organisers' Cascade Hunters dataset (~300 MB) into data/cascade-hunters (not in git).

    uv run python scripts/get_data.py

Pinned to the dataset revision we used (2026-12-15, the pseudo-experiment sets that are scored). `import dmft_ml` then points
`cascade_hunters` at this copy.
"""

from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"
DEST = Path(__file__).resolve().parents[1] / "data" / "cascade-hunters"

if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    path = snapshot_download("omniscale-ai/cascade-hunters", repo_type="dataset", revision=REVISION, local_dir=DEST)
    print("dataset at", path)
