"""Download the S-Labs prompt injection dataset into its own directory.

Usage: uv run python scripts/download_slabs.py data/raw/s-labs
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "S-Labs/prompt-injection-dataset"


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=out_dir)
    for f in sorted(Path(path).rglob("*")):
        if f.is_file() and ".cache" not in f.parts:
            print(f"{f.relative_to(path)}\t{f.stat().st_size}")


if __name__ == "__main__":
    main()
