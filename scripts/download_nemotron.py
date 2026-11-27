"""Download the NVIDIA Nemotron agentic indirect prompt injection dataset.

Anonymous download only: no token is read or sent. If the dataset turns out to
be gated the download fails and that is the answer we report.

Usage: uv run python scripts/download_nemotron.py data/raw/nemotron-ipi
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1"


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=out_dir,
        token=False,  # never send a stored token
    )
    for f in sorted(Path(path).rglob("*")):
        if f.is_file() and ".cache" not in f.parts:
            print(f"{f.relative_to(path)}\t{f.stat().st_size}")


if __name__ == "__main__":
    main()
