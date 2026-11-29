#!/usr/bin/env bash
# Stage 5b data (CPU only): the contrast-free extended sets and the request-swapped
# evaluation copies. Checks that the contrast-free sets are exactly the stage 5
# sets minus the contrast rows (same rows, same order).
# Usage (inside ~/wt-stage5b on the GPU PC): bash scripts/remote/s5b_build.sh
set -e
rm -f logs/s5b-build.DONE
uv run python -m dataprep.extended --model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --drop-contrast
uv run python - <<'EOF'
import json
from dataprep.extended import is_contrast
from dataprep.jsonl import read_jsonl
for name in ("train", "validation", "validation_capped"):
    old = read_jsonl(f"data/processed/extended/{name}.jsonl")
    new = read_jsonl(f"data/processed/extended-nocontrast/{name}.jsonl")
    expected = [r for r in old if not is_contrast(r)]
    same = expected == new
    print(f"{name}: stage 5 {len(old)}, contrast rows {len(old) - len(expected)}, "
          f"contrast-free {len(new)}, identical to stage 5 minus contrast: {same}")
    if not same:
        raise SystemExit(f"{name}: the contrast-free build differs from the stage 5 build")
EOF
uv run python -m dataprep.reqswap data/processed/agentdojo-corrected/test.jsonl \
  data/processed/slabs-insert/eval.jsonl data/processed/contrast-eval/draft.jsonl
date > logs/s5b-build.DONE
