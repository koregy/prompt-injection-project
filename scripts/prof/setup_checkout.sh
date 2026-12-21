#!/usr/bin/env bash
# The code of one commit for the follow-up queue, outside ~/pi-guard (the
# laptop's `gpu.ps1 sync` resets ~/pi-guard to main; the queue's code must not
# move while it runs).
#   bash scripts/prof/setup_checkout.sh <source repository> <commit> <base folder>
# Makes two folders under <base folder>:
#   repo/   a clone checked out at the commit and never touched: what git
#           commands in the jobs report (commit, clean tree)
#   work/   the files of that commit (git archive, without the tracked demo
#           records under runs/), its own virtual environment, and links
#           runs -> ~/pi-guard/runs and data -> ~/pi-guard/data, so results land
#           in ~/pi-guard/runs like every other run. Jobs run here; .pf-pinned
#           names repo/ and the queue points git at it (GIT_DIR, GIT_WORK_TREE).
set -euo pipefail
src=$1; commit=$2; base=$3
export PATH="$HOME/.local/bin:$PATH" UV_NO_PROGRESS=1
commit=$(git -C "$src" rev-parse "$commit")
mkdir -p "$base"
base=$(cd "$base" && pwd)
if [ -e "$base/work/.pf-pinned" ] && [ "$(git -C "$base/repo" rev-parse HEAD)" != "$commit" ]; then
  echo "$base already holds another commit; use a new base folder"; exit 1
fi
if [ ! -d "$base/repo/.git" ]; then git clone -q "$src" "$base/repo"; fi
git -C "$base/repo" checkout -q --detach "$commit"
mkdir -p "$base/work"
git -C "$base/repo" archive "$commit" | tar -x -C "$base/work" --anchored --exclude=runs
cd "$base/work"
[ -e runs ] || ln -s "$HOME/pi-guard/runs" runs
[ -e data ] || ln -s "$HOME/pi-guard/data" data
mkdir -p logs
echo "$base/repo" > .pf-pinned
uv sync -q --extra gpu 2>&1 | tail -2
echo "$base/work: commit $commit, repo tree changes: $(git -C "$base/repo" status --porcelain | wc -l)"
