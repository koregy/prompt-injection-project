#!/usr/bin/env bash
# A checkout of one commit for the follow-up queue, outside ~/pi-guard (the
# laptop's `gpu.ps1 sync` resets ~/pi-guard to main; the queue's code must not
# move while it runs). runs/ and data/ are links to ~/pi-guard's, so results
# land in ~/pi-guard/runs like every other run. The tracked demo records under
# runs/ are left out of the checkout (sparse) so that the link can stand there.
#   bash scripts/prof/setup_checkout.sh <source repository> <commit> <destination>
set -euo pipefail
src=$1; commit=$2; dest=$3
export PATH="$HOME/.local/bin:$PATH" UV_NO_PROGRESS=1
commit=$(git -C "$src" rev-parse "$commit")
if [ ! -d "$dest/.git" ]; then
  git clone -q --no-checkout "$src" "$dest"
else
  git -C "$dest" fetch -q "$src" "$commit" 2>/dev/null || git -C "$dest" fetch -q "$src"
fi
cd "$dest"
[ -L runs ] && rm runs            # the link, not what it points at
git sparse-checkout set --no-cone '/*' '!/runs/'
git checkout -q --detach "$commit"
[ -d runs ] && rmdir runs 2>/dev/null || true   # empty once its tracked files are out of the checkout
[ -e runs ] || ln -s "$HOME/pi-guard/runs" runs
[ -e data ] || ln -s "$HOME/pi-guard/data" data
mkdir -p logs
uv sync -q --extra gpu 2>&1 | tail -2
echo "$dest at $(git rev-parse HEAD) ($(git status --porcelain --untracked-files=no | wc -l) tracked changes)"
