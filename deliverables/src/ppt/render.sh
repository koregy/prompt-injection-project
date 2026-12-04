#!/bin/bash
# Build deliverables/presentation.pptx, then render a QA copy to deliverables/presentation.pdf.
# The QA copy swaps Malgun Gothic for AppleGothic (same Hangul width), since LibreOffice on a Mac has no Malgun Gothic.
#   bash deliverables/src/ppt/render.sh
# Needs node (npm install in this folder), LibreOffice, poppler (pdftoppm), uv, and the pptx skill folder
# (PPTX_SKILL_DIR, found under ~/.claude/skills when not set). Slide images go to $WORK_DIR for a look.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(cd "$HERE/../.." && pwd)
SK=${PPTX_SKILL_DIR:-$(ls -d "$HOME"/.claude/skills/synced/*/pptx 2>/dev/null | head -1)}
[ -d "$SK" ] || { echo "set PPTX_SKILL_DIR to the pptx skill folder"; exit 1; }
W=${WORK_DIR:-${TMPDIR:-/tmp}/deliverables-ppt}
mkdir -p "$W"
cd "$HERE"
NODE_PATH="$HERE/node_modules:${NODE_PATH:-}:$(npm root -g)" PPTX_SKILL_DIR="$SK" node build.js "$OUT/presentation.pptx"
python3 swapfont.py "$OUT/presentation.pptx" "$W/qa.pptx" "Malgun Gothic" "AppleGothic"
rm -f "$W/qa.pdf"
for i in 1 2 3; do
  timeout 170 uv run --no-project -q --with defusedxml python "$SK/scripts/office/soffice.py" --headless --convert-to pdf --outdir "$W" "$W/qa.pptx" >/dev/null 2>&1 || true
  [ -f "$W/qa.pdf" ] && break
  sleep 20
done
[ -f "$W/qa.pdf" ] || { echo "conversion failed"; exit 1; }
cp "$W/qa.pdf" "$OUT/presentation.pdf"
rm -f "$W"/slide-*.jpg
pdftoppm -jpeg -r 110 "$W/qa.pdf" "$W/slide"
uv run --no-project -q --with defusedxml --with lxml python "$SK/scripts/office/validate.py" "$OUT/presentation.pptx" </dev/null | tail -1
echo "slides: $W/slide-*.jpg"
