#!/bin/zsh
# Build deliverables/report.docx in the format of the course template, validate it, and render deliverables/report.pdf.
#   zsh deliverables/src/report/run.sh <template.docx>
# The template is the course's sample report and is not in the repository. Needs uv, LibreOffice, poppler,
# and the docx skill folder (DOCX_SKILL_DIR, found under ~/.claude/skills when not set). Page images go to $WORK_DIR.
set -e
HERE=${0:A:h}
OUT=${HERE:h:h}
TPL=${1:?usage: run.sh <template.docx>}
TPL=${TPL:A}
SK=${DOCX_SKILL_DIR:-$(ls -d $HOME/.claude/skills/synced/*/docx(N) | head -1)}
[[ -d $SK ]] || { echo "set DOCX_SKILL_DIR to the docx skill folder"; exit 1 }
W=${WORK_DIR:-${TMPDIR:-/tmp}/deliverables-report}
rm -rf $W && mkdir -p $W/fig $W/render
python3 -I -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $TPL $W/tpl
cd $HERE
uv run --no-project -q --with matplotlib python figs.py $W/fig
python3 build_report.py $W/tpl $W/fig $W/report.docx
uv run --no-project -q --with defusedxml --with lxml python $SK/scripts/office/validate.py $W/report.docx --original $TPL </dev/null | tail -1
cp $W/report.docx $W/render/report.docx
cd $W/render
uv run --no-project -q --with defusedxml python $SK/scripts/office/soffice.py --headless --convert-to pdf --outdir . report.docx </dev/null >/dev/null
pdfinfo report.pdf | grep Pages
pdftoppm -jpeg -r 70 report.pdf pg
cp $W/report.docx $OUT/report.docx
cp report.pdf $OUT/report.pdf
echo "pages: $W/render/pg-*.jpg"
