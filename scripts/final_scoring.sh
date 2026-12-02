#!/usr/bin/env bash
# Score the saved answers of a split and write every output that depends on them. Run from anywhere, on the Mac:
#
#   bash scripts/final_scoring.sh dev        # practice half (safe to repeat)
#   bash scripts/final_scoring.sh test       # the one-time test scoring (adds --final)
#
# 1. scripts/score_runs.py        -> artifacts/runs/generation/score_<split>_five_setups.txt and scores__<split>.csv
# 2. scripts/report_figures.py    -> docs/img/results_<split>.png
# 3. scripts/report_tables.py     -> docs/report_<split>_tables.md (the report's tables as markdown)
# 4. notebook 04, executed        -> notebooks/04_pipeline_evaluation_<split>.ipynb (split 'test' only; the dev notebook is kept as it is)
set -euo pipefail
SPLIT="${1:?usage: bash scripts/final_scoring.sh dev|test}"
cd "$(dirname "$0")/.."
source "$HOME/.venvs/swiss-legal-qa/bin/activate"
FINAL=""
if [ "$SPLIT" = "test" ]; then FINAL="--final"; elif [ "$SPLIT" != "dev" ]; then echo "split must be dev or test"; exit 1; fi

python scripts/score_runs.py --split "$SPLIT" $FINAL | tee "artifacts/runs/generation/score_${SPLIT}_five_setups.txt"
python scripts/report_figures.py --split "$SPLIT" $FINAL 2>&1 | grep -v -i warn || true
python scripts/report_tables.py  --split "$SPLIT" $FINAL 2>&1 | grep -v -i warn || true

JUP=/opt/anaconda3/bin/jupyter
if [ -x "$JUP" ]; then
  # a kernel that points at THIS venv's python (an absolute path: a bare "python" would be replaced by the Jupyter's own interpreter)
  KDIR="$(mktemp -d)"; mkdir -p "$KDIR/kernels/swiss"
  printf '{"argv": ["%s", "-m", "ipykernel_launcher", "-f", "{connection_file}"], "display_name": "swiss-legal-qa", "language": "python"}' "$(command -v python)" > "$KDIR/kernels/swiss/kernel.json"
  NB_SPLIT="$SPLIT" NB_FINAL=$([ "$SPLIT" = "test" ] && echo 1 || echo 0) JUPYTER_PATH="$KDIR" \
    "$JUP" nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=swiss --ExecutePreprocessor.timeout=900 \
    --output "04_pipeline_evaluation_${SPLIT}.ipynb" --output-dir notebooks notebooks/04_pipeline_evaluation.ipynb 2>&1 | grep -v -i "warning" || true
else
  echo "(notebook step skipped: $JUP not found)"
fi
echo "done: artifacts/runs/generation/score_${SPLIT}_five_setups.txt, docs/img/results_${SPLIT}.png, docs/report_${SPLIT}_tables.md, notebooks/04_pipeline_evaluation_${SPLIT}.ipynb"
