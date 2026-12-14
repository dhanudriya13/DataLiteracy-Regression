#!/usr/bin/env bash
# End-to-end pipeline for the Phase 4 practical assignment.
# Usage: bash scripts/run_all.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

echo "Installing dependencies..."
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

echo "1/5 Preparing the analysis dataset..."
.venv/bin/python scripts/prepare_data.py

echo "2/5 Building the notebook..."
.venv/bin/python scripts/build_notebook.py

echo "3/5 Registering the Jupyter kernel..."
.venv/bin/python -m ipykernel install --prefix .venv --name phase4 \
  --display-name "Python (Phase 4)" >/dev/null

echo "4/5 Executing the notebook..."
JUPYTER_PATH="$PWD/.venv/share/jupyter" \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  notebooks/phase4_regression.ipynb \
  --ExecutePreprocessor.kernel_name=phase4 \
  --ExecutePreprocessor.timeout=900

JUPYTER_PATH="$PWD/.venv/share/jupyter" \
  .venv/bin/jupyter nbconvert --to html \
  notebooks/phase4_regression.ipynb \
  --output phase4_regression.html

echo "5/5 Building the report..."
.venv/bin/python scripts/build_report.py

echo
echo "Done."
echo "  Notebook : notebooks/phase4_regression.ipynb (+ .html)"
echo "  Report   : reports/regression_report.md (+ .html)"
echo "  Figures  : figures/"
echo "  Tables   : outputs/"
