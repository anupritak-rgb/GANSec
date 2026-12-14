#!/usr/bin/env bash
# Build both environments and run all seven experiments. About 25 minutes.
set -euo pipefail
cd "$(dirname "$0")"

command -v uv >/dev/null 2>&1 || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
[ -f inputs/phiusiil.zip ] || { echo "run fetch_inputs.sh first" >&2; exit 1; }

PY_PRIMARY=".venv-primary/Scripts/python.exe"
PY_CTGAN=".venv-ctgan/Scripts/python.exe"
[ -f "$PY_PRIMARY" ] || PY_PRIMARY=".venv-primary/bin/python"
[ -f "$PY_CTGAN" ]   || PY_CTGAN=".venv-ctgan/bin/python"

echo "=== building environments ==="
uv venv --python 3.12 .venv-primary
uv pip install --python "$PY_PRIMARY" -r requirements-primary.txt
uv venv --python 3.12 .venv-ctgan
uv pip install --python "$PY_CTGAN" -r requirements-ctgan.txt

A=inputs/phiusiil.zip
mkdir -p out

echo "=== 1/7 experiment.py (primary scores and diagnostics) ==="
"$PY_PRIMARY" -I experiment.py --archive "$A" --out out
echo "=== 2/7 sensitivity.py (repair ablation, paired intervals) ==="
"$PY_PRIMARY" -I sensitivity.py --archive "$A" --out out
echo "=== 3/7 summarise.py (means and figures) ==="
"$PY_PRIMARY" -I summarise.py --out out
echo "=== 4/7 shift.py (provenance split, Tables 2 and 3) ==="
"$PY_PRIMARY" -I shift.py --archive "$A" --train-source all --out out
echo "=== 5/7 tune.py (40-configuration search) ==="
"$PY_PRIMARY" -I tune.py --archive "$A" --out out
echo "=== 6/7 ctgan_arm.py (Table 4, isolated environment) ==="
"$PY_CTGAN" -I ctgan_arm.py --archive "$A" --config tuned_config.json --out out
echo "=== 7/7 recomputed features and control corpus ==="
"$PY_PRIMARY" -I allarms_recomputed.py --archive "$A" --out out
"$PY_PRIMARY" -I recompute.py --archive "$A" --out out
"$PY_PRIMARY" -I control_corpus.py --phiusiil "$A" --control inputs/control_corpus.csv --out out

echo
echo "all seven experiments complete; outputs in out/"
echo "now run:  python verify.py --data out"
