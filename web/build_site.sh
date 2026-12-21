#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python="${PYTHON:-.venv/bin/python}"
web/build_wasm.sh
"$python" web/site_assets.py weights
"$python" scripts/export_lighttae_onnx.py
"$python" scripts/export_lighttae_int8.py
npm --prefix web ci --omit=dev --ignore-scripts --no-audit --no-fund
out=$(mktemp -d "$PWD/web/build/site.XXXXXX")
trap 'rm -r "$out"' EXIT
"$python" web/site_assets.py stage "$out"
rm -rf site
mkdir -p site
cp -R "$out"/. site/
du -sh site
