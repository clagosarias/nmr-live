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
mkdir "$out"/{src,demos,ort}
cp web/{index.html,styles.css,NOTICE.txt} web/build/{nmr_wasm.js,nmr_wasm.wasm,lighttae_v2_fp16.onnx,lighttae_v2_int8.bin} "$out/"
mkdir "$out/icons"
cp web/node_modules/lucide-static/icons/{arrow-up-right,blend,chart-no-axes-combined,check,chevron-down,circle-help,expand,folder-open,gauge,layers,monitor,pause,play,rotate-ccw,scan,sliders-horizontal,smartphone,x}.svg "$out/icons/"
cp web/node_modules/lucide-static/LICENSE "$out/icons/LICENSE.txt"
curl -fsSL --retry 3 https://www.apache.org/licenses/LICENSE-2.0.txt -o "$out/LICENSE.txt"
cp web/src/*.js "$out/src/"
cp nmr_live/static/benchmarks_core.js "$out/src/benchmarks_core.js"
cp assets/demos/{*.nmrl,benchmarks.json} "$out/demos/"
cp web/node_modules/onnxruntime-web/dist/{ort.webgpu.min.mjs,ort.jspi.min.mjs,ort.wasm.min.mjs,ort-wasm-simd-threaded.{mjs,wasm},ort-wasm-simd-threaded.jspi.{mjs,wasm},ort-wasm-simd-threaded.asyncify.{mjs,wasm}} "$out/ort/"
for file in LICENSE ThirdPartyNotices.txt; do
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/$file" -o "$out/ort/$file"
done
"$python" web/site_assets.py "$out"
rm -rf site
mkdir -p site
cp -R "$out"/. site/
du -sh site
