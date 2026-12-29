#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf dist
mkdir -p dist/runtime dist/model
cp index.html app.js style.css dist/
cp -R ../service/samples dist/samples
cp node_modules/onnxruntime-web/dist/ort.min.js dist/runtime/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded*.wasm node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded*.mjs dist/runtime/
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 --connect-timeout 20 --max-time 600 'https://github.com/DevPS326/mine-change-detection/releases/download/v1.0.0/model.onnx' -o "$tmp"
printf '%s  %s\n' 36986bfb487e9ce81aac315815a390c8d9a06ff592bf789c08ddd5790d376f22 "$tmp" | sha256sum -c
[ "$(wc -c < "$tmp")" -eq 101987812 ]
split -b 25000000 -d -a 2 "$tmp" dist/model/part-
printf '%s\n' "Verified original model; staged five chunks."
