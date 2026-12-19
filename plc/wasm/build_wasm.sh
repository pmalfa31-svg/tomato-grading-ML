#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_ROOT}"
mkdir -p docs/demo

if [[ ! -f "plc/src/tomato_model_weights.c" || ! -f "plc/include/tomato_model_weights.h" ]]; then
  echo "Error: plc/src/tomato_model_weights.c not found. Run 'tomato-grading export-plc' first." >&2
  exit 1
fi

emcc -O3 -Iplc/include \
  plc/src/tomato_plc.c \
  plc/src/tomato_model_weights.c \
  -o docs/demo/tomato_plc.js \
  -s MODULARIZE=1 \
  -s EXPORT_NAME="createTomatoPlcModule" \
  -s EXPORTED_FUNCTIONS='["_tg_predict_standard","_tg_predict_cherry","_tg_sizeof_engine","_tg_sizeof_lane_state","_tg_sizeof_tree_node","_malloc","_free"]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPF32"]'

echo "Built WebAssembly PLC runtime: docs/demo/tomato_plc.js + docs/demo/tomato_plc.wasm"
