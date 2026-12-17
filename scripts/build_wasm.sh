#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/public/wasm"

mkdir -p "${OUT_DIR}"

if ! command -v em++ >/dev/null 2>&1; then
  echo "Error: em++ (Emscripten) not found in PATH. Source emsdk_env.sh first." >&2
  exit 1
fi

em++ "${ROOT_DIR}/engine/wasm_api.cpp" \
  -std=c++20 \
  -O3 \
  -flto \
  -fno-exceptions \
  -sSTRICT=1 \
  -sEXPORT_ES6=1 \
  -sMODULARIZE=1 \
  -sENVIRONMENT=worker \
  -sALLOW_MEMORY_GROWTH=1 \
  -sEXPORTED_FUNCTIONS="['_hex_init','_hex_set_board','_hex_load_weights','_hex_best_move','_hex_check_win','_hex_get_winning_path','_malloc','_free']" \
  -sEXPORTED_RUNTIME_METHODS="['HEAPU8','HEAP32']" \
  -o "${OUT_DIR}/hex_engine.js"

echo "Built ${OUT_DIR}/hex_engine.js and ${OUT_DIR}/hex_engine.wasm"
