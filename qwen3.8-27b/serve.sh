#!/usr/bin/env bash
# Serve Qwen3.8-27B-w3p2-g64.gguf (3.25 bpw W3P2-g64) on a 32 GB AMD MI50 (gfx906) using t24-llama.
set -euo pipefail

MODEL="${MODEL:-./models/Qwen3.8-27B-w3p2-g64.gguf}"
BIN_DIR="${T24_LLAMA_BIN:-${T24_LLAMA_DIR:-$HOME/t24-llama}/build-gfx906/bin}"
VENV_DIR="${THEROCK_VENV:-$HOME/therock-venv}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-16384}"
MTP="${MTP:-1}"
DRAFT_MAX="${DRAFT_MAX:-3}"
NO_MMAP="${NO_MMAP:-0}"

if [ ! -f "${MODEL}" ]; then
  echo "ERROR: Model not found at ${MODEL}" >&2
  echo "Download with: huggingface-cli download tanman24/Qwen3.8-27B-W3P2-GGUF Qwen3.8-27B-w3p2-g64.gguf --local-dir ./models" >&2
  exit 1
fi

if [ -x "${VENV_DIR}/bin/rocm-sdk" ]; then
  ROCM_PATH="$("${VENV_DIR}/bin/rocm-sdk" path --root)"
  export LD_LIBRARY_PATH="${BIN_DIR}:${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/llvm/lib:${LD_LIBRARY_PATH:-}"
fi

ARGS=(
  -m "${MODEL}"
  -ngl 99
  -fa on
  -ctk q4_0
  -ctv q4_0
  -c "${CTX}"
  -np 1
  --host "${HOST}"
  --port "${PORT}"
)

if [ "${NO_MMAP}" = "1" ]; then
  ARGS+=(--no-mmap)
fi

if [ "${MTP}" = "1" ]; then
  ARGS+=(--spec-type draft-mtp --draft-max "${DRAFT_MAX}")
fi

exec "${BIN_DIR}/llama-server" "${ARGS[@]}" "$@"
