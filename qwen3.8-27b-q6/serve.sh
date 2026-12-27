#!/usr/bin/env bash
# Serve Qwen3.8-27B-gptq-q6_k.gguf (pure Q6_K + Q8_0 GPTQ + MTP) on a 32 GB AMD MI50 (gfx906) using t24-llama.
set -euo pipefail

MODEL="${MODEL:-./models/Qwen3.8-27B-gptq-q6_k.gguf}"
BIN_DIR="${T24_LLAMA_BIN:-${T24_LLAMA_DIR:-$HOME/t24-llama}/build-gfx906/bin}"
VENV_DIR="${THEROCK_VENV:-$HOME/therock-venv}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"
MTP="${MTP:-1}"
DRAFT_MAX="${DRAFT_MAX:-3}"
LOAD_MODE="${LOAD_MODE:-none}"

if [ ! -f "${MODEL}" ]; then
  echo "ERROR: Model not found at ${MODEL}" >&2
  echo "Download with: huggingface-cli download tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF Qwen3.8-27B-gptq-q6_k.gguf --local-dir ./models" >&2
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
  -ctk q8_0
  -ctv q8_0
  -c "${CTX}"
  -np 1
  --jinja
  --load-mode "${LOAD_MODE}"
  --host "${HOST}"
  --port "${PORT}"
)

if [ "${MTP}" = "1" ]; then
  ARGS+=(
    --spec-type draft-mtp
    --spec-draft-n-max "${DRAFT_MAX}"
    --spec-draft-n-min 1
    --spec-draft-type-k q8_0
    --spec-draft-type-v q8_0
  )
fi

exec "${BIN_DIR}/llama-server" "${ARGS[@]}" "$@"
