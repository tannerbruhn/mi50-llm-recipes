#!/usr/bin/env bash
# Reproducible MI50 32 GB llama-bench sweep for Qwen3.8-27B-gptq-q6_k.gguf.
set -euo pipefail

MODEL="${MODEL:-./models/Qwen3.8-27B-gptq-q6_k.gguf}"
BIN_DIR="${T24_LLAMA_BIN:-${T24_LLAMA_DIR:-$HOME/t24-llama}/build-gfx906/bin}"
VENV_DIR="${THEROCK_VENV:-$HOME/therock-venv}"
REPS="${REPS:-3}"

if [ ! -f "${MODEL}" ]; then
  echo "ERROR: Model not found at ${MODEL}" >&2
  exit 1
fi

if [ -x "${VENV_DIR}/bin/rocm-sdk" ]; then
  ROCM_PATH="$("${VENV_DIR}/bin/rocm-sdk" path --root)"
  export LD_LIBRARY_PATH="${BIN_DIR}:${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/llvm/lib:${LD_LIBRARY_PATH:-}"
fi

echo "=== Qwen3.8-27B GPTQ-Q6_K (6.67 bpw): tg128 & pp512 @ d0, d8192, d32768 (q8_0 KV, FA on) ==="
"${BIN_DIR}/llama-bench" \
  -m "${MODEL}" \
  -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -lm none \
  -d 0,8192,32768 -p 512 -n 128 -r "${REPS}"
