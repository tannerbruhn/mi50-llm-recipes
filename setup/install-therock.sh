#!/usr/bin/env bash
# Install AMD TheRock ROCm SDK with gfx906 (MI50 / MI60 / Radeon VII) device libraries
# into an isolated Python virtual environment.
set -euo pipefail

VENV_DIR="${THEROCK_VENV:-$HOME/therock-venv}"
INDEX_URL="${THEROCK_INDEX_URL:-https://rocm.nightlies.amd.com/whl-multi-arch/}"
ROCM_SPEC="${THEROCK_ROCM_SPEC:-rocm[libraries,devel,device-gfx906]}"

echo "[1/3] Creating Python venv at ${VENV_DIR}..."
python3 -m venv "${VENV_DIR}"
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

echo "[2/3] Installing ${ROCM_SPEC} from ${INDEX_URL}..."
python3 -m pip install --upgrade pip
python3 -m pip install --pre --index-url "${INDEX_URL}" "${ROCM_SPEC}"

echo "[3/3] Verifying rocm-sdk installation..."
ROCM_PATH="$(rocm-sdk path --root)"
echo "Installed TheRock ROCm at: ${ROCM_PATH}"
ls -d "${ROCM_PATH}/llvm/bin/clang++" "${ROCM_PATH}/amdgcn/bitcode" >/dev/null
echo "Done. Set THEROCK_VENV=${VENV_DIR} when building or running t24-llama."
