#!/usr/bin/env bash
# Clone (if needed) and build t24-llama for AMD MI50 / MI60 (gfx906) using AMD TheRock ROCm.
set -euo pipefail

REPO_URL="${T24_LLAMA_REPO:-https://github.com/tannerbruhn/t24-llama.git}"
BRANCH="${T24_LLAMA_BRANCH:-main}"
SRC_DIR="${T24_LLAMA_DIR:-$HOME/t24-llama}"
BUILD_DIR="${SRC_DIR}/build-gfx906"
VENV_DIR="${THEROCK_VENV:-$HOME/therock-venv}"
JOBS="${JOBS:-$(nproc)}"

if [ ! -f "${VENV_DIR}/bin/activate" ]; then
  echo "ERROR: TheRock venv not found at ${VENV_DIR}. Run ./setup/install-therock.sh first." >&2
  exit 1
fi

# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

export ROCM_PATH="$(rocm-sdk path --root)"
export HIP_PATH="${ROCM_PATH}"
export HIP_PLATFORM=amd
export HIP_DEVICE_LIB_PATH="${ROCM_PATH}/amdgcn/bitcode"
export CMAKE_HIP_ARCHITECTURES=gfx906
export ROCBLAS_USE_HIPBLASLT=0
export CMAKE_PREFIX_PATH="${ROCM_PATH}:${CMAKE_PREFIX_PATH:-}"
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/llvm/lib:${LD_LIBRARY_PATH:-}"

if [ ! -d "${SRC_DIR}/.git" ]; then
  echo "[1/3] Cloning ${REPO_URL} (branch ${BRANCH}) into ${SRC_DIR}..."
  git clone --branch "${BRANCH}" --single-branch "${REPO_URL}" "${SRC_DIR}"
else
  echo "[1/3] Using existing source tree at ${SRC_DIR}"
fi

HIP_FLAGS="--rocm-path=${ROCM_PATH} --rocm-device-lib-path=${ROCM_PATH}/amdgcn/bitcode -isystem ${ROCM_PATH}/include"

echo "[2/3] Configuring CMake for gfx906 (ROCM_PATH=${ROCM_PATH})..."
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DGGML_HIP=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DAMDGPU_TARGETS=gfx906 \
  -DGPU_TARGETS=gfx906 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="${ROCM_PATH}/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH}" \
  -DCMAKE_HIP_FLAGS="${HIP_FLAGS}" \
  -Dhip_DIR="${ROCM_PATH}/lib/cmake/hip" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_CXX_FLAGS="-O3 -isystem ${ROCM_PATH}/include" \
  -DLLAMA_CURL=OFF

echo "[3/3] Building llama-server, llama-cli, llama-bench, llama-perplexity (-j${JOBS})..."
cmake --build "${BUILD_DIR}" --target llama-server llama-cli llama-bench llama-perplexity -j "${JOBS}"

echo "Build complete: ${BUILD_DIR}/bin/"
