#!/usr/bin/env bash
# Build AscendC mhc_a3 (V7b BF16-gate fused HcPost + HcPre + RmsNorm + Router Gate)
# for Ascend 910C (A3, dav-2201) against $DSV41_ROOTFS CANN 9.3 + PyTorch/torch_npu.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOTFS="${DSV41_ROOTFS:-$PWD/rootfs034}"
OUT_DIR="${1:-$PWD/state/a3-decode-kernels/mhc_a3}"

CANN="${CANN_HOME:-$ROOTFS/usr/local/Ascend/cann-9.3.0.P257}"
PY="$ROOTFS/usr/local/python3.12.13/bin/python3.12"
PY_SITE="$ROOTFS/usr/local/python3.12.13/lib/python3.12/site-packages"
TORCH_DIR="$PY_SITE/torch"
TORCH_NPU_DIR="$PY_SITE/torch_npu"
BISHENG="$CANN/compiler/ccec_compiler/bin/bisheng"

mkdir -p "$OUT_DIR"
cp "$SCRIPT_DIR"/{binding.cpp,cube.h,kernel.asc,mhc910.asc,prepare.py,vector.h} "$OUT_DIR/"

export ASCEND_HOME_PATH="$CANN"
export ASCEND_OPP_PATH="$CANN/opp"
export ASCEND_AICPU_PATH="$CANN"
export PATH="$CANN/compiler/ccec_compiler/bin:$CANN/bin:$PATH"
export LD_LIBRARY_PATH="$CANN/lib64:$CANN/aarch64-linux/lib64:$TORCH_DIR/lib:$TORCH_NPU_DIR/lib:${LD_LIBRARY_PATH:-}"

cd "$OUT_DIR"
"$PY" prepare.py

"$BISHENG" -xcce -O2 -std=c++17 -fPIC -shared \
  --npu-arch=dav-2201 \
  -I"$OUT_DIR" -I"$OUT_DIR/gen" \
  -I"$CANN/include" -I"$CANN/include/experiment/runtime" \
  -I"$CANN/aarch64-linux/ascendc/include/basic_api" \
  -I"$CANN/aarch64-linux/ascendc/include/basic_api/impl" \
  -I"$CANN/aarch64-linux/ascendc/include/basic_api/interface" \
  -I"$CANN/aarch64-linux/ascendc/include/highlevel_api" \
  -L"$CANN/lib64" -L"$CANN/aarch64-linux/lib64" -lruntime \
  -o "$OUT_DIR/libmhc_a3_kernel.so" \
  "$OUT_DIR/kernel.asc"

g++ -O2 -std=c++17 -fPIC -c \
  -D_GLIBCXX_USE_CXX11_ABI=1 \
  -I"$ROOTFS/usr/local/python3.12.13/include/python3.12" \
  -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$TORCH_NPU_DIR/include" \
  -I"$CANN/include" \
  -o "$OUT_DIR/mhc_binding.o" \
  "$OUT_DIR/binding.cpp"

g++ -shared -o "$OUT_DIR/mhc_a3.so" "$OUT_DIR/mhc_binding.o" \
  -L"$OUT_DIR" -lmhc_a3_kernel \
  -L"$TORCH_DIR/lib" -ltorch -ltorch_cpu -lc10 \
  -L"$TORCH_NPU_DIR/lib" -ltorch_npu \
  -L"$CANN/lib64" -lruntime \
  -Wl,-rpath,'$ORIGIN'

echo "[build_mhc_a3] Built: $OUT_DIR/libmhc_a3_kernel.so & $OUT_DIR/mhc_a3.so"
