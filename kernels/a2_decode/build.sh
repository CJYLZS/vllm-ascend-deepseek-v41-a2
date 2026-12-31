#!/usr/bin/env bash
# Build the validated Round-2 A2 (Ascend 910B3, dav-2201) decode kernels:
#   mhc_a2  fused HcPost+HcPre (mode 204)          -> mhc_a2/{libmhc_a2_kernel,mhc_a2}.so
#   ep8_a2  EP8 W4A8 MoE, 20-block grid ("ep20", T<=48) -> ep8_a2/{libep20,ep20_op}.so
#   qkv_a2  Q_B W8A8 + partial RoPE ("qb8", mode 6) -> qkv_a2/{libqkv910_kernel,qkv910}.so
#   w8a8_nz native FRACTAL_NZ zero-HBM W8A8 linear  -> w8a8_nz/{liblx_w8a8_nz_kernel,lx_w8a8_nz}.so
#   rope_scatter_a2 fused interleave-RoPE + SWA KV scatter -> rope_scatter_a2/{liblx_rope_scatter_kernel,lx_rope_scatter}.so
#
# Runs INSIDE the v0.35.0rc1 image (quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1);
# start-server.sh invokes it in a one-shot container and caches the outputs
# under $SRC_DIR/a2_decode_kernels/ (sha256 stamp in .build-hash).
#
# Usage: bash build.sh [OUT_DIR]     (default /workspace/a2_decode_kernels_out)
#   OUT_DIR/{mhc_a2,ep8_a2,qkv_a2,w8a8_nz,rope_scatter_a2} receive the .so files.
#   A2_ONLY=mhc|ep20|qb8|w8a8_nz|rope_scatter limits the build to one kernel (debug/smoke).
#   HC=<dir> overrides hc_pre header dir (default below).
#
# Prerequisite: the patched (or image) vllm-ascend tree mounted at
# /vllm-workspace/vllm-ascend (only mhc_a2 needs its hc_pre_cube_compute.h).
# Kernel sources are vendored verbatim from the opbench A2 bring-up
# (see README.md); only build plumbing differs from the original
# per-kernel build.sh scripts.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-/workspace/a2_decode_kernels_out}"
ARCH="${A2_ARCH:-dav-2201}"
ONLY="${A2_ONLY:-all}"
mkdir -p "$OUT/mhc_a2" "$OUT/mhc_a3" "$OUT/moe_w4a8_a3" "$OUT/ep8_a2" "$OUT/ep8_a3" "$OUT/hop8_a3" "$OUT/qkv_a2" "$OUT/w8a8_nz" "$OUT/rope_scatter_a2"

WORK="$(mktemp -d /tmp/a2_decode_build.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/.tmp" "$WORK/.cache"
export TMPDIR="$WORK/.tmp" XDG_CACHE_HOME="$WORK/.cache" PYTHONPYCACHEPREFIX="$WORK/.cache/pycache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

# CANN env: the image may or may not preset ASCEND_HOME_PATH depending on entrypoint.
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  for f in /usr/local/Ascend/cann-*/aarch64-linux/bin/setenv.bash \
           /usr/local/Ascend/ascend-toolkit/set_env.sh; do
    if [ -f "$f" ]; then
      # shellcheck disable=SC1090
      source "$f"
      break
    fi
  done
fi
: "${ASCEND_HOME_PATH:?Source CANN first (ASCEND_HOME_PATH unset)}"
if [ -f "$ASCEND_HOME_PATH/aarch64-linux/asc/include/kernel_operator.h" ]; then
  ASC_INC="$ASCEND_HOME_PATH/aarch64-linux/asc/include"
elif [ -f "$ASCEND_HOME_PATH/include/kernel_operator.h" ]; then
  ASC_INC="$ASCEND_HOME_PATH/include"
else
  echo "ERROR: kernel_operator.h not found under $ASCEND_HOME_PATH" >&2
  find /usr/local/Ascend -name kernel_operator.h 2>/dev/null | head >&2
  exit 1
fi
echo "[build] ARCH=$ARCH ASCEND_HOME_PATH=$ASCEND_HOME_PATH ASC_INC=$ASC_INC OUT=$OUT"

read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch", "torch_npu")),
      sysconfig.get_paths()['include'])
PY
)
HOST_INC=(-I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC")
HOST_LIB=(-L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl)

build_mhc() {
  local m="$SRC/mhc_a2" o="$OUT/mhc_a2" gen="$WORK/mhc_gen"
  local hc="${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}"
  if [ ! -f "$hc/hc_pre_cube_compute.h" ]; then
    echo "ERROR: hc_pre_cube_compute.h not found at $hc" >&2
    echo "       mount the vllm-ascend tree at /vllm-workspace/vllm-ascend or set HC=<dir>" >&2
    exit 1
  fi
  mkdir -p "$gen"
  python3 -B "$m/prepare.py" "$m/mhc910.asc" "$gen"
  echo "[build] bisheng mhc_a2 kernel (dav-2201, TILE_M=64, LARGE_TILE_M=160, HC=$hc)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared -DMHC_TILE_M=64 -DMHC_LARGE_TILE_M=160 \
    -I"$gen" -I"$m" -I"$hc" "$m/kernel.asc" \
    -o "$o/libmhc_a2_kernel.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  g++ -fPIC -O2 -std=c++20 -DMHC_TILE_M=64 -DMHC_LARGE_TILE_M=160 -c "$m/binding.cpp" -o "$WORK/mhc_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/mhc_a2.so" "$WORK/mhc_binding.o" -L"$o" -lmhc_a2_kernel \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK mhc_a2 -> $o/mhc_a2.so"
}

build_ep20() {
  local e="$SRC/ep8_a2" o="$OUT/ep8_a2" stage="$WORK/ep8/src"
  mkdir -p "$stage/moe" "$stage/probes/w4a8"
  cp "$e/moe/a3_kernels.asc" "$e/moe/a3_stream.asc" "$e/moe/a3_vector.asc" "$e/moe/a3_nibbles.h" "$stage/moe/"
  cp "$e/probes/w4a8/ep8gen.py" "$e/probes/w4a8/ep8end.asc" "$e/probes/w4a8/ep8_binding.cpp" "$stage/probes/w4a8/"
  (cd "$stage/probes/w4a8" && python3 -B ep8gen.py --cores 20)
  echo "[build] bisheng ep20 kernels (dav-2201, 20-block grid)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared \
    -I"$stage/moe" -I"$ASC_INC" -I"$ASCEND_HOME_PATH/include" \
    "$stage/probes/w4a8/tpbuild/ep20_dispatch.asc" \
    "$stage/probes/w4a8/tpbuild/ep20_stream.asc" \
    "$stage/probes/w4a8/tpbuild/ep20_activate.asc" \
    "$stage/probes/w4a8/ep8end.asc" \
    -o "$o/libep20.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  echo "[build] g++ ep8_binding.cpp -> ep20_op.so"
  g++ -fPIC -O2 -std=c++20 -c "$stage/probes/w4a8/ep8_binding.cpp" -o "$WORK/ep20_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/ep20_op.so" "$WORK/ep20_binding.o" -L"$o" -lep20 \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK ep20 -> $o/ep20_op.so"
}

build_qb8() {
  local q="$SRC/qkv_a2/qkv" o="$OUT/qkv_a2"
  echo "[build] bisheng qb8 kernel (dav-2201, packed.asc + qb8.asc)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared \
    -I"$ASC_INC" -I"$ASCEND_HOME_PATH/include" \
    "$q/packed.asc" "$q/qb8.asc" \
    -o "$o/libqkv910_kernel.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  echo "[build] g++ qkv binding -> qkv910.so"
  g++ -fPIC -O2 -std=c++20 -c "$q/binding.cpp" -o "$WORK/qkv_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/qkv910.so" "$WORK/qkv_binding.o" -L"$o" -lqkv910_kernel \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK qb8 -> $o/qkv910.so"
}

build_w8a8_nz() {
  local w="$SRC/w8a8_nz" o="$OUT/w8a8_nz"
  echo "[build] bisheng w8a8_nz kernel (dav-2201, -DLX_KCHUNK=1024)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared -DLX_KCHUNK=1024 \
    -I"$ASC_INC" -I"$ASCEND_HOME_PATH/include" \
    "$w/lx_w8a8_nz.asc" \
    -o "$o/liblx_w8a8_nz_kernel.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  echo "[build] g++ w8a8_nz binding -> lx_w8a8_nz.so"
  g++ -fPIC -O2 -std=c++20 -c "$w/binding.cpp" -o "$WORK/lx_w8a8_nz_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/lx_w8a8_nz.so" "$WORK/lx_w8a8_nz_binding.o" -L"$o" -llx_w8a8_nz_kernel \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK w8a8_nz -> $o/lx_w8a8_nz.so"
}

build_rope_scatter() {
  local r="$SRC/rope_scatter_a2" o="$OUT/rope_scatter_a2"
  echo "[build] bisheng rope_scatter_a2 kernel (dav-2201)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared \
    -I"$ASC_INC" -I"$ASCEND_HOME_PATH/include" \
    "$r/lx_rope_scatter.asc" \
    -o "$o/liblx_rope_scatter_kernel.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  echo "[build] g++ rope_scatter_a2 binding -> lx_rope_scatter.so"
  g++ -fPIC -O2 -std=c++20 -c "$r/binding.cpp" -o "$WORK/lx_rope_scatter_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/lx_rope_scatter.so" "$WORK/lx_rope_scatter_binding.o" -L"$o" -llx_rope_scatter_kernel \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK rope_scatter_a2 -> $o/lx_rope_scatter.so"
}

build_mhc_a3() {
  local m="$SRC/mhc_a3" o="$OUT/mhc_a3" gen="$WORK/mhc_a3_gen"
  local hc="${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}"
  if [ ! -f "$hc/hc_pre_cube_compute.h" ]; then
    echo "ERROR: hc_pre_cube_compute.h not found at $hc" >&2
    echo "       mount the vllm-ascend tree at /vllm-workspace/vllm-ascend or set HC=<dir>" >&2
    exit 1
  fi
  mkdir -p "$gen"
  python3 -B "$m/prepare.py" "$m/mhc910.asc" "$gen"
  echo "[build] bisheng mhc_a3 kernel (dav-2201, BF16-Gate normalize<false>, TILE_M=64, LARGE_TILE_M=160, HC=$hc)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared -DMHC_TILE_M=64 -DMHC_LARGE_TILE_M=160 \
    -I"$gen" -I"$m" -I"$hc" "$m/kernel.asc" \
    -o "$o/libmhc_a3_kernel.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  g++ -fPIC -O2 -std=c++20 -DMHC_TILE_M=64 -DMHC_LARGE_TILE_M=160 -c "$m/binding.cpp" -o "$WORK/mhc_a3_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/mhc_a3.so" "$WORK/mhc_a3_binding.o" -L"$o" -lmhc_a3_kernel \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK mhc_a3 -> $o/mhc_a3.so"
}

build_moe_w4a8_a3() {
  local m="$SRC/moe_w4a8_a3" o="$OUT/moe_w4a8_a3"
  local abi
  abi="$(python3 -B -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')"
  echo "[build] bisheng moe_w4a8_a3 kernel (dav-2201, 20-AIC/40-AIV W4A8 MoE streaming INT4 NZ)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 \
    -I"$m" -I"$ASC_INC" -I"$ASC_INC/adv_api" -I"$ASCEND_HOME_PATH/include" \
    -c "$m/moe_stream_cube.asc" -o "$WORK/moe_stream_cube.o"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 \
    -I"$m" -I"$ASC_INC" -I"$ASC_INC/adv_api" -I"$ASCEND_HOME_PATH/include" \
    -c "$m/moe_ep_vector.asc" -o "$WORK/moe_ep_vector.o"
  g++ -fPIC -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    -c "$m/binding.cpp" -o "$WORK/moe_w4a8_a3_binding.o" "${HOST_INC[@]}"
  g++ -shared -Wl,-z,defs \
    "$WORK/moe_stream_cube.o" "$WORK/moe_ep_vector.o" "$WORK/moe_w4a8_a3_binding.o" \
    "${HOST_LIB[@]}" -L"$ASCEND_HOME_PATH/aarch64-linux/lib64" \
    -lascendc_runtime -lruntime -lprofapi -lmmpa -lunified_dlog -lc_sec -ldl \
    -Wl,-rpath,"$TORCH/lib:$NPU/lib:$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/aarch64-linux/lib64" \
    -o "$o/liblx_moe_w4a8_a3.so"
  echo "[build] OK moe_w4a8_a3 -> $o/liblx_moe_w4a8_a3.so"
}

build_ep8_a3() {
  local e2="$SRC/ep8_a2" e3="$SRC/ep8_a3" o="$OUT/ep8_a3" stage="$WORK/ep8_a3_src"
  mkdir -p "$stage/moe" "$stage/probes/w4a8"
  cp "$e2/moe/a3_kernels.asc" "$e2/moe/a3_stream.asc" "$e2/moe/a3_vector.asc" "$e2/moe/a3_nibbles.h" "$stage/moe/"
  cp "$e2/probes/w4a8/ep8gen.py" "$e2/probes/w4a8/ep8end.asc" "$e2/probes/w4a8/ep8_binding.cpp" "$stage/probes/w4a8/"
  cp "$e3/emit_a3.py" "$stage/"
  (cd "$stage" && python3 -B emit_a3.py)
  echo "[build] bisheng ep8_a3 kernels (dav-2201, hybrid_full20: T=6 24x192/20x256 cross-expert prefetch + T>=12 20-block grid)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared \
    -I"$stage/moe" -I"$ASC_INC" -I"$ASCEND_HOME_PATH/include" \
    "$stage/build/ep8_dispatch.asc" \
    "$stage/build/ep8_stream.asc" \
    "$stage/build/ep8_activate.asc" \
    "$stage/probes/w4a8/ep8end.asc" \
    -o "$o/libep8_a3.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  echo "[build] g++ ep8_binding.cpp -> ep8_a3_op.so"
  g++ -fPIC -O2 -std=c++20 -c "$stage/probes/w4a8/ep8_binding.cpp" -o "$WORK/ep8_a3_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/ep8_a3_op.so" "$WORK/ep8_a3_binding.o" -L"$o" -lep8_a3 \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK ep8_a3 -> $o/ep8_a3_op.so"
}

build_hop8_a3() {
  local h="$SRC/hop8_a3" o="$OUT/hop8_a3"
  echo "[build] bisheng hop8_a3 kernel (dav-2201, 8-way direct-write IPC P2P BF16 AllReduce + fused Add)"
  bisheng -x asc --npu-arch="$ARCH" -O3 -fPIC -std=c++17 -shared \
    -I"$ASC_INC" -I"$ASCEND_HOME_PATH/include" \
    "$h/hop8_a3.asc" \
    -o "$o/libhop8_a3_kernel.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  echo "[build] g++ hop8_a3 binding -> hop8_a3.so"
  g++ -fPIC -O2 -std=c++20 -c "$h/binding.cpp" -o "$WORK/hop8_a3_binding.o" "${HOST_INC[@]}"
  g++ -shared -o "$o/hop8_a3.so" "$WORK/hop8_a3_binding.o" -L"$o" -lhop8_a3_kernel \
    "${HOST_LIB[@]}" -Wl,-rpath,'$ORIGIN'
  echo "[build] OK hop8_a3 -> $o/hop8_a3.so"
}

IFS=',' read -r -a _TARGETS <<< "$ONLY"
for _t in "${_TARGETS[@]}"; do
  case "$_t" in
    all)          build_mhc; build_ep20; build_qb8; build_w8a8_nz; build_rope_scatter ;;
    mhc)          build_mhc ;;
    mhc_a3)       build_mhc_a3 ;;
    moe_w4a8_a3)  build_moe_w4a8_a3 ;;
    ep20)         build_ep20 ;;
    ep8_a3)       build_ep8_a3 ;;
    hop8_a3)      build_hop8_a3 ;;
    qb8)          build_qb8 ;;
    w8a8_nz)      build_w8a8_nz ;;
    rope_scatter) build_rope_scatter ;;
    *) echo "FATAL: A2_ONLY=$ONLY (未知目标 $_t；应为 all|mhc|mhc_a3|moe_w4a8_a3|ep20|ep8_a3|hop8_a3|qb8|w8a8_nz|rope_scatter 或逗号组合)" >&2; exit 2 ;;
  esac
done

echo "[build] ALL OK (only=$ONLY arch=$ARCH)"
ls -la "$OUT"/*/*.so
