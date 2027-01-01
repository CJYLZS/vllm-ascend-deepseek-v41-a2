#!/usr/bin/env bash
# Unified Multi-Topology Ascend A3 (910C / 9362, 16-Die/node) PD launcher for DeepSeek V4.1-Flash.
#
# Supported A3_TOPOLOGY modes (set in pd/cluster.a3.env or via env override):
#   1. dp2_tp8_ep16 (default, 2-Node 1P1D):
#      - P node (16 dies): DP4 x PCP4 x TP1 + EP  (ports 7100-7103), eager mode
#      - D node (16 dies): DP2 x TP8 + EP16       (ports 7100-7101), MC2 + moe_w4a8_a3 (MAX_M=384)
#   2. 2x_tp8_ep8 (2-Node 1P2D, low-concurrency fast decode + instance fault isolation):
#      - P node (16 dies): DP4 x PCP4 x TP1 + EP  (ports 7100-7103), eager mode
#      - D node (16 dies): 2 x independent (TP8 + EP8, DP=1) (ports 7100, 7101),
#                          AllGather + ep20_mid + rope_scatter_a2 + mhc_fuse_dq
#   3. single_node_1p1d (1-Node 1P1D, single 16-Die A3 server):
#      - P container (Dies 0..7):  PCP2 x TP4 + EP8 (port 7100), eager mode, MegaMoe(mc2=3) + BAT=8192 + lpt=4096
#      - D container (Dies 8..15): 1 x (TP8 + EP8, DP=1) (port 7102),
#                                  AllGather + ep20_mid + rope_scatter_a2 + mhc_fuse_dq
#
# Usage:
#   bash start-pd-a3.sh prepare        # build patched A3 source tree (BUILD_KERNELS=1 also compiles all 6 .so)
#   bash start-pd-a3.sh p | prefill    # start Prefill container
#   bash start-pd-a3.sh d | decode     # start Decode container
#   bash start-pd-a3.sh proxy          # start Load-Balance Proxy (CPU-only)
#   bash start-pd-a3.sh status         # show A3 PD containers and 16-die NPU HBM
#   bash start-pd-a3.sh stop           # stop A3 PD containers and wait for HBM drain
#
# Pass DRY_RUN=1 to print the generated docker run command without launching.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
ENV_FILE="${CLUSTER_ENV:-$HERE/pd/cluster.a3.env}"
ACTION="${1:-}"
shift || true

if [ -z "$ACTION" ]; then
  sed -n '2,25p' "$0" >&2
  exit 2
fi

if [ ! -f "$ENV_FILE" ]; then
  echo "FATAL: missing $ENV_FILE (copy $HERE/pd/cluster.a3.env.example to $ENV_FILE first)" >&2
  exit 2
fi

# Allow caller env override for A3_TOPOLOGY even when cluster.a3.env sets a default.
_CALLER_TOPOLOGY="${A3_TOPOLOGY:-}"

# shellcheck disable=SC1090
set -a
source "$ENV_FILE"
set +a

A3_TOPOLOGY="${_CALLER_TOPOLOGY:-${A3_TOPOLOGY:-dp2_tp8_ep16}}"
case "$A3_TOPOLOGY" in
  dp2_tp8_ep16|2x_tp8_ep8|single_node_1p1d) ;;
  *)
    echo "FATAL: unknown A3_TOPOLOGY='$A3_TOPOLOGY' (expected: dp2_tp8_ep16|2x_tp8_ep8|single_node_1p1d)" >&2
    exit 2
    ;;
esac

DRY_RUN="${DRY_RUN:-0}"
BUILD_KERNELS="${BUILD_KERNELS:-0}"
NIC_EFF="${PD_NIC:-$NIC_NAME}"
P_NAME="${P_NAME:-dsv41-a3-p}"
D_NAME="${D_NAME:-dsv41-a3-d}"
PROXY_NAME="${PROXY_NAME:-dsv41-a3-proxy}"

P_PORT_BASE="${P_PORT_BASE:-7100}"
D_PORT_BASE="${D_PORT_BASE:-7100}"
if [ "$A3_TOPOLOGY" = "single_node_1p1d" ] && [ "$D_PORT_BASE" = "$P_PORT_BASE" ]; then
  D_PORT_BASE="$((P_PORT_BASE + 2))"
fi

P_DP_RPC_PORT="${P_DP_RPC_PORT:-12321}"
D_DP_RPC_PORT="${D_DP_RPC_PORT:-12321}"
P_KV_PORT="${P_KV_PORT:-30000}"
D_KV_PORT="${D_KV_PORT:-30100}"
MC_TRANSFER_TIMEOUT="${MC_TRANSFER_TIMEOUT:-120000}"
MAXLEN="${MAXLEN:-1048576}"
KV_DTYPE="${KV_DTYPE:-int8_swa_bf16}"
SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash}"

build_davinci_args() {
  local start_dev="$1"
  local end_dev="$2"
  local i
  for i in $(seq "$start_dev" "$end_dev"); do
    printf '%s\n' "--device" "/dev/davinci${i}"
  done
  printf '%s\n' \
    "--device" "/dev/davinci_manager" \
    "--device" "/dev/devmm_svm" \
    "--device" "/dev/hisi_hdc"
}

build_driver_mounts() {
  printf '%s\n' \
    "-v" "/usr/local/dcmi:/usr/local/dcmi" \
    "-v" "/usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool" \
    "-v" "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi" \
    "-v" "/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64" \
    "-v" "/usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info" \
    "-v" "/etc/ascend_install.info:/etc/ascend_install.info" \
    "-v" "/etc/hccn.conf:/etc/hccn.conf"
}

build_opp_path() {
  local include_qli="$1"
  local parts=()
  if [ "$include_qli" = "1" ] && [ -n "${CUSTOM_OPP_QLI_V2:-}" ]; then
    parts+=("/workspace/custom_opp_qli_v2/vendors/custom_transformer")
  fi
  if [ -n "${CUSTOM_OPP_INT8KV:-}" ]; then
    parts+=("/workspace/custom_opp_int8kv/vendors/custom_transformer")
  fi
  parts+=("/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer")
  local IFS=":"
  echo "${parts[*]}"
}

case "$ACTION" in
  prepare)
    IMAGE="$IMAGE" SRC_DIR="$SRC_DIR" bash "$HERE/scripts/prepare-a3-tree.sh" "$@"
    if [ "$BUILD_KERNELS" = "1" ]; then
      echo "[a3-pd] Building all 8 A3 Decode AscendC kernels (mhc_a3, moe_w4a8_a3, ep20, ep8_a3, hop8_a3, qb8, w8a8_nz, rope_scatter) -> $A3_KERNELS_DIR"
      mkdir -p "$A3_KERNELS_DIR"
      BUILD_CMD=(
        docker run --rm --net=host
        -v "$SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend:ro"
        -v "$HERE/kernels/a2_decode:/workspace/kernels_src:ro"
        -v "$A3_KERNELS_DIR:/workspace/kernels_out:rw"
        -e "A2_ONLY=mhc_a3,moe_w4a8_a3,ep20,ep8_a3,hop8_a3,qb8,w8a8_nz,rope_scatter"
        "$IMAGE"
        bash /workspace/kernels_src/build.sh /workspace/kernels_out
      )
      if [ "$DRY_RUN" = "1" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${BUILD_CMD[@]}"; echo
        exit 0
      fi
      "${BUILD_CMD[@]}"
    fi
    ;;

  p|prefill)
    OPP_PATH="$(build_opp_path 0)"
    if [ "$A3_TOPOLOGY" = "single_node_1p1d" ]; then
      P_DEV_START=0
      P_DEV_END=7
      GEN_SCRIPT="$RUNTIME_ROOT/run_prefill_a3_8die.sh"
      P_SHARED_EXPERT_DP_EFF="${P_SHARED_EXPERT_DP:-true}"
      P_GPU_UTIL_EFF="${P_GPU_UTIL:-0.91}"
    else
      P_DP_SIZE=4
      P_DEV_START=0
      P_DEV_END=15
      GEN_SCRIPT="$RUNTIME_ROOT/run_prefill_a3.sh"
      P_GPU_UTIL_EFF="${P_GPU_UTIL:-0.90}"
    fi

    if [ "$DRY_RUN" != "1" ]; then
      mkdir -p "$RUNTIME_ROOT"
      if [ "$A3_TOPOLOGY" = "single_node_1p1d" ]; then
        cat > "$GEN_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

unset https_proxy http_proxy
export HCCL_IF_IP="$P_IP"
export GLOO_SOCKET_IFNAME="$NIC_EFF"
export TP_SOCKET_IFNAME="$NIC_EFF"
export HCCL_SOCKET_IFNAME="$NIC_EFF"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_EXEC_TIMEOUT=3600
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export PYTHONHASHSEED=0
export ASCEND_CUSTOM_OPP_PATH="$OPP_PATH"
export MC_TRANSFER_TIMEOUT="$MC_TRANSFER_TIMEOUT"

# Keep Decode-only AscendC kernels disabled on Prefill
export DSV41_OPT_ASYNC_DEV_META=0
export DSV41_OPT_EP8_MOE=0
export DSV41_OPT_EP8_FORCE_ALLGATHER=0
export DSV41_OPT_MHC=0
export DSV41_OPT_QB8=0
export DSV41_OPT_W8A8_NZ=0
export DSV41_OPT_MOE_W4A8_A3=0
export DSV41_OPT_ROPE_SCATTER_A2=0
export DSV41_OPT_MOE_INIT_REUSE_DQ=0
export DSV41_OPT_HOP8_AR=0
export DSV41_OPT_HOP8_FUSE_ADD=0

if [ "${P_KV_OFFLOAD:-0}" = "1" ]; then
  export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-/data/config/mmc-local.conf}"
  export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}:/usr/local/lib/"
  KV_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"$P_KV_PORT","engine_id":"0","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"$P_KV_PORT"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":true}}]}}'
else
  KV_CONFIG='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"$P_KV_PORT","engine_id":"0"}'
fi

KV_ARGS=()
if [ "$KV_DTYPE" != "auto" ]; then
  KV_ARGS+=(--kv-cache-dtype "$KV_DTYPE")
fi

# 8-Die Prefill: PCP2 x TP4 + EP8 on Dies 0..7 (port $P_PORT_BASE)
export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
exec vllm serve "$MODEL" \\
  --host 0.0.0.0 \\
  --port "$P_PORT_BASE" \\
  --tensor-parallel-size 4 \\
  --prefill-context-parallel-size 2 \\
  --enable-expert-parallel \\
  --default-chat-template-kwargs '{"enable_thinking": false}' \\
  --seed 1024 \\
  --served-model-name "$SERVED_NAME" \\
  --max-model-len "$MAXLEN" \\
  --max-num-batched-tokens "${P_MAX_NUM_BATCHED_TOKENS:-8192}" \\
  --long-prefill-token-threshold "${P_LONG_PREFILL_THRESHOLD:-4096}" \\
  --max-num-seqs "${P_MAX_NUM_SEQS:-16}" \\
  --speculative-config '{"num_speculative_tokens": 5, "method": "dspark"}' \\
  --trust-remote-code \\
  --block-size 128 \\
  "\${KV_ARGS[@]}" \\
  --tokenizer-mode deepseek_v41 \\
  --reasoning-parser deepseek_v41 \\
  --tool-call-parser deepseek_v41 \\
  --enable-auto-tool-choice \\
  --safetensors-load-strategy lazy \\
  --gpu-memory-utilization "$P_GPU_UTIL_EFF" \\
  --quantization ascend \\
  --enforce-eager \\
  --swa-bounded-replay \\
  --enable-prefix-caching \\
  --enable-chunked-prefill \\
  --enable-prompt-tokens-details \\
  --engram-config '{"cpu_offload": true}' \\
  --additional-config '{"enable_cpu_binding": true, "weight_nz_mode": 2, "enable_fused_mc2": 3, "enable_flashcomm1": false, "multistream_overlap_shared_expert": false, "enable_shared_expert_dp": $P_SHARED_EXPERT_DP_EFF, "enable_pcp_o_proj_weight_sharding": false}' \\
  --kv-transfer-config "\$KV_CONFIG"
EOF
      else
        cat > "$GEN_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

unset https_proxy http_proxy
export HCCL_IF_IP="$P_IP"
export GLOO_SOCKET_IFNAME="$NIC_EFF"
export TP_SOCKET_IFNAME="$NIC_EFF"
export HCCL_SOCKET_IFNAME="$NIC_EFF"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_EXEC_TIMEOUT=3600
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export PYTHONHASHSEED=0
export ASCEND_CUSTOM_OPP_PATH="$OPP_PATH"
export MC_TRANSFER_TIMEOUT="$MC_TRANSFER_TIMEOUT"

# Keep Decode-only AscendC kernels disabled on Prefill
export DSV41_OPT_ASYNC_DEV_META=0
export DSV41_OPT_EP8_MOE=0
export DSV41_OPT_EP8_FORCE_ALLGATHER=0
export DSV41_OPT_MHC=0
export DSV41_OPT_QB8=0
export DSV41_OPT_W8A8_NZ=0
export DSV41_OPT_MOE_W4A8_A3=0
export DSV41_OPT_ROPE_SCATTER_A2=0
export DSV41_OPT_MOE_INIT_REUSE_DQ=0
export DSV41_OPT_HOP8_AR=0
export DSV41_OPT_HOP8_FUSE_ADD=0

if [ "${P_KV_OFFLOAD:-0}" = "1" ]; then
  export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-/data/config/mmc-local.conf}"
  export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}:/usr/local/lib/"
  KV_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"$P_KV_PORT","engine_id":"0","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"$P_KV_PORT"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":true}}]}}'
else
  KV_CONFIG='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"$P_KV_PORT","engine_id":"0"}'
fi

KV_ARGS=()
if [ "$KV_DTYPE" != "auto" ]; then
  KV_ARGS+=(--kv-cache-dtype "$KV_DTYPE")
fi

# DP${P_DP_SIZE} x PCP4 x TP1 + EP on ports $P_PORT_BASE .. $((P_PORT_BASE + P_DP_SIZE - 1))
for local_rank in \$(seq 0 $((P_DP_SIZE - 1))); do
  export ASCEND_RT_VISIBLE_DEVICES="\$((local_rank * 4)),\$((local_rank * 4 + 1)),\$((local_rank * 4 + 2)),\$((local_rank * 4 + 3))"
  vllm serve "$MODEL" \\
    --host 0.0.0.0 \\
    --port "\$(( $P_PORT_BASE + local_rank ))" \\
    --data-parallel-size "$P_DP_SIZE" \\
    --data-parallel-rank "\$local_rank" \\
    --data-parallel-address "$P_IP" \\
    --data-parallel-rpc-port "$P_DP_RPC_PORT" \\
    --tensor-parallel-size 1 \\
    --prefill-context-parallel-size 4 \\
    --enable-expert-parallel \\
    --default-chat-template-kwargs '{"enable_thinking": false}' \\
    --seed 1024 \\
    --served-model-name "$SERVED_NAME" \\
    --max-model-len "$MAXLEN" \\
    --max-num-batched-tokens "${P_MAX_NUM_BATCHED_TOKENS:-8192}" \\
    --long-prefill-token-threshold "${P_LONG_PREFILL_THRESHOLD:-4096}" \\
    --max-num-seqs "${P_MAX_NUM_SEQS:-16}" \\
    --speculative-config '{"num_speculative_tokens": 5, "method": "dspark"}' \\
    --trust-remote-code \\
    --block-size 128 \\
    "\${KV_ARGS[@]}" \\
    --tokenizer-mode deepseek_v41 \\
    --reasoning-parser deepseek_v41 \\
    --tool-call-parser deepseek_v41 \\
    --enable-auto-tool-choice \\
    --safetensors-load-strategy lazy \\
    --gpu-memory-utilization "$P_GPU_UTIL_EFF" \\
    --quantization ascend \\
    --enforce-eager \\
    --swa-bounded-replay \\
    --enable-prefix-caching \\
    --enable-chunked-prefill \\
    --enable-prompt-tokens-details \\
    --engram-config '{"cpu_offload": true, "dp_shared_memory": true}' \\
    --additional-config '{"enable_cpu_binding": true, "weight_nz_mode": 2, "enable_fused_mc2": 3, "enable_flashcomm1": false, "multistream_overlap_shared_expert": false, "enable_shared_expert_dp": true, "enable_pcp_o_proj_weight_sharding": false}' \\
    --kv-transfer-config "\$KV_CONFIG" &
  sleep 3
done
wait
EOF
      fi
      chmod +x "$GEN_SCRIPT"
    fi

    mapfile -t DEV_ARGS < <(build_davinci_args "$P_DEV_START" "$P_DEV_END")
    mapfile -t DRV_MOUNTS < <(build_driver_mounts)
    CMD=(
      docker run -d --name "$P_NAME"
      --net=host --ipc=host --privileged
      "${DEV_ARGS[@]}"
      "${DRV_MOUNTS[@]}"
      -v "$MODEL:$MODEL:ro"
      -v "$RUNTIME_ROOT:$RUNTIME_ROOT:rw"
      -v "$SRC_DIR/vllm:/vllm-workspace/vllm:ro"
      -v "$SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend:ro"
    )
    [ -n "${CUSTOM_OPP_INT8KV:-}" ] && CMD+=(-v "$CUSTOM_OPP_INT8KV:/workspace/custom_opp_int8kv:ro")
    if [ "${P_KV_OFFLOAD:-0}" = "1" ] && [ -n "${MMC_LOCAL_CONFIG_PATH:-}" ]; then
      CMD+=(-v "$(dirname "$MMC_LOCAL_CONFIG_PATH"):$(dirname "$MMC_LOCAL_CONFIG_PATH"):ro")
    fi
    if [ "${P_KV_OFFLOAD:-0}" = "1" ] && [ -n "${MMC_STARTUP_SCRIPT:-}" ]; then
      CMD+=(-v "$(dirname "$MMC_STARTUP_SCRIPT"):$(dirname "$MMC_STARTUP_SCRIPT"):ro")
      CMD+=("$IMAGE" bash -c "sh '$MMC_STARTUP_SCRIPT' > /dev/null 2>&1 & exec bash '$GEN_SCRIPT'")
    else
      CMD+=("$IMAGE" bash "$GEN_SCRIPT")
    fi

    if [ "$DRY_RUN" = "1" ]; then
      printf 'DRY_RUN:'; printf ' %q' "${CMD[@]}"; echo
      exit 0
    fi
    docker rm -f "$P_NAME" >/dev/null 2>&1 || true
    "${CMD[@]}"
    echo "[a3-pd] Prefill started ($P_NAME, topology=$A3_TOPOLOGY): DP${P_DP_SIZE} x PCP4 x TP1 + EP on $P_IP:$P_PORT_BASE..$((P_PORT_BASE + P_DP_SIZE - 1))"
    ;;

  d|decode)
    OPP_PATH="$(build_opp_path 1)"
    if [ "$A3_TOPOLOGY" = "single_node_1p1d" ]; then
      D_DEV_START=8
      D_DEV_END=15
      GEN_SCRIPT="$RUNTIME_ROOT/run_decode_a3_single_ep8.sh"
    elif [ "$A3_TOPOLOGY" = "2x_tp8_ep8" ]; then
      D_DEV_START=0
      D_DEV_END=15
      GEN_SCRIPT="$RUNTIME_ROOT/run_decode_a3_2xep8.sh"
    else
      D_DEV_START=0
      D_DEV_END=15
      GEN_SCRIPT="$RUNTIME_ROOT/run_decode_a3.sh"
    fi

    if [ "$DRY_RUN" != "1" ]; then
      mkdir -p "$RUNTIME_ROOT" "$CACHE_DIR/static_kernel_op_cache"
      if [ "$A3_TOPOLOGY" = "dp2_tp8_ep16" ]; then
        mkdir -p "$CACHE_DIR/vllm_cache" "$CACHE_DIR/static_kernel_work"
        cat > "$GEN_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

unset https_proxy http_proxy VLLM_DISABLE_COMPILE_CACHE
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_IP="$D_IP"
export GLOO_SOCKET_IFNAME="$NIC_EFF"
export TP_SOCKET_IFNAME="$NIC_EFF"
export HCCL_SOCKET_IFNAME="$NIC_EFF"
export HCCL_EXEC_TIMEOUT=3600
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export PYTHONHASHSEED=0

export VLLM_CACHE_ROOT="$CACHE_DIR/vllm_cache"
export VLLM_ASCEND_STATIC_KERNEL_OP_CACHE=1
export VLLM_ASCEND_STATIC_KERNEL_OP_CACHE_DIR="$CACHE_DIR/static_kernel_op_cache"
mkdir -p "$CACHE_DIR/static_kernel_work" "$CACHE_DIR/vllm_cache" "$CACHE_DIR/static_kernel_op_cache"
cd "$CACHE_DIR/static_kernel_work"

export ASCEND_CUSTOM_OPP_PATH="$OPP_PATH"
export MC_TRANSFER_TIMEOUT="$MC_TRANSFER_TIMEOUT"

# A3 Decode (DP2xTP8+EP16) 20-AIC/40-AIV AscendC kernels (Round-4b verified defaults)
export DSV41_OPT_ASYNC_DEV_META=0
export DSV41_OPT_EP8_MOE=0
export DSV41_OPT_EP8_FORCE_ALLGATHER=0
export DSV41_OPT_ROPE_SCATTER_A2=0
export DSV41_OPT_MOE_INIT_REUSE_DQ=0
export DSV41_OPT_HOP8_AR=0
export DSV41_OPT_HOP8_FUSE_ADD=0

export DSV41_OPT_MHC="${DSV41_OPT_MHC:-1}"
export DSV41_OPT_REPLAY_SMLA_DEDUP="${DSV41_OPT_REPLAY_SMLA_DEDUP:-1}"
export DSV41_OPT_MHC_MAX_M="${DSV41_OPT_MHC_MAX_M:-192}"
export DSV41_OPT_MHC_CAPTURE_MAX_M="${DSV41_OPT_MHC_CAPTURE_MAX_M:-96}"
export DSV41_OPT_MHC_FUSE_DQ=0
export DSV41_OPT_MHC_FUSE_GATE="${DSV41_OPT_MHC_FUSE_GATE:-1}"
export DSV41_OPT_MHC_GATE_MAX_M="${DSV41_OPT_MHC_GATE_MAX_M:-96}"
export DSV41_OPT_MHC_SO="$A3_KERNELS_DIR/mhc_a3/mhc_a3.so"

export DSV41_OPT_QB8="${DSV41_OPT_QB8:-1}"
export DSV41_OPT_QB8_MODE="${DSV41_OPT_QB8_MODE:-6}"
export DSV41_OPT_QB8_MAX_M="${DSV41_OPT_QB8_MAX_M:-192}"
export DSV41_OPT_QB8_SO="$A3_KERNELS_DIR/qkv_a2/qkv910.so"

export DSV41_OPT_W8A8_NZ="${DSV41_OPT_W8A8_NZ:-1}"
export DSV41_OPT_W8NZ_SD_MAX_M="${DSV41_OPT_W8NZ_SD_MAX_M:-192}"
export DSV41_OPT_W8NZ_SGU_MAX_M="${DSV41_OPT_W8NZ_SGU_MAX_M:-0}"
export DSV41_OPT_W8A8_NZ_SO="$A3_KERNELS_DIR/w8a8_nz/lx_w8a8_nz.so"

export DSV41_OPT_MOE_W4A8_A3="${DSV41_OPT_MOE_W4A8_A3:-1}"
export DSV41_OPT_MOE_W4A8_A3_SO="$A3_KERNELS_DIR/moe_w4a8_a3/liblx_moe_w4a8_a3.so"
export DSV41_OPT_MOE_W4A8_A3_MAX_M="${DSV41_OPT_MOE_W4A8_A3_MAX_M:-384}"
export DSV41_OPT_MOE_W4A8_A3_UP_TILE="${DSV41_OPT_MOE_W4A8_A3_UP_TILE:-256}"
export DSV41_OPT_MOE_W4A8_A3_UP_SCHED="${DSV41_OPT_MOE_W4A8_A3_UP_SCHED:-2}"
export DSV41_OPT_MOE_W4A8_A3_DOWN_TILE="${DSV41_OPT_MOE_W4A8_A3_DOWN_TILE:-256}"
export DSV41_OPT_MOE_W4A8_A3_DOWN_SCHED="${DSV41_OPT_MOE_W4A8_A3_DOWN_SCHED:-4}"
export DSV41_OPT_MARKERS_LOG="$RUNTIME_ROOT/dsv41_a3_ep16_markers.log"

export VLLM_ASCEND_V41_A3_ASYNC_METADATA="${VLLM_ASCEND_V41_A3_ASYNC_METADATA:-1}"
export VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX="${VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX:-1}"

# series.a3.conf + 0023 Triton Decode switches
export VLLM_ASCEND_V41_TRITON_SLOT_MAPPING=1
export VLLM_ASCEND_V41_MOE_MASK_RANGE=1
export VLLM_ASCEND_V41_QLI_NO_CANDIDATE=1
export VLLM_ASCEND_V41_ENGRAM_WKV_TP=1
export VLLM_ASCEND_V41_TRITON_ROPE_SCATTER=0

if [ "${D_KV_OFFLOAD:-0}" = "1" ]; then
  export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-/data/config/mmc-local.conf}"
  export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}:/usr/local/lib/"
  KV_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"$D_KV_PORT","engine_id":"1","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"$D_KV_PORT"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]}}'
else
  KV_CONFIG='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"$D_KV_PORT","engine_id":"1"}'
fi

KV_ARGS=()
if [ "$KV_DTYPE" != "auto" ]; then
  KV_ARGS+=(--kv-cache-dtype "$KV_DTYPE")
fi

# 16 dies -> DP2 x TP8 + EP16 on ports $D_PORT_BASE .. $((D_PORT_BASE + 1))
for local_rank in 0 1; do
  if [ "\$local_rank" = "0" ]; then
    export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
  else
    export ASCEND_RT_VISIBLE_DEVICES="8,9,10,11,12,13,14,15"
  fi
  vllm serve "$MODEL" \\
    --host 0.0.0.0 \\
    --port "\$(( $D_PORT_BASE + local_rank ))" \\
    --data-parallel-size 2 \\
    --data-parallel-rank "\$local_rank" \\
    --data-parallel-address "$D_IP" \\
    --data-parallel-rpc-port "$D_DP_RPC_PORT" \\
    --tensor-parallel-size 8 \\
    --prefill-context-parallel-size 1 \\
    --enable-expert-parallel \\
    --default-chat-template-kwargs '{"enable_thinking": false}' \\
    --seed 1024 \\
    --served-model-name "$SERVED_NAME" \\
    --max-model-len "$MAXLEN" \\
    --max-num-batched-tokens "${D_MAX_NUM_BATCHED_TOKENS:-512}" \\
    --max-num-seqs "${D_MAX_NUM_SEQS:-64}" \\
    --async-scheduling \\
    --block-size 128 \\
    "\${KV_ARGS[@]}" \\
    --no-enable-prefix-caching \\
    --no-swa-bounded-replay \\
    --trust-remote-code \\
    --tokenizer-mode deepseek_v41 \\
    --reasoning-parser deepseek_v41 \\
    --tool-call-parser deepseek_v41 \\
    --enable-auto-tool-choice \\
    --safetensors-load-strategy lazy \\
    --gpu-memory-utilization "${D_GPU_UTIL:-0.95}" \\
    --quantization ascend \\
    --speculative-config '{"num_speculative_tokens": 5, "method": "dspark"}' \\
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [6, 12, 24, 48, 96, 192]}' \\
    --engram-config '{"cpu_offload": true, "dp_shared_memory": true}' \\
    --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": false, "enable_static_kernel": true}, "enable_cpu_binding": true, "weight_nz_mode": 2, "recompute_scheduler_enable": true, "enable_fused_mc2": 0, "enable_shared_expert_dp": false, "multistream_overlap_shared_expert": true, "multistream_dsv4_dsa_overlap": false, "multistream_engram_overlap": false}' \\
    --kv-transfer-config "\$KV_CONFIG" &
  sleep 3
done
wait
EOF
      else
        # 2x_tp8_ep8 (2 independent TP8+EP8 instances) or single_node_1p1d (1 TP8+EP8 instance on Dies 8..15)
        mkdir -p "$CACHE_DIR/vllm_cache_ep8" "$CACHE_DIR/static_kernel_work_ep8_0" "$CACHE_DIR/static_kernel_work_ep8_1"
        if [ "$A3_TOPOLOGY" = "2x_tp8_ep8" ]; then
          INST_LIST="0 1"
        else
          INST_LIST="0"
        fi
        cat > "$GEN_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

unset https_proxy http_proxy VLLM_DISABLE_COMPILE_CACHE
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_IF_IP="$D_IP"
export GLOO_SOCKET_IFNAME="$NIC_EFF"
export TP_SOCKET_IFNAME="$NIC_EFF"
export HCCL_SOCKET_IFNAME="$NIC_EFF"
export HCCL_EXEC_TIMEOUT=3600
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export PYTHONHASHSEED=0

export VLLM_CACHE_ROOT="$CACHE_DIR/vllm_cache_ep8"
export VLLM_ASCEND_STATIC_KERNEL_OP_CACHE=1
export VLLM_ASCEND_STATIC_KERNEL_OP_CACHE_DIR="$CACHE_DIR/static_kernel_op_cache"
mkdir -p "$CACHE_DIR/static_kernel_work_ep8_0" "$CACHE_DIR/static_kernel_work_ep8_1" "$CACHE_DIR/vllm_cache_ep8" "$CACHE_DIR/static_kernel_op_cache"

export ASCEND_CUSTOM_OPP_PATH="$OPP_PATH"
export MC_TRANSFER_TIMEOUT="$MC_TRANSFER_TIMEOUT"

# A3 Decode (TP8+EP8, DP=1) full-stack AscendC kernels:
# AllGather + ep8_a3 hybrid_full20 (E=48, T<=48) + hop8_a3 IPC AllReduce/FuseAdd (M<=24) + rope_scatter_a2 + mhc_a3 V8 + qb8 + w8a8_nz
export DSV41_OPT_ASYNC_DEV_META=0
export DSV41_OPT_EP8_MOE="${DSV41_OPT_EP8_MOE:-1}"
export DSV41_OPT_EP8_MAX_T="${DSV41_OPT_EP8_MAX_T:-48}"
export DSV41_OPT_EP8_SO="$A3_KERNELS_DIR/ep8_a3/ep8_a3_op.so"
export DSV41_OPT_EP8_FORCE_ALLGATHER="${DSV41_OPT_EP8_FORCE_ALLGATHER:-1}"
export DSV41_OPT_HOP8_AR="${DSV41_OPT_HOP8_AR:-1}"
export DSV41_OPT_HOP8_MAX_M="${DSV41_OPT_HOP8_MAX_M:-24}"
export DSV41_OPT_HOP8_FUSE_ADD="${DSV41_OPT_HOP8_FUSE_ADD:-1}"
export DSV41_OPT_HOP8_SO="$A3_KERNELS_DIR/hop8_a3/hop8_a3.so"
export DSV41_OPT_ROPE_SCATTER_A2="${DSV41_OPT_ROPE_SCATTER_A2:-1}"
export DSV41_OPT_ROPE_MAX_M="${DSV41_OPT_ROPE_MAX_M:-192}"
export DSV41_OPT_ROPE_SCATTER_A2_SO="$A3_KERNELS_DIR/rope_scatter_a2/lx_rope_scatter.so"
export DSV41_OPT_MOE_INIT_REUSE_DQ="${DSV41_OPT_MOE_INIT_REUSE_DQ:-1}"
export DSV41_OPT_MOE_W4A8_A3=0

export DSV41_OPT_MHC="${DSV41_OPT_MHC:-1}"
export DSV41_OPT_REPLAY_SMLA_DEDUP="${DSV41_OPT_REPLAY_SMLA_DEDUP:-1}"
export DSV41_OPT_MHC_MAX_M="${DSV41_OPT_MHC_MAX_M:-192}"
export DSV41_OPT_MHC_CAPTURE_MAX_M="${DSV41_OPT_MHC_CAPTURE_MAX_M:-96}"
export DSV41_OPT_MHC_FUSE_DQ="${DSV41_OPT_MHC_FUSE_DQ:-1}"
export DSV41_OPT_MHC_FUSE_GATE="${DSV41_OPT_MHC_FUSE_GATE:-1}"
export DSV41_OPT_MHC_GATE_MAX_M="${DSV41_OPT_MHC_GATE_MAX_M:-96}"
export DSV41_OPT_MHC_SO="$A3_KERNELS_DIR/mhc_a3/mhc_a3.so"

export DSV41_OPT_QB8="${DSV41_OPT_QB8:-1}"
export DSV41_OPT_QB8_MODE="${DSV41_OPT_QB8_MODE:-6}"
export DSV41_OPT_QB8_MAX_M="${DSV41_OPT_QB8_MAX_M:-192}"
export DSV41_OPT_QB8_SO="$A3_KERNELS_DIR/qkv_a2/qkv910.so"

export DSV41_OPT_W8A8_NZ="${DSV41_OPT_W8A8_NZ:-1}"
export DSV41_OPT_W8NZ_SD_MAX_M="${DSV41_OPT_W8NZ_SD_MAX_M:-192}"
export DSV41_OPT_W8NZ_SGU_MAX_M="${DSV41_OPT_W8NZ_SGU_MAX_M:-0}"
export DSV41_OPT_W8A8_NZ_SO="$A3_KERNELS_DIR/w8a8_nz/lx_w8a8_nz.so"
export DSV41_OPT_MARKERS_LOG="$RUNTIME_ROOT/dsv41_a3_ep8_markers.log"

export VLLM_ASCEND_V41_A3_ASYNC_METADATA="${VLLM_ASCEND_V41_A3_ASYNC_METADATA:-1}"
export VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX="${VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX:-1}"

export VLLM_ASCEND_V41_TRITON_SLOT_MAPPING=1
export VLLM_ASCEND_V41_MOE_MASK_RANGE=1
export VLLM_ASCEND_V41_QLI_NO_CANDIDATE=1
export VLLM_ASCEND_V41_ENGRAM_WKV_TP=1
export VLLM_ASCEND_V41_TRITON_ROPE_SCATTER=0

if [ "${D_KV_OFFLOAD:-0}" = "1" ]; then
  export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-/data/config/mmc-local.conf}"
  export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}:/usr/local/lib/"
fi

KV_ARGS=()
if [ "$KV_DTYPE" != "auto" ]; then
  KV_ARGS+=(--kv-cache-dtype "$KV_DTYPE")
fi

for inst in $INST_LIST; do
  if [ "$A3_TOPOLOGY" = "single_node_1p1d" ]; then
    DEVS="8,9,10,11,12,13,14,15"
    PORT="$D_PORT_BASE"
    KV_PORT="$D_KV_PORT"
    ENG_ID="1"
    WORKDIR="$CACHE_DIR/static_kernel_work_ep8_0"
  elif [ "\$inst" = "0" ]; then
    DEVS="0,1,2,3,4,5,6,7"
    PORT="$D_PORT_BASE"
    KV_PORT="$D_KV_PORT"
    ENG_ID="1"
    WORKDIR="$CACHE_DIR/static_kernel_work_ep8_0"
  else
    DEVS="8,9,10,11,12,13,14,15"
    PORT="$((D_PORT_BASE + 1))"
    KV_PORT="$((D_KV_PORT + 1))"
    ENG_ID="2"
    WORKDIR="$CACHE_DIR/static_kernel_work_ep8_1"
  fi

  if [ "${D_KV_OFFLOAD:-0}" = "1" ]; then
    KV_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"'"\$KV_PORT"'","engine_id":"'"\$ENG_ID"'","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"'"\$KV_PORT"'"},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]}}'
  else
    KV_CONFIG='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"'"\$KV_PORT"'","engine_id":"'"\$ENG_ID"'"}'
  fi

  (
    cd "\$WORKDIR"
    export ASCEND_RT_VISIBLE_DEVICES="\$DEVS"
    exec vllm serve "$MODEL" \\
      --host 0.0.0.0 \\
      --port "\$PORT" \\
      --tensor-parallel-size 8 \\
      --prefill-context-parallel-size 1 \\
      --enable-expert-parallel \\
      --default-chat-template-kwargs '{"enable_thinking": false}' \\
      --seed 1024 \\
      --served-model-name "$SERVED_NAME" \\
      --max-model-len "$MAXLEN" \\
      --max-num-batched-tokens "${D_MAX_NUM_BATCHED_TOKENS:-512}" \\
      --max-num-seqs "${D_MAX_NUM_SEQS:-64}" \\
      --async-scheduling \\
      --block-size 128 \\
      "\${KV_ARGS[@]}" \\
      --no-enable-prefix-caching \\
      --no-swa-bounded-replay \\
      --trust-remote-code \\
      --tokenizer-mode deepseek_v41 \\
      --reasoning-parser deepseek_v41 \\
      --tool-call-parser deepseek_v41 \\
      --enable-auto-tool-choice \\
      --safetensors-load-strategy lazy \\
      --gpu-memory-utilization "${D_GPU_UTIL:-0.95}" \\
      --quantization ascend \\
      --speculative-config '{"num_speculative_tokens": 5, "method": "dspark"}' \\
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [6, 12, 24, 48, 96, 192]}' \\
      --engram-config '{"cpu_offload": true}' \\
      --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": false, "enable_static_kernel": true}, "enable_cpu_binding": true, "weight_nz_mode": 2, "recompute_scheduler_enable": true, "enable_fused_mc2": 0, "enable_shared_expert_dp": false, "multistream_overlap_shared_expert": true, "multistream_dsv4_dsa_overlap": false, "multistream_engram_overlap": false}' \\
      --kv-transfer-config "\$KV_CONFIG"
  ) &
  sleep 5
done
wait
EOF
      fi
      chmod +x "$GEN_SCRIPT"
    fi

    mapfile -t DEV_ARGS < <(build_davinci_args "$D_DEV_START" "$D_DEV_END")
    mapfile -t DRV_MOUNTS < <(build_driver_mounts)
    CMD=(
      docker run -d --name "$D_NAME"
      --net=host --ipc=host --privileged
      "${DEV_ARGS[@]}"
      "${DRV_MOUNTS[@]}"
      -v "$MODEL:$MODEL:ro"
      -v "$RUNTIME_ROOT:$RUNTIME_ROOT:rw"
      -v "$CACHE_DIR:$CACHE_DIR:rw"
      -v "$SRC_DIR/vllm:/vllm-workspace/vllm:ro"
      -v "$SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend:ro"
    )
    [ -d "${A3_KERNELS_DIR:-}" ] && CMD+=(-v "$A3_KERNELS_DIR:$A3_KERNELS_DIR:ro")
    [ -n "${CUSTOM_OPP_INT8KV:-}" ] && CMD+=(-v "$CUSTOM_OPP_INT8KV:/workspace/custom_opp_int8kv:ro")
    [ -n "${CUSTOM_OPP_QLI_V2:-}" ] && CMD+=(-v "$CUSTOM_OPP_QLI_V2:/workspace/custom_opp_qli_v2:ro")
    if [ "${D_KV_OFFLOAD:-0}" = "1" ] && [ -n "${MMC_LOCAL_CONFIG_PATH:-}" ]; then
      CMD+=(-v "$(dirname "$MMC_LOCAL_CONFIG_PATH"):$(dirname "$MMC_LOCAL_CONFIG_PATH"):ro")
    fi
    if [ "${D_KV_OFFLOAD:-0}" = "1" ] && [ -n "${MMC_STARTUP_SCRIPT:-}" ]; then
      CMD+=(-v "$(dirname "$MMC_STARTUP_SCRIPT"):$(dirname "$MMC_STARTUP_SCRIPT"):ro")
      CMD+=("$IMAGE" bash -c "sh '$MMC_STARTUP_SCRIPT' > /dev/null 2>&1 & exec bash '$GEN_SCRIPT'")
    else
      CMD+=("$IMAGE" bash "$GEN_SCRIPT")
    fi

    if [ "$DRY_RUN" = "1" ]; then
      printf 'DRY_RUN:'; printf ' %q' "${CMD[@]}"; echo
      exit 0
    fi
    docker rm -f "$D_NAME" >/dev/null 2>&1 || true
    "${CMD[@]}"
    if [ "$A3_TOPOLOGY" = "single_node_1p1d" ]; then
      echo "[a3-pd] Decode started ($D_NAME, topology=single_node_1p1d): 1 x (TP8 + EP8, Dies 8..15) on $D_IP:$D_PORT_BASE"
    elif [ "$A3_TOPOLOGY" = "2x_tp8_ep8" ]; then
      echo "[a3-pd] Decode started ($D_NAME, topology=2x_tp8_ep8): 2 x independent (TP8 + EP8) on $D_IP:$D_PORT_BASE..$((D_PORT_BASE + 1))"
    else
      echo "[a3-pd] Decode started ($D_NAME, topology=dp2_tp8_ep16): DP2 x TP8 + EP16 on $D_IP:$D_PORT_BASE..$((D_PORT_BASE + 1))"
    fi
    ;;

  proxy)
    PROXY_SCRIPT="/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
    PROXY_LOG_DIR="$RUNTIME_ROOT/$PROXY_NAME"
    if [ "$A3_TOPOLOGY" = "single_node_1p1d" ]; then
      P_HOSTS=("$P_IP")
      P_PORTS=("$P_PORT_BASE")
      D_HOSTS=("$D_IP")
      D_PORTS=("$D_PORT_BASE")
    else
      P_HOSTS=("$P_IP" "$P_IP" "$P_IP" "$P_IP")
      P_PORTS=("$P_PORT_BASE" "$((P_PORT_BASE + 1))" "$((P_PORT_BASE + 2))" "$((P_PORT_BASE + 3))")
      D_HOSTS=("$D_IP" "$D_IP")
      D_PORTS=("$D_PORT_BASE" "$((D_PORT_BASE + 1))")
    fi

    PROXY_ARGS=(
      --name "$PROXY_NAME" --network host --restart unless-stopped
      --security-opt seccomp=unconfined
      -v "$PROXY_LOG_DIR:/workspace/logs:rw"
      -v "$SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend:ro"
      --entrypoint python3 "$IMAGE"
      "$PROXY_SCRIPT"
      --host 0.0.0.0
      --port "${PROXY_PORT:-8000}"
      --workers "${PROXY_WORKERS:-4}"
      --prefiller-hosts "${P_HOSTS[@]}"
      --prefiller-ports "${P_PORTS[@]}"
      --decoder-hosts "${D_HOSTS[@]}"
      --decoder-ports "${D_PORTS[@]}"
      "$@"
    )
    if [ "$DRY_RUN" = "1" ]; then
      printf 'DRY_RUN: docker run -d'; printf ' %q' "${PROXY_ARGS[@]}"; echo
      exit 0
    fi
    mkdir -p "$PROXY_LOG_DIR"
    docker rm -f "$PROXY_NAME" >/dev/null 2>&1 || true
    docker run -d "${PROXY_ARGS[@]}"
    echo "[a3-pd] Proxy started ($PROXY_NAME, topology=$A3_TOPOLOGY) listening on 0.0.0.0:${PROXY_PORT:-8000}"
    echo "[a3-pd]   Prefillers: ${P_HOSTS[*]} ports ${P_PORTS[*]}"
    echo "[a3-pd]   Decoders:   ${D_HOSTS[*]} ports ${D_PORTS[*]}"
    ;;

  status)
    docker ps -a --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' | grep -E "NAMES|${P_NAME}|${D_NAME}|${PROXY_NAME}" || true
    if command -v npu-smi >/dev/null 2>&1; then
      npu-smi info | grep -E '910|65536' || true
    fi
    ;;

  stop)
    for cname in "$P_NAME" "$D_NAME" "$PROXY_NAME"; do
      if docker ps -a --format '{{.Names}}' | grep -qx "$cname"; then
        echo "[a3-pd] Stopping $cname..."
        docker rm -f "$cname" >/dev/null 2>&1 || true
      fi
    done
    if command -v npu-smi >/dev/null 2>&1; then
      echo "[a3-pd] Waiting for 16-die NPU HBM to drain (<5000 MiB)..."
      for i in $(seq 1 15); do
        sleep 2
        max_hbm="$(npu-smi info | awk '/65536/{print $(NF-2)}' | tr -d '/' | sort -n | tail -n 1)"
        max_hbm="${max_hbm:-0}"
        echo "  t=$((i*2))s max_hbm=${max_hbm}MiB"
        if [ "$max_hbm" -lt 5000 ]; then
          echo "[a3-pd] NPU HBM drained cleanly."
          break
        fi
      done
    fi
    ;;

  *)
    echo "FATAL: unknown action '$ACTION' (expected: prepare|p|d|proxy|status|stop)" >&2
    exit 2
    ;;
esac
