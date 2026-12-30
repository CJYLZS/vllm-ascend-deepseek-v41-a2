#!/usr/bin/env bash
# Unified 4-node Ascend A2 (910B3/910B4) 2P2D launcher for DeepSeek V4.1-Flash.
# Usage:
#   bash start-pd.sh prepare       # build/verify patched tree without touching NPUs
#   bash start-pd.sh p1 | p2       # start Prefill role on node 1 / node 2 (eager, STATIC_KERNEL=0)
#   bash start-pd.sh d1 | d2       # start Decode role on node 3 / node 4 (ACLGraph + STATIC_KERNEL=1)
#   bash start-pd.sh proxy         # start 2P2D load-balance proxy (CPU-only)
#   bash start-pd.sh standalone    # emergency fallback: single-node TP8 server
#   bash start-pd.sh status        # show PD containers and NPU HBM on current host
#   bash start-pd.sh stop          # stop PD containers on current host and wait HBM drain
# Pass DRY_RUN=1 to print the generated docker run command without launching.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
ENV_FILE="${CLUSTER_ENV:-$HERE/pd/cluster.env}"
ACTION="${1:-}"
shift || true

if [ -z "$ACTION" ]; then
  sed -n '2,12p' "$0" >&2
  exit 2
fi

if [ ! -f "$ENV_FILE" ]; then
  echo "FATAL: missing $ENV_FILE (copy $HERE/pd/cluster.env.example to $ENV_FILE first)" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

NIC_EFF="${PD_NIC:-$NIC_NAME}"
DRY_RUN="${DRY_RUN:-0}"

export IMAGE MODEL SERVED_NAME MAXLEN GPU_UTIL NUM_GPU_BLOCKS_OVERRIDE INT8_LONG_KV
export RUNTIME_ROOT SRC_DIR CACHE_DIR
export MC_TRANSFER_TIMEOUT VLLM_MOONCAKE_CONNECTOR_TIMEOUT
export DRY_RUN

case "$ACTION" in
  prepare)
    export PREPARE_ONLY=1
    export NAME="dsv41-pd-prepare"
    export KV_OFFLOAD=0
    export PD_ROLE=none
    exec bash "$HERE/start-server.sh" "$@"
    ;;
  p1)
    export PD_ROLE=prefill
    export KV_OFFLOAD=0
    export STATIC_KERNEL="${STATIC_KERNEL:-0}"
    export GPU_UTIL="${P_GPU_UTIL:-0.88}"
    export NUM_GPU_BLOCKS_OVERRIDE="${P_NUM_GPU_BLOCKS_OVERRIDE:-48000}"
    export NAME="dsv41-p1"
    export PORT="$P1_PORT"
    export PD_KV_PORT="$P1_KV_PORT"
    export PD_ENGINE_ID="p1"
    export PD_LOCAL_IP="$P1_IP"
    export PD_NIC="$NIC_EFF"
    exec bash "$HERE/start-server.sh" "$@"
    ;;
  p2)
    export PD_ROLE=prefill
    export KV_OFFLOAD=0
    export STATIC_KERNEL="${STATIC_KERNEL:-0}"
    export GPU_UTIL="${P_GPU_UTIL:-0.88}"
    export NUM_GPU_BLOCKS_OVERRIDE="${P_NUM_GPU_BLOCKS_OVERRIDE:-48000}"
    export NAME="dsv41-p2"
    export PORT="$P2_PORT"
    export PD_KV_PORT="$P2_KV_PORT"
    export PD_ENGINE_ID="p2"
    export PD_LOCAL_IP="$P2_IP"
    export PD_NIC="$NIC_EFF"
    exec bash "$HERE/start-server.sh" "$@"
    ;;
  d1)
    export PD_ROLE=decode
    export KV_OFFLOAD=0
    export STATIC_KERNEL="${STATIC_KERNEL:-1}"
    export GPU_UTIL="${D_GPU_UTIL:-0.92}"
    export NUM_GPU_BLOCKS_OVERRIDE="${D_NUM_GPU_BLOCKS_OVERRIDE:-60000}"
    export NAME="dsv41-d1"
    export PORT="$D1_PORT"
    export PD_KV_PORT="$D1_KV_PORT"
    export PD_ENGINE_ID="d1"
    export PD_LOCAL_IP="$D1_IP"
    export PD_NIC="$NIC_EFF"
    exec bash "$HERE/start-server.sh" "$@"
    ;;
  d2)
    export PD_ROLE=decode
    export KV_OFFLOAD=0
    export STATIC_KERNEL="${STATIC_KERNEL:-1}"
    export GPU_UTIL="${D_GPU_UTIL:-0.92}"
    export NUM_GPU_BLOCKS_OVERRIDE="${D_NUM_GPU_BLOCKS_OVERRIDE:-60000}"
    export NAME="dsv41-d2"
    export PORT="$D2_PORT"
    export PD_KV_PORT="$D2_KV_PORT"
    export PD_ENGINE_ID="d2"
    export PD_LOCAL_IP="$D2_IP"
    export PD_NIC="$NIC_EFF"
    exec bash "$HERE/start-server.sh" "$@"
    ;;
  proxy)
    PROXY_NAME="dsv41-pd-proxy"
    PROXY_SCRIPT="/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
    PROXY_LOG_DIR="$RUNTIME_ROOT/$PROXY_NAME"
    # --security-opt seccomp=unconfined avoids glibc clone3 EPERM on older kernels (e.g. EulerOS 5.10).
    PROXY_ARGS=(
      --name "$PROXY_NAME" --network host --restart unless-stopped
      --security-opt seccomp=unconfined
      -v "$PROXY_LOG_DIR:/workspace/logs:rw"
      --entrypoint python3 "$IMAGE"
      "$PROXY_SCRIPT"
      --host 0.0.0.0
      --port "$PROXY_PORT"
      --prefiller-hosts "$P1_IP" "$P2_IP"
      --prefiller-ports "$P1_PORT" "$P2_PORT"
      --decoder-hosts "$D1_IP" "$D2_IP"
      --decoder-ports "$D1_PORT" "$D2_PORT"
      --enable-prefill-affinity
      --workers "${PROXY_WORKERS:-1}"
      "$@"
    )
    if [ "$DRY_RUN" = "1" ]; then
      printf 'docker run -d'; printf ' %q' "${PROXY_ARGS[@]}"; echo
      exit 0
    fi
    mkdir -p "$PROXY_LOG_DIR"
    docker rm -f "$PROXY_NAME" >/dev/null 2>&1 || true
    docker run -d "${PROXY_ARGS[@]}"
    echo "[pd] Proxy started ($PROXY_NAME) listening on 0.0.0.0:$PROXY_PORT"
    echo "[pd]   Prefillers: $P1_IP:$P1_PORT, $P2_IP:$P2_PORT"
    echo "[pd]   Decoders:   $D1_IP:$D1_PORT, $D2_IP:$D2_PORT"
    echo "[pd]   Note: built-in proxy does not expose /health (returns 404); check backend /health or /v1/chat/completions."
    ;;
  standalone)
    export PD_ROLE=none
    export KV_OFFLOAD=0
    export STATIC_KERNEL="${STATIC_KERNEL:-1}"
    export NAME="${STANDALONE_NAME:-dsv41-standalone}"
    export PORT="${STANDALONE_PORT:-$PROXY_PORT}"
    exec bash "$HERE/start-server.sh" "$@"
    ;;
  status)
    docker ps -a --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' | grep -E 'NAMES|dsv41-(p1|p2|d1|d2|pd-proxy|standalone)' || true
    if command -v npu-smi >/dev/null 2>&1; then
      npu-smi info | grep -E '^\| [0-7] |65536' || true
    fi
    ;;
  stop)
    for cname in dsv41-p1 dsv41-p2 dsv41-d1 dsv41-d2 dsv41-pd-proxy dsv41-standalone; do
      if docker ps -a --format '{{.Names}}' | grep -qx "$cname"; then
        echo "[pd] Stopping $cname..."
        docker rm -f "$cname" >/dev/null 2>&1 || true
      fi
    done
    if command -v npu-smi >/dev/null 2>&1; then
      echo "[pd] Waiting for NPU HBM to drain (<5000 MiB)..."
      for i in $(seq 1 15); do
        sleep 2
        max_hbm="$(npu-smi info | awk '/65536/{print $(NF-2)}' | tr -d '/' | sort -n | tail -n 1)"
        max_hbm="${max_hbm:-0}"
        echo "  t=$((i*2))s max_hbm=${max_hbm}MiB"
        if [ "$max_hbm" -lt 5000 ]; then
          echo "[pd] NPU HBM drained cleanly."
          break
        fi
      done
    fi
    ;;
  *)
    echo "FATAL: unknown action '$ACTION' (expected: prepare|p1|p2|d1|d2|proxy|standalone|status|stop)" >&2
    exit 2
    ;;
esac
