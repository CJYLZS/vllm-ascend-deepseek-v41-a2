#!/usr/bin/env bash
# Pre-flight check for 4-node 2P2D deployment on Ascend A2 (910B3).
# Run this on each node BEFORE launching containers (takes ~10-30s).
# Usage:
#   bash pd/01_preflight.sh
#   bash pd/01_preflight.sh --peer-npu-ip 10.10.0.1   # optional NPU RoCE ping check
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${CLUSTER_ENV:-$HERE/cluster.env}"
PEER_NPU_IP=""
SKIP_MODEL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift 2 ;;
    --peer-npu-ip) PEER_NPU_IP="$2"; shift 2 ;;
    --skip-model) SKIP_MODEL=1; shift ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "FATAL: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ ! -f "$ENV_FILE" ]; then
  echo "FAIL: missing $ENV_FILE (copy $HERE/cluster.env.example to $ENV_FILE and fill in values)" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

PASS=0
WARN=0
FAIL=0
ok()   { echo "[PASS] $*"; PASS=$((PASS+1)); }
warn() { echo "[WARN] $*"; WARN=$((WARN+1)); }
fail() { echo "[FAIL] $*"; FAIL=$((FAIL+1)); }

echo "=== DeepSeek V4.1-Flash PD Pre-flight ($(hostname -s)) ==="
echo "ENV=$ENV_FILE"

# 1. Docker & image
if command -v docker >/dev/null 2>&1; then
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    img_id="$(docker image inspect --format '{{.Id}}' "$IMAGE" | cut -c1-19)"
    ok "Docker image present: $IMAGE ($img_id)"
  else
    fail "Docker image not found locally: $IMAGE"
  fi
else
  fail "docker command not found"
fi

# 2. Ascend driver & 8x NPU health
if command -v npu-smi >/dev/null 2>&1; then
  npu_out="$(npu-smi info 2>&1 || true)"
  npu_cnt="$(echo "$npu_out" | grep -cE '^\| [0-7] +910B' || true)"
  if [ "$npu_cnt" -eq 8 ]; then
    ok "Detected 8x 910B NPUs"
  else
    warn "Detected $npu_cnt 910B NPUs (expected 8)"
  fi
  bad_npu="$(echo "$npu_out" | grep -E '^\| [0-7] ' | grep -vE '\| OK ' || true)"
  if [ -n "$bad_npu" ]; then
    warn "Non-OK NPU health detected: $(echo "$bad_npu" | tr '\n' ' ')"
  else
    ok "All NPU health states are OK"
  fi
  busy_hbm="$(echo "$npu_out" | awk -F'/' '/65536/ {left=$1; sub(/.*\|/,"",left); gsub(/[^0-9]/,"",left); if (left+0 > 6000) print left}')"
  if [ -n "$busy_hbm" ]; then
    warn "One or more NPUs currently hold >6000 MiB HBM (existing workload?)"
  else
    ok "All NPUs appear idle (<6000 MiB HBM used)"
  fi
else
  fail "npu-smi not found"
fi

# 3. Model directory check
if [ "$SKIP_MODEL" = "0" ]; then
  if [ -f "$MODEL/config.json" ] && [ -f "$MODEL/tokenizer.json" ]; then
    ok "Model directory looks valid: $MODEL"
  else
    fail "Model config.json or tokenizer.json missing under: $MODEL"
  fi
fi

# 4. Local NIC & IP sanity
if ip -4 addr show dev "$NIC_NAME" >/dev/null 2>&1; then
  nic_ips="$(ip -4 -o addr show dev "$NIC_NAME" | awk '{print $4}' | cut -d/ -f1 | tr '\n' ' ')"
  ok "NIC $NIC_NAME present with IP(s): $nic_ips"
  matched=0
  for ip in "$P1_IP" "$P2_IP" "$D1_IP" "$D2_IP"; do
    if echo " $nic_ips " | grep -q " $ip "; then matched=1; fi
  done
  if [ "$matched" -eq 1 ]; then
    ok "Local NIC IP matches one of cluster.env P1/P2/D1/D2 IPs"
  else
    warn "None of P1/P2/D1/D2 IPs ($P1_IP $P2_IP $D1_IP $D2_IP) found on $NIC_NAME"
  fi
else
  fail "Network interface NIC_NAME=$NIC_NAME not found"
fi

# 5. HCCN NPU optical link, IP & PFC status
if command -v hccn_tool >/dev/null 2>&1; then
  down_cnt=0
  pfc_warn=0
  for i in 0 1 2 3 4 5 6 7; do
    hip="$(hccn_tool -i "$i" -ip -g 2>/dev/null | grep -oE 'ipaddr:[0-9.]+' || echo 'ipaddr:NONE')"
    lnk="$(hccn_tool -i "$i" -link -g 2>/dev/null | tr -d ' \r' || echo 'UNKNOWN')"
    pfc="$(hccn_tool -i "$i" -pfc -g 2>/dev/null | tr '\n' ' ' | sed 's/  */ /g' || echo 'UNKNOWN')"
    if ! echo "$lnk" | grep -qi 'UP'; then
      down_cnt=$((down_cnt+1))
    fi
    if ! echo "$pfc" | grep -qiE 'enable|1'; then
      pfc_warn=$((pfc_warn+1))
    fi
    echo "  NPU$i: $hip link=$lnk pfc=$pfc"
  done
  if [ "$down_cnt" -eq 0 ]; then
    ok "All 8 NPU optical links are UP"
  else
    fail "$down_cnt NPU optical link(s) are NOT UP"
  fi
  if [ "$pfc_warn" -eq 0 ]; then
    ok "All 8 NPU ports report PFC status"
  else
    warn "$pfc_warn NPU port(s) may not have PFC enabled (verify RoCE lossless config on switch)"
  fi
  if [ -n "$PEER_NPU_IP" ]; then
    ping_out="$(hccn_tool -i 0 -ping -g address "$PEER_NPU_IP" 2>&1 || true)"
    if echo "$ping_out" | grep -qiE '0\.0+% packet loss|0% packet loss'; then
      ok "hccn_tool ping NPU0 -> $PEER_NPU_IP succeeded (0% loss)"
    else
      fail "hccn_tool ping NPU0 -> $PEER_NPU_IP failed: $(echo "$ping_out" | tail -n 2 | tr '\n' ' ')"
    fi
  fi
else
  warn "hccn_tool not found; skipping NPU optical/RoCE checks"
fi

# 6. Check kv_port range safety & local TCP port conflicts
for kvp in "$P1_KV_PORT" "$P2_KV_PORT" "$D1_KV_PORT" "$D2_KV_PORT"; do
  if [ "$kvp" -ge 20000 ] && [ "$kvp" -lt 28000 ]; then
    fail "KV port $kvp falls inside ADXL dynamic range [20000, 28000)"
  fi
done
ok "Configured KV ports are outside [20000, 28000): $P1_KV_PORT $P2_KV_PORT $D1_KV_PORT $D2_KV_PORT"

if command -v ss >/dev/null 2>&1; then
  used_ports="$(ss -ltnH | awk '{print $4}' | awk -F: '{print $NF}' | sort -un)"
  for p in "$PROXY_PORT" "$P1_PORT" "$P2_PORT" "$D1_PORT" "$D2_PORT" "$P1_KV_PORT" "$P2_KV_PORT" "$D1_KV_PORT" "$D2_KV_PORT"; do
    if echo "$used_ports" | grep -qx "$p"; then
      warn "TCP port $p is already listening on this host"
    fi
  done
  ok "Checked local TCP port conflicts"
fi

echo "=== Summary: PASS=$PASS WARN=$WARN FAIL=$FAIL ==="
echo "Tip: to measure RoCE bandwidth between two nodes, run:"
echo "  Node A: hccn_tool -i 0 -roce_test ib_write_bw -s 1048576 -n 2000 -tcp"
echo "  Node B: hccn_tool -i 0 -roce_test ib_write_bw -s 1048576 -n 2000 -tcp address <NodeA_NPU0_IP>"
echo "  Both:   hccn_tool -i 0 -roce_test reset"
[ "$FAIL" -eq 0 ]
