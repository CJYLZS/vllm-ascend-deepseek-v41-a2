#!/usr/bin/env bash
# Smoke test & offline diagnostic bundle collector for 4-node 2P2D deployment.
# Usage:
#   bash pd/03_smoke_and_diag.sh             # check /health + run E2E requests through Proxy
#   bash pd/03_smoke_and_diag.sh --collect   # collect sanitized diag tarball for offline debugging
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${CLUSTER_ENV:-$HERE/cluster.env}"
MODE="smoke"

while [ $# -gt 0 ]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift 2 ;;
    --collect) MODE="collect"; shift ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "FATAL: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ ! -f "$ENV_FILE" ]; then
  echo "FATAL: missing $ENV_FILE" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

if [ "$MODE" = "collect" ]; then
  TS="$(date +%Y%m%d_%H%M%S)"
  HOST="$(hostname -s)"
  OUT_DIR="/tmp/dsv41-pd-diag-${HOST}-${TS}"
  TAR_PATH="${OUT_DIR}.tar.gz"
  mkdir -p "$OUT_DIR"

  echo "[diag] Collecting diagnostics into $TAR_PATH ..."
  # Sanitized cluster.env (strip any tokens/secrets if present)
  sed -E 's/(TOKEN|KEY|SECRET|PASSWORD)=.*/\1=<REDACTED>/I' "$ENV_FILE" > "$OUT_DIR/cluster.env.sanitized" || true
  docker ps -a --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' > "$OUT_DIR/docker_ps.txt" 2>&1 || true
  npu-smi info > "$OUT_DIR/npu_smi.txt" 2>&1 || true
  ip -4 addr > "$OUT_DIR/ip_addr.txt" 2>&1 || true
  ss -ltnp > "$OUT_DIR/ss_ports.txt" 2>&1 || true

  if command -v hccn_tool >/dev/null 2>&1; then
    {
      for i in 0 1 2 3 4 5 6 7; do
        echo "=== NPU$i ==="
        hccn_tool -i "$i" -ip -g 2>&1 || true
        hccn_tool -i "$i" -link -g 2>&1 || true
        hccn_tool -i "$i" -pfc -g 2>&1 || true
      done
    } > "$OUT_DIR/hccn_summary.txt"
  fi

  for cname in dsv41-p1 dsv41-p2 dsv41-d1 dsv41-d2 dsv41-pd-proxy dsv41-standalone; do
    if docker ps -a --format '{{.Names}}' | grep -qx "$cname"; then
      docker logs --tail 500 "$cname" > "$OUT_DIR/${cname}.tail.log" 2>&1 || true
      docker logs "$cname" 2>&1 | grep -iE 'KV cache transfer|Registered Mooncake|adxl engine|ERROR|507015|OOM|timeout|does not cover|Target metadata' | tail -n 150 > "$OUT_DIR/${cname}.keywords.log" || true
    fi
  done

  tar -czf "$TAR_PATH" -C /tmp "$(basename "$OUT_DIR")"
  rm -rf "$OUT_DIR"
  echo "[diag] DONE: $TAR_PATH ($(du -h "$TAR_PATH" | awk '{print $1}'))"
  exit 0
fi

# ---- Smoke mode ----
echo "=== 1. Backend /health checks ==="
ALL_UP=1
for entry in "P1:${P1_IP}:${P1_PORT}" "P2:${P2_IP}:${P2_PORT}" "D1:${D1_IP}:${D1_PORT}" "D2:${D2_IP}:${D2_PORT}"; do
  IFS=: read -r label ip port <<< "$entry"
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://${ip}:${port}/health" || echo 000)"
  echo "  $label ($ip:$port/health) -> HTTP $code"
  [ "$code" = "200" ] || ALL_UP=0
done
if [ "$ALL_UP" -ne 1 ]; then
  echo "WARN: not all 4 backends returned HTTP 200; continuing to test Proxy anyway."
fi

echo "=== 2. End-to-end inference via Proxy ($PROXY_IP:$PROXY_PORT) ==="
PROXY_URL="http://${PROXY_IP}:${PROXY_PORT}/v1/chat/completions" \
SERVED_NAME="$SERVED_NAME" \
python3 - <<'PY'
import concurrent.futures, json, os, time, urllib.request

URL = os.environ["PROXY_URL"]
MODEL = os.environ["SERVED_NAME"]

def req_once(prompt, stream=False, max_tokens=24):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }).encode()
    t0 = time.time()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read().decode()
        dt = time.time() - t0
        if stream:
            ok = (r.status == 200) and ("[DONE]" in raw)
            return r.status, ok, round(dt, 2), f"stream_bytes={len(raw)}"
        d = json.loads(raw)
        msg = d["choices"][0]["message"]
        txt = (msg.get("content") or msg.get("reasoning") or "")[:60]
        ok = (r.status == 200) and bool(txt)
        return r.status, ok, round(dt, 2), f"tok={d['usage']['completion_tokens']} out={txt!r}"

print("  [1/3] non-stream:", req_once("请计算 123 + 456 等于多少？直接给出答案。", stream=False))
print("  [2/3] stream:    ", req_once("Explain KV cache disaggregation briefly.", stream=True))
print("  [3/3] 4-concurrent:")
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [
        ex.submit(req_once, f"PD smoke test #{i}: list three colors in Chinese.", i % 2 == 1, 20)
        for i in range(4)
    ]
    ok_cnt = 0
    for i, f in enumerate(futs):
        res = f.result()
        print(f"    req={i}: {res}")
        if res[1]:
            ok_cnt += 1
    if ok_cnt != 4:
        raise SystemExit(f"FAIL: concurrent passed {ok_cnt}/4")
print("SMOKE_PASS=ALL")
PY

echo "=== 3. Local container log audit (KV transfer & errors) ==="
for cname in dsv41-p1 dsv41-p2 dsv41-d1 dsv41-d2; do
  if docker ps -a --format '{{.Names}}' | grep -qx "$cname"; then
    tx="$(docker logs "$cname" 2>&1 | grep -c 'KV cache transfer' || true)"
    errs="$(docker logs "$cname" 2>&1 | grep -cE '507015|aicore exception|OOM|out of memory|RuntimeError' || true)"
    echo "  $cname: kv_transfer_logs=$tx error_hits=$errs"
  fi
done
