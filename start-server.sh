#!/usr/bin/env bash
# start-server.sh — DeepSeek-V4.1-Flash A2 single-node 8-card server launcher.
# Thin wrapper: all logic lives in launcher/server.py (python3 -m launcher server).
# Usage:
#   MODEL=... bash start-server.sh                     # image from base.conf BASE_IMAGE
#   IMAGE=... MODEL=... bash start-server.sh           # override base image (rebuild tree yourself)
#   MODEL=... DRY_RUN=1 bash start-server.sh           # print docker command only
#   MODEL=... WAIT=1 bash start-server.sh              # foreground-wait until READY + self-checks
#   MODEL=... FORCE=1 bash start-server.sh             # stop existing container first
#   MODEL=... PREPARE_ONLY=1 bash start-server.sh      # build/verify source tree only
#   MODEL=... KV_OFFLOAD=1 bash start-server.sh        # attach MemCache KV offload pool
#   BAT=8192 bash start-server.sh ...                  # any knob via same-name envs; extra args pass through to vllm serve
# Required: MODEL (weights dir with config.json). A3 (910C) use start-pd-a3.sh.
# Stop: docker stop "$NAME"   Health: curl http://127.0.0.1:8000/health
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m launcher server "$@"
