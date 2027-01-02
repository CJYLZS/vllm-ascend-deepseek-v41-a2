#!/usr/bin/env bash
# prepare-a3-tree.sh — build the Ascend A3 (910C) patched source tree.
# Thin wrapper: all logic lives in launcher/prepare.py
# (python3 -m launcher prepare a3). No container is started, no NPU used.
# Usage:
#   bash scripts/prepare-a3-tree.sh
#   SRC_DIR=/data/dsv41-a3/tree bash scripts/prepare-a3-tree.sh
#   IMAGE=<image> VLLM_TTFT_CPU_OPT_PATCH=1 FORCE=1 bash scripts/prepare-a3-tree.sh
# Env: IMAGE, SRC_DIR, SERIES_FILE, FORCE, BUILD_KERNELS, A3_KERNELS_DIR, DRY_RUN=1.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m launcher prepare a3 "$@"
