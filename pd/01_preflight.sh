#!/usr/bin/env bash
# Pre-flight check for generic nPmD deployment on Ascend A2 (910B3/910B4).
# Thin wrapper delegating to pure-stdlib Python launcher (`launcher/preflight.py`, Python 3.7+).
# Usage:
#   bash pd/01_preflight.sh
#   bash pd/01_preflight.sh --peer-npu-ip 10.10.0.1   # optional NPU RoCE ping check
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "FATAL: $PY not found (Python 3.7+ required)" >&2; exit 2; }
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m launcher preflight "$@"
