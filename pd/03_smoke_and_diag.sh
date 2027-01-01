#!/usr/bin/env bash
# Smoke test & offline diagnostic bundle collector for generic nPmD deployment.
# Thin wrapper delegating to pure-stdlib Python launcher (`launcher/smoke.py`, Python 3.7+).
# Usage:
#   bash pd/03_smoke_and_diag.sh             # check /health + run E2E requests through Proxy
#   bash pd/03_smoke_and_diag.sh --collect   # collect sanitized diag tarball for offline debugging
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "FATAL: $PY not found (Python 3.7+ required)" >&2; exit 2; }
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m launcher smoke "$@"
