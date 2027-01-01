#!/usr/bin/env bash
# Unified generic nPmD Ascend A2 (910B3/910B4) launcher for DeepSeek V4.1-Flash.
# Thin wrapper delegating to pure-stdlib Python launcher (`launcher/pd_cli.py`, Python 3.7+).
# Usage:
#   bash start-pd.sh prepare       # build/verify patched tree without touching NPUs
#   bash start-pd.sh p1 | p2 | pN  # start Prefill role on Prefill node 1..N (eager, STATIC_KERNEL=0)
#   bash start-pd.sh d1 | d2 | dM  # start Decode role on Decode node 1..M (ACLGraph + STATIC_KERNEL=1)
#   bash start-pd.sh auto          # auto-detect local p<k>/d<k> role from NIC IP and start it
#   bash start-pd.sh proxy         # start nPmD load-balance proxy (CPU-only)
#   bash start-pd.sh standalone    # emergency fallback: single-node TP8 server
#   bash start-pd.sh status        # show PD containers and NPU HBM on current host
#   bash start-pd.sh stop          # stop PD containers on current host and wait HBM drain
# Pass DRY_RUN=1 to print the generated docker run command without launching.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${PYTHON_BIN:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "FATAL: $PY not found (Python 3.7+ required)" >&2; exit 2; }
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m launcher pd "$@"
