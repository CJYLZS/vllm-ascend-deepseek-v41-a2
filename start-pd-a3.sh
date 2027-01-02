#!/usr/bin/env bash
# Unified Multi-Topology Ascend A3 (910C / 9362, 16-Die/node) PD launcher.
# Thin wrapper: all logic lives in launcher/a3_pd.py (python3 -m launcher a3).
# Usage:
#   bash start-pd-a3.sh prepare        # build patched A3 source tree (BUILD_KERNELS=1 also compiles kernels)
#   bash start-pd-a3.sh p | prefill    # start Prefill container
#   bash start-pd-a3.sh d | decode     # start Decode container
#   bash start-pd-a3.sh proxy          # start Load-Balance Proxy (CPU-only)
#   bash start-pd-a3.sh status         # show A3 PD containers and 16-die NPU HBM
#   bash start-pd-a3.sh stop           # stop A3 PD containers and wait for HBM drain
# Env: CLUSTER_ENV=pd/cluster.a3.env, A3_TOPOLOGY, DRY_RUN=1 (print only), BUILD_KERNELS=1.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m launcher a3 "$@"
