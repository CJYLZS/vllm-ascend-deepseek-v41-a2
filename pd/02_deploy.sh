#!/usr/bin/env bash
# Compatibility wrapper forwarding to top-level start-pd.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/../start-pd.sh" "$@"
