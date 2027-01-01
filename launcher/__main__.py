"""Entry point for `python3 -m launcher {pd,preflight,smoke} ...`."""
from __future__ import annotations

import sys
from typing import Sequence

from . import pd_cli, preflight, smoke


def main(argv: Sequence[str]) -> int:
    if not argv:
        print("Usage: python3 -m launcher {pd|preflight|smoke} [args...]", file=sys.stderr)
        return 2
    sub = argv[0]
    rest = list(argv[1:])
    if sub == "pd":
        return pd_cli.main(rest)
    if sub == "preflight":
        return preflight.main(rest)
    if sub == "smoke":
        return smoke.main(rest)
    print("FATAL: unknown launcher subcommand: %r" % sub, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
