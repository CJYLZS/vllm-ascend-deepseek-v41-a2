"""Entry point for `python3 -m launcher {pd,preflight,smoke,a3,server,prepare} ...`."""
from __future__ import annotations

import sys
from typing import Sequence

from . import a3_pd, pd_cli, preflight, prepare, server, smoke


def main(argv: Sequence[str]) -> int:
    if not argv:
        print("Usage: python3 -m launcher {pd|preflight|smoke|a3|server|prepare} [args...]", file=sys.stderr)
        return 2
    sub = argv[0]
    rest = list(argv[1:])
    if sub == "pd":
        return pd_cli.main(rest)
    if sub == "preflight":
        return preflight.main(rest)
    if sub == "smoke":
        return smoke.main(rest)
    if sub == "a3":
        return a3_pd.main(rest)
    if sub == "server":
        return server.main(rest)
    if sub == "prepare":
        return prepare.main(rest)
    print("FATAL: unknown launcher subcommand: %r" % sub, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
