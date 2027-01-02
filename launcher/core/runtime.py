"""Thin side-effect layer: subprocess / docker / npu-smi / HTTP (Python 3.7+).

This is the ONLY core module allowed to touch the outside world.  Every
function accepts an injectable ``runner``/``opener``/``sleep`` callable so
unit tests never spawn real processes.  A runner is called with a single
argv list and may return a ``(returncode, stdout, stderr)`` tuple, a
:class:`CommandResult`, or any object with ``returncode``/``stdout``/
``stderr`` attributes (e.g. ``subprocess.CompletedProcess``); all forms are
normalized to :class:`CommandResult`.
"""
from __future__ import annotations

import subprocess
import time
import urllib.error
import urllib.request
from collections import namedtuple
from typing import Callable, List, Optional, Sequence, Union

from .docker_spec import ContainerSpec, format_shell_command, render_docker_run
from .soc import parse_npu_smi_info

CommandResult = namedtuple("CommandResult", ["argv", "returncode", "stdout", "stderr"])


def _default_runner(argv, env=None):
    # type: (List[str], Optional[object]) -> subprocess.CompletedProcess
    proc = subprocess.run(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        env=env,
    )
    return proc


def run_command(argv, runner=None, env=None):
    # type: (Sequence[str], Optional[Callable[[List[str]], object]], Optional[object]) -> CommandResult
    """Run argv via runner (default: subprocess.run) and normalize the result.

    ``env`` (a mapping) is used only by the default subprocess runner;
    injected test runners receive the argv list alone.
    """
    if runner is not None:
        fn = runner
    else:
        def fn(cmd, _env=env):
            return _default_runner(cmd, env=_env)
    argv_list = list(argv)
    result = fn(argv_list)
    if isinstance(result, CommandResult):
        return result
    if isinstance(result, (tuple, list)) and len(result) == 3:
        returncode, stdout, stderr = result
        return CommandResult(tuple(argv_list), int(returncode), stdout or "", stderr or "")
    returncode = getattr(result, "returncode", 0)
    stdout = getattr(result, "stdout", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    return CommandResult(tuple(argv_list), int(returncode), stdout, stderr)


def docker_rm_force(name, runner=None):
    # type: (str, Optional[Callable[[List[str]], object]]) -> CommandResult
    """``docker rm -f <name>``; never raises on a non-zero exit (absent is fine)."""
    return run_command(["docker", "rm", "-f", name], runner=runner)


def docker_run(spec, runner=None, dry_run=False):
    # type: (Union[ContainerSpec, Sequence[str]], Optional[Callable[[List[str]], object]], bool) -> CommandResult
    """Run a ContainerSpec (or raw argv).  ``dry_run=True`` renders only."""
    if isinstance(spec, ContainerSpec):
        argv = render_docker_run(spec)
    else:
        argv = list(spec)
    if dry_run:
        return CommandResult(tuple(argv), 0, format_shell_command(argv), "")
    return run_command(argv, runner=runner)


def docker_ps_matching(substr=None, runner=None):
    # type: (Optional[str], Optional[Callable[[List[str]], object]]) -> List[str]
    """List container names from ``docker ps -a``, optionally substring-filtered."""
    result = run_command(
        ["docker", "ps", "-a", "--format", "{{.Names}}"], runner=runner
    )
    if result.returncode != 0:
        raise RuntimeError(
            "docker ps failed (rc=%d): %s" % (result.returncode, result.stderr.strip())
        )
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if substr:
        names = [name for name in names if substr in name]
    return names


def query_npu_smi_info(runner=None):
    # type: (Optional[Callable[[List[str]], object]],) -> str
    """Return raw ``npu-smi info`` stdout; raise RuntimeError on failure."""
    result = run_command(["npu-smi", "info"], runner=runner)
    if result.returncode != 0:
        raise RuntimeError(
            "npu-smi info failed (rc=%d): %s" % (result.returncode, result.stderr.strip())
        )
    return result.stdout


def query_npu_smi_board(runner=None, npu_id=0, chip_id=0):
    # type: (Optional[Callable[[List[str]], object]], int, int) -> str
    """Return raw ``npu-smi info -t board`` stdout; raise RuntimeError on failure.

    Tries ``-i <npu_id> -c <chip_id>`` first (required on Ascend A3 / npu-smi 26.x),
    falling back to bare ``npu-smi info -t board`` for older drivers.
    """
    result = run_command(
        ["npu-smi", "info", "-t", "board", "-i", str(npu_id), "-c", str(chip_id)],
        runner=runner,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout
    fallback = run_command(["npu-smi", "info", "-t", "board"], runner=runner)
    if fallback.returncode == 0:
        return fallback.stdout
    raise RuntimeError(
        "npu-smi info -t board failed (rc=%d): %s"
        % (result.returncode, (result.stderr or fallback.stderr).strip())
    )


def wait_hbm_drain(
    threshold_mb=5000,
    max_attempts=15,
    interval_s=2.0,
    runner=None,
    sleep=None,
):
    # type: (int, int, float, Optional[Callable[[List[str]], object]], Optional[Callable[[float], None]]) -> bool
    """Poll ``npu-smi info`` until max per-die HBM used drops below threshold.

    Returns True once drained within ``max_attempts`` polls, else False.
    """
    sleep_fn = sleep if sleep is not None else time.sleep
    for attempt in range(max_attempts):
        text = query_npu_smi_info(runner=runner)
        info = parse_npu_smi_info(text)
        if info.max_hbm_used_mb < threshold_mb:
            return True
        if attempt < max_attempts - 1:
            sleep_fn(interval_s)
    return False


def _default_opener(url):
    # type: (str) -> bool
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status < 400
    except urllib.error.HTTPError:
        # Any HTTP response (even 404, e.g. proxy /health) means the server
        # is up and answering; only transport failures count as not-ready.
        return True
    except (urllib.error.URLError, OSError):
        return False


def wait_http_ready(url, timeout_s=120.0, interval_s=2.0, opener=None, sleep=None):
    # type: (str, float, float, Optional[Callable[[str], bool]], Optional[Callable[[float], None]]) -> bool
    """Poll url until opener reports ready or the attempt budget is spent."""
    if interval_s <= 0:
        raise ValueError("interval_s must be > 0 (got %r)" % (interval_s,))
    open_fn = opener if opener is not None else _default_opener
    sleep_fn = sleep if sleep is not None else time.sleep
    attempts = int(timeout_s // interval_s)
    if attempts < 1:
        attempts = 1
    for attempt in range(attempts):
        try:
            ready = bool(open_fn(url))
        except Exception:
            ready = False
        if ready:
            return True
        if attempt < attempts - 1:
            sleep_fn(interval_s)
    return False


__all__ = [
    "CommandResult",
    "docker_ps_matching",
    "docker_rm_force",
    "docker_run",
    "query_npu_smi_board",
    "query_npu_smi_info",
    "run_command",
    "wait_hbm_drain",
    "wait_http_ready",
]
