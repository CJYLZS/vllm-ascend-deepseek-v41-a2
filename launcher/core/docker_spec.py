"""Pure docker-run command construction (no subprocess, Python 3.7+).

Builds deterministic ``docker run`` argv lists from frozen dataclasses so
callers can preview (``DRY_RUN=1``) exactly what ``runtime.docker_run``
would execute.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

# Shared Ascend device nodes appended after the per-die devices.
_SHARED_DEVICES = ("/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc")


@dataclass(frozen=True)
class VolumeMount(object):
    host_path: str
    container_path: str
    mode: str = ""  # e.g. "ro" or "" (read-write)


@dataclass(frozen=True)
class ContainerSpec(object):
    name: str
    image: str
    command: Tuple[str, ...]
    entrypoint: Optional[str] = None
    devices: Tuple[str, ...] = ()
    mounts: Tuple[VolumeMount, ...] = ()
    env: Tuple[Tuple[str, str], ...] = ()
    network: str = "host"
    ipc: str = "host"
    privileged: bool = False
    shm_size: Optional[str] = None
    ulimits: Tuple[str, ...] = ()
    cap_add: Tuple[str, ...] = ()
    detach: bool = True
    remove: bool = False
    extra_docker_args: Tuple[str, ...] = ()


def build_davinci_devices(die_ids):
    # type: (Sequence[int]) -> Tuple[str, ...]
    """Return ``/dev/davinci<i>`` per die plus the shared Ascend nodes."""
    devices = ["/dev/davinci%d" % (die,) for die in die_ids]
    devices.extend(_SHARED_DEVICES)
    return tuple(devices)


def render_docker_run(spec):
    # type: (ContainerSpec) -> List[str]
    """Render a ContainerSpec to a deterministic ``docker run`` argv list."""
    argv = ["docker", "run"]  # type: List[str]
    if spec.detach:
        argv.append("-d")
    if spec.remove:
        argv.append("--rm")
    argv.extend(["--name", spec.name])
    if spec.network:
        argv.extend(["--network", spec.network])
    if spec.ipc:
        argv.extend(["--ipc", spec.ipc])
    if spec.privileged:
        argv.append("--privileged")
    if spec.shm_size:
        argv.extend(["--shm-size", spec.shm_size])
    for ulimit in spec.ulimits:
        argv.extend(["--ulimit", ulimit])
    for cap in spec.cap_add:
        argv.extend(["--cap-add", cap])
    for device in spec.devices:
        argv.extend(["--device", device])
    for mount in spec.mounts:
        volume = "%s:%s" % (mount.host_path, mount.container_path)
        if mount.mode:
            volume = "%s:%s" % (volume, mount.mode)
        argv.extend(["-v", volume])
    for key, value in spec.env:
        argv.extend(["-e", "%s=%s" % (key, value)])
    argv.extend(spec.extra_docker_args)
    if spec.entrypoint:
        argv.extend(["--entrypoint", spec.entrypoint])
    argv.append(spec.image)
    argv.extend(spec.command)
    return argv


def format_shell_command(argv):
    # type: (Sequence[str]) -> str
    """Format an argv list as a readable shell-quoted command line."""
    return " ".join(shlex.quote(arg) for arg in argv)


__all__ = [
    "ContainerSpec",
    "VolumeMount",
    "build_davinci_devices",
    "format_shell_command",
    "render_docker_run",
]
