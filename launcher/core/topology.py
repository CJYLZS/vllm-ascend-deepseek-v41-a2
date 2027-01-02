"""Model-agnostic PD cluster topology plan (pure functions, Python 3.7+).

A :class:`ClusterPlan` describes ``Host -> Instance[]`` composition plus an
optional proxy.  Instances on the same host (even inside one container) must
use disjoint NPU dies and disjoint TCP ports; ``kv_port`` must stay outside
the ADXL/Mooncake dynamic range ``[20000, 28000)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .soc import SocProfile

# ADXL dynamic port range reserved by Mooncake/ADXL at runtime.
ADXL_PORT_LOW = 20000
ADXL_PORT_HIGH = 28000  # exclusive

_ROLES = ("prefill", "decode", "standalone")


class TopologyError(ValueError):
    """Raised when a ClusterPlan violates device/port/KV constraints."""


@dataclass(frozen=True)
class ParallelConfig(object):
    dp: int
    tp: int
    pcp: int = 1
    ep: bool = True
    dp_rpc_port: Optional[int] = None

    @property
    def world_size(self):
        # type: () -> int
        """Ranks per instance: DP x TP x PCP (EP reuses the same ranks)."""
        return self.dp * self.tp * self.pcp


@dataclass(frozen=True)
class KvEndpoint(object):
    kv_port: int
    lookup_rpc_port: Optional[int] = None
    engine_id: str = ""
    kv_offload: bool = False


@dataclass(frozen=True)
class InstanceSpec(object):
    name: str
    role: str  # "prefill" | "decode" | "standalone"
    host_ip: str
    container_name: str
    devices: Tuple[int, ...]
    ports: Tuple[int, ...]
    parallel: ParallelConfig
    kv: Optional[KvEndpoint] = None
    extra: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ProxySpec(object):
    host_ip: str
    container_name: str
    port: int
    workers: int
    prefill_endpoints: Tuple[str, ...]  # "ip:port" strings
    decode_endpoints: Tuple[str, ...]
    prefill_affinity: bool = False


@dataclass(frozen=True)
class ClusterPlan(object):
    soc: SocProfile
    topology_name: str
    instances: Tuple[InstanceSpec, ...]
    proxy: Optional[ProxySpec] = None


def _check_port_range(port, owner):
    # type: (int, str) -> None
    if port < 1 or port > 65535:
        raise TopologyError("%s: port %d outside valid range 1..65535" % (owner, port))


def validate_cluster_plan(plan):
    # type: (ClusterPlan) -> None
    """Validate a ClusterPlan, raising TopologyError on any violation.

    Checks, in order: non-empty plan, valid roles, per-instance die bounds
    and world-size fit, per-host die disjointness (same-host instances must
    never share a die, even in one container), per-host port disjointness
    (service ports + KV/lookup/DP-RPC ports + proxy port), and the ADXL
    dynamic-range exclusion for Mooncake KV ports.
    """
    if not plan.instances:
        raise TopologyError(
            "topology %r: cluster plan has no instances" % (plan.topology_name,)
        )

    for inst in plan.instances:
        if inst.role not in _ROLES:
            raise TopologyError(
                "instance %r: role %r not in %s" % (inst.name, inst.role, _ROLES)
            )
        if len(set(inst.devices)) != len(inst.devices):
            raise TopologyError(
                "instance %r lists duplicate devices %r" % (inst.name, inst.devices)
            )
        for die in inst.devices:
            if die < 0 or die >= plan.soc.dies_per_node:
                raise TopologyError(
                    "instance %r: device %d outside SoC %s die range 0..%d"
                    % (inst.name, die, plan.soc.soc_id, plan.soc.dies_per_node - 1)
                )
        if len(inst.devices) < inst.parallel.world_size:
            raise TopologyError(
                "instance %r: world_size %d (dp=%d tp=%d pcp=%d) exceeds "
                "%d assigned devices %r"
                % (
                    inst.name,
                    inst.parallel.world_size,
                    inst.parallel.dp,
                    inst.parallel.tp,
                    inst.parallel.pcp,
                    len(inst.devices),
                    inst.devices,
                )
            )
        for port in inst.ports:
            _check_port_range(port, "instance %r service port" % (inst.name,))
        if inst.parallel.dp_rpc_port is not None:
            _check_port_range(
                inst.parallel.dp_rpc_port, "instance %r dp_rpc_port" % (inst.name,)
            )
        if inst.kv is not None:
            _check_port_range(inst.kv.kv_port, "instance %r kv_port" % (inst.name,))
            if ADXL_PORT_LOW <= inst.kv.kv_port < ADXL_PORT_HIGH:
                raise TopologyError(
                    "instance %r: Mooncake KV port %d falls inside the ADXL "
                    "dynamic range [%d, %d)"
                    % (inst.name, inst.kv.kv_port, ADXL_PORT_LOW, ADXL_PORT_HIGH)
                )
            if inst.kv.lookup_rpc_port is not None:
                _check_port_range(
                    inst.kv.lookup_rpc_port,
                    "instance %r lookup_rpc_port" % (inst.name,),
                )
    if plan.proxy is not None:
        _check_port_range(plan.proxy.port, "proxy %r port" % (plan.proxy.container_name,))

    # Per-host die disjointness.  Two instances on one host must never share
    # a die -- including two processes inside a single container.
    host_dies = {}  # type: Dict[str, Dict[int, str]]
    for inst in plan.instances:
        seen = host_dies.setdefault(inst.host_ip, {})
        for die in inst.devices:
            if die in seen:
                raise TopologyError(
                    "host %s: device %d (/dev/davinci%d) claimed by both %r and %r; "
                    "instances on one host must use disjoint dies"
                    % (inst.host_ip, die, die, seen[die], inst.name)
                )
            seen[die] = inst.name

    # Per-host port disjointness (service + kv + lookup + dp_rpc + proxy).
    host_ports = {}  # type: Dict[str, Dict[int, str]]
    for inst in plan.instances:
        seen = host_ports.setdefault(inst.host_ip, {})
        owned = list(inst.ports)
        if inst.kv is not None:
            owned.append(inst.kv.kv_port)
            if inst.kv.lookup_rpc_port is not None:
                owned.append(inst.kv.lookup_rpc_port)
        if inst.parallel.dp_rpc_port is not None:
            owned.append(inst.parallel.dp_rpc_port)
        for port in owned:
            if port in seen:
                raise TopologyError(
                    "host %s: port %d claimed by both %r and %r"
                    % (inst.host_ip, port, seen[port], inst.name)
                )
            seen[port] = inst.name
    if plan.proxy is not None:
        seen = host_ports.setdefault(plan.proxy.host_ip, {})
        if plan.proxy.port in seen:
            raise TopologyError(
                "host %s: proxy port %d collides with %r"
                % (plan.proxy.host_ip, plan.proxy.port, seen[plan.proxy.port])
            )
        seen[plan.proxy.port] = "proxy:%s" % (plan.proxy.container_name,)


__all__ = [
    "ADXL_PORT_HIGH",
    "ADXL_PORT_LOW",
    "ClusterPlan",
    "InstanceSpec",
    "KvEndpoint",
    "ParallelConfig",
    "ProxySpec",
    "TopologyError",
    "validate_cluster_plan",
]
