"""Generic nPmD cluster topology configuration & role detection (Python 3.7+)."""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from .env_parser import parse_env_file


class ClusterConfigError(ValueError):
    """Raised when cluster.env is invalid or inconsistent."""


@dataclass(frozen=True)
class NodeSpec:
    role: str           # "prefill" or "decode"
    index: int          # 1-based index (1..N)
    engine_id: str      # "p1", "d2", ...
    container_name: str # "dsv41-p1", "dsv41-d2", ...
    ip: str
    port: int
    kv_port: int
    lookup_rpc_port: int


@dataclass(frozen=True)
class ClusterConfig:
    env_file: str
    scalars: Dict[str, str]
    prefill_nodes: Tuple[NodeSpec, ...]
    decode_nodes: Tuple[NodeSpec, ...]
    image: str
    model: str
    served_name: str
    nic_name: str
    proxy_ip: str
    proxy_port: int
    proxy_workers: int
    proxy_prefill_affinity: bool
    kv_meta_host: str
    kv_meta_name: str
    kv_metrics_port: int
    runtime_root: str

    @property
    def p_count(self) -> int:
        return len(self.prefill_nodes)

    @property
    def d_count(self) -> int:
        return len(self.decode_nodes)

    @property
    def topology(self) -> str:
        return "%dP%dD" % (self.p_count, self.d_count)

    def get_prefill(self, index: int) -> NodeSpec:
        if index < 1 or index > self.p_count:
            raise ClusterConfigError(
                "requested p%d, but %s defines only %d Prefill node(s) (%s)"
                % (index, self.env_file, self.p_count, self.topology)
            )
        return self.prefill_nodes[index - 1]

    def get_decode(self, index: int) -> NodeSpec:
        if index < 1 or index > self.d_count:
            raise ClusterConfigError(
                "requested d%d, but %s defines only %d Decode node(s) (%s)"
                % (index, self.env_file, self.d_count, self.topology)
            )
        return self.decode_nodes[index - 1]

    def format_endpoints(self, role: str) -> str:
        nodes = self.prefill_nodes if role == "prefill" else self.decode_nodes
        return ", ".join("%s:%d" % (n.ip, n.port) for n in nodes)


def parse_bool(value: str, name: str) -> bool:
    low = value.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ClusterConfigError("%s=%r (expected 0|1|true|false)" % (name, value))


def _parse_int(value: str, name: str) -> int:
    try:
        return int(value.strip())
    except ValueError:
        raise ClusterConfigError("%s=%r (expected integer)" % (name, value))


def _resolve_list(
    name: str,
    scalars: Mapping[str, str],
    arrays: Mapping[str, List[str]],
    caller: Optional[Mapping[str, str]] = None,
) -> List[str]:
    if caller is not None:
        caller_val = caller.get(name, "").strip()
        if caller_val:
            return caller_val.split()
    if name in arrays:
        return list(arrays[name])
    raw = scalars.get(name, "").strip()
    if raw:
        return raw.split()
    return []


def _collect_legacy_ips(prefix: str, scalars: Mapping[str, str]) -> List[str]:
    out: List[str] = []
    idx = 1
    while True:
        val = scalars.get("%s%d_IP" % (prefix, idx), "").strip()
        if not val:
            break
        out.append(val)
        idx += 1
    return out


def _resolve_per_node_ints(
    arr_name: str,
    count: int,
    prefix: str,
    suffix: str,
    mode: str,
    base_or_default: int,
    scalars: Mapping[str, str],
    arrays: Mapping[str, List[str]],
    caller: Optional[Mapping[str, str]] = None,
) -> List[int]:
    explicit = _resolve_list(arr_name, scalars, arrays, caller=caller)
    if explicit and len(explicit) != count:
        raise ClusterConfigError(
            "%s has %d entries, expected %d (matching %s_IPS)"
            % (arr_name, len(explicit), count, prefix)
        )
    out: List[int] = []
    for idx in range(count):
        one_based = idx + 1
        legacy_key = "%s%d_%s" % (prefix, one_based, suffix)
        caller_legacy = caller.get(legacy_key, "").strip() if caller is not None else ""
        if caller_legacy:
            val_str = caller_legacy
        elif explicit and explicit[idx]:
            val_str = explicit[idx]
        else:
            legacy_val = scalars.get(legacy_key, "").strip()
            if legacy_val:
                val_str = legacy_val
            elif mode == "seq":
                val_str = str(base_or_default + one_based)
            else:
                val_str = str(base_or_default)
        out.append(_parse_int(val_str, "%s[%d]" % (arr_name, idx)))
    return out


def load_cluster_config(
    env_file: str,
    caller_env: Optional[Mapping[str, str]] = None,
) -> ClusterConfig:
    """Load cluster.env and resolve generic nPmD topology (caller env overrides file defaults)."""
    caller = dict(caller_env) if caller_env is not None else dict(os.environ)
    file_scalars, file_arrays = parse_env_file(env_file, base_env=caller)

    # Effective scalar map: file values first, then non-empty caller env overrides
    effective: Dict[str, str] = dict(file_scalars)
    for k, v in caller.items():
        if v != "":
            effective[k] = v

    p_ips = _resolve_list("P_IPS", effective, file_arrays, caller=caller)
    if not p_ips:
        p_ips = _collect_legacy_ips("P", effective)

    d_ips = _resolve_list("D_IPS", effective, file_arrays, caller=caller)
    if not d_ips:
        d_ips = _collect_legacy_ips("D", effective)

    if len(p_ips) < 1 or len(d_ips) < 1:
        raise ClusterConfigError(
            "cluster.env must define at least 1 Prefill IP (P_IPS or P1_IP) "
            "and 1 Decode IP (D_IPS or D1_IP); got P=%d D=%d"
            % (len(p_ips), len(d_ips))
        )

    p_port_base = _parse_int(effective.get("P_PORT_BASE", "8100"), "P_PORT_BASE")
    d_port_base = _parse_int(effective.get("D_PORT_BASE", "8200"), "D_PORT_BASE")
    p_kv_base = _parse_int(effective.get("P_KV_PORT_BASE", "30000"), "P_KV_PORT_BASE")
    d_kv_base = _parse_int(effective.get("D_KV_PORT_BASE", "31000"), "D_KV_PORT_BASE")

    p_ports = _resolve_per_node_ints(
        "P_PORTS", len(p_ips), "P", "PORT", "seq", p_port_base, effective, file_arrays, caller=caller
    )
    d_ports = _resolve_per_node_ints(
        "D_PORTS", len(d_ips), "D", "PORT", "seq", d_port_base, effective, file_arrays, caller=caller
    )
    p_kv_ports = _resolve_per_node_ints(
        "P_KV_PORTS", len(p_ips), "P", "KV_PORT", "seq", p_kv_base, effective, file_arrays, caller=caller
    )
    d_kv_ports = _resolve_per_node_ints(
        "D_KV_PORTS", len(d_ips), "D", "KV_PORT", "seq", d_kv_base, effective, file_arrays, caller=caller
    )
    p_lookup = _resolve_per_node_ints(
        "P_LOOKUP_RPC_PORTS", len(p_ips), "P", "LOOKUP_RPC_PORT", "const", 0, effective, file_arrays, caller=caller
    )
    d_lookup = _resolve_per_node_ints(
        "D_LOOKUP_RPC_PORTS", len(d_ips), "D", "LOOKUP_RPC_PORT", "const", 1, effective, file_arrays, caller=caller
    )

    prefill_nodes = tuple(
        NodeSpec(
            role="prefill",
            index=i + 1,
            engine_id="p%d" % (i + 1),
            container_name="dsv41-p%d" % (i + 1),
            ip=p_ips[i],
            port=p_ports[i],
            kv_port=p_kv_ports[i],
            lookup_rpc_port=p_lookup[i],
        )
        for i in range(len(p_ips))
    )
    decode_nodes = tuple(
        NodeSpec(
            role="decode",
            index=i + 1,
            engine_id="d%d" % (i + 1),
            container_name="dsv41-d%d" % (i + 1),
            ip=d_ips[i],
            port=d_ports[i],
            kv_port=d_kv_ports[i],
            lookup_rpc_port=d_lookup[i],
        )
        for i in range(len(d_ips))
    )

    # Detect duplicate (ip, port) or (ip, kv_port) collisions on the same host
    seen_http: Dict[Tuple[str, int], str] = {}
    seen_kv: Dict[Tuple[str, int], str] = {}
    for node in list(prefill_nodes) + list(decode_nodes):
        hk = (node.ip, node.port)
        if hk in seen_http:
            raise ClusterConfigError(
                "duplicate HTTP endpoint %s:%d shared by %s and %s"
                % (node.ip, node.port, seen_http[hk], node.engine_id)
            )
        seen_http[hk] = node.engine_id
        kk = (node.ip, node.kv_port)
        if kk in seen_kv:
            raise ClusterConfigError(
                "duplicate KV port %s:%d shared by %s and %s"
                % (node.ip, node.kv_port, seen_kv[kk], node.engine_id)
            )
        seen_kv[kk] = node.engine_id

    nic_name = effective.get("PD_NIC") or effective.get("NIC_NAME", "bond0")
    proxy_ip = effective.get("PROXY_IP") or p_ips[0]
    proxy_port = _parse_int(effective.get("PROXY_PORT", "8000"), "PROXY_PORT")
    proxy_workers = _parse_int(effective.get("PROXY_WORKERS", "4"), "PROXY_WORKERS")
    proxy_affinity = parse_bool(
        effective.get("PROXY_PREFILL_AFFINITY", "1"), "PROXY_PREFILL_AFFINITY"
    )
    kv_meta_host = effective.get("KV_META_HOST") or p_ips[0]
    kv_meta_name = effective.get("KV_META_NAME", "dsv41-pd-mmc-meta")
    kv_metrics_port = _parse_int(effective.get("KV_METRICS_PORT", "8100"), "KV_METRICS_PORT")

    return ClusterConfig(
        env_file=env_file,
        scalars=effective,
        prefill_nodes=prefill_nodes,
        decode_nodes=decode_nodes,
        image=effective.get("IMAGE", ""),
        model=effective.get("MODEL", ""),
        served_name=effective.get("SERVED_NAME", "DeepSeek-V4.1-Flash"),
        nic_name=nic_name,
        proxy_ip=proxy_ip,
        proxy_port=proxy_port,
        proxy_workers=proxy_workers,
        proxy_prefill_affinity=proxy_affinity,
        kv_meta_host=kv_meta_host,
        kv_meta_name=kv_meta_name,
        kv_metrics_port=kv_metrics_port,
        runtime_root=effective.get("RUNTIME_ROOT", "/data/dsv41-pd/runtime"),
    )


def get_nic_ipv4_addrs(nic: str) -> List[str]:
    """Query IPv4 addresses bound to a local Linux NIC via `ip -4 -o addr show dev`."""
    try:
        proc = subprocess.run(
            ["ip", "-4", "-o", "addr", "show", "dev", nic],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
    except OSError as exc:
        raise ClusterConfigError("`ip` command unavailable while inspecting NIC %r: %s" % (nic, exc))
    if proc.returncode != 0:
        raise ClusterConfigError("NIC %r not found or `ip` failed: %s" % (nic, proc.stderr.strip()))
    ips: List[str] = []
    for line in proc.stdout.splitlines():
        m = re.search(r"\binet\s+([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)/", line)
        if m:
            ips.append(m.group(1))
    return ips


def match_local_roles(cfg: ClusterConfig, nic_ips: List[str]) -> List[NodeSpec]:
    """Return all NodeSpec entries whose IP appears in nic_ips."""
    ip_set = set(nic_ips)
    matches: List[NodeSpec] = []
    for node in cfg.prefill_nodes:
        if node.ip in ip_set:
            matches.append(node)
    for node in cfg.decode_nodes:
        if node.ip in ip_set:
            matches.append(node)
    return matches


def detect_local_role(cfg: ClusterConfig, nic_ips: Optional[List[str]] = None) -> str:
    """Detect unique local role ('p<k>' or 'd<k>') from local NIC IPv4 addresses."""
    ips = nic_ips if nic_ips is not None else get_nic_ipv4_addrs(cfg.nic_name)
    matches = match_local_roles(cfg, ips)
    if len(matches) == 1:
        return matches[0].engine_id
    if not matches:
        raise ClusterConfigError(
            "none of P_IPS/D_IPS matched local NIC %s (%s); specify p<k>|d<k> explicitly"
            % (cfg.nic_name, " ".join(ips))
        )
    ids = " ".join(m.engine_id for m in matches)
    raise ClusterConfigError(
        "multiple roles matched local NIC %s (%s); specify p<k>|d<k> explicitly"
        % (cfg.nic_name, ids)
    )
