"""Model-agnostic launcher foundation (pure stdlib, Python 3.7+).

Plan-side modules (``soc``, ``topology``, ``docker_spec``) are pure: frozen
dataclasses plus deterministic builder/validator functions.  Only
``runtime`` touches subprocess/docker/npu-smi, and even there every entry
point accepts an injectable runner for testing.
"""
from __future__ import annotations

from .base_config import (
    ALLOWLIST,
    BaseConfig,
    load_base_config,
    parse_base_conf_text,
    probe_jemalloc,
    probe_pgo_dest,
    tree_dir_name,
)
from .docker_spec import (
    ContainerSpec,
    VolumeMount,
    build_davinci_devices,
    format_shell_command,
    render_docker_run,
)
from .kv_offload import (
    KV_TRANSFER_CONFIG_JSON,
    KvOffloadError,
    KvOffloadPlan,
    build_kv_offload_plan,
    ensure_kv_offload_runtime,
    setup_kv_offload,
    verify_kv_tree_fix,
)
from .soc import (
    SOC_ALIASES,
    SOC_REGISTRY,
    BoardInfo,
    NpuSmiInfo,
    SocProfile,
    detect_soc,
    lookup_soc_profile,
    parse_npu_smi_board,
    parse_npu_smi_info,
)
from .topology import (
    ClusterPlan,
    InstanceSpec,
    KvEndpoint,
    ParallelConfig,
    ProxySpec,
    TopologyError,
    validate_cluster_plan,
)

__version__ = "0.1.0"

__all__ = [
    "ALLOWLIST",
    "KV_TRANSFER_CONFIG_JSON",
    "SOC_ALIASES",
    "SOC_REGISTRY",
    "BaseConfig",
    "BoardInfo",
    "ClusterPlan",
    "ContainerSpec",
    "InstanceSpec",
    "KvEndpoint",
    "KvOffloadError",
    "KvOffloadPlan",
    "NpuSmiInfo",
    "ParallelConfig",
    "ProxySpec",
    "SocProfile",
    "TopologyError",
    "VolumeMount",
    "__version__",
    "build_davinci_devices",
    "build_kv_offload_plan",
    "detect_soc",
    "ensure_kv_offload_runtime",
    "format_shell_command",
    "load_base_config",
    "lookup_soc_profile",
    "parse_base_conf_text",
    "parse_npu_smi_board",
    "parse_npu_smi_info",
    "probe_jemalloc",
    "probe_pgo_dest",
    "render_docker_run",
    "setup_kv_offload",
    "tree_dir_name",
    "validate_cluster_plan",
    "verify_kv_tree_fix",
]
