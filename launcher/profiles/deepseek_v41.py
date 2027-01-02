"""DeepSeek-V4.1-Flash model adapter (A3 migration of start-pd-a3.sh).

Encapsulates every model-specific behavior previously hard-coded in the
796-line shell launcher: OPP path assembly, shared/topology decode
optimization toggles, exact Mooncake/MultiConnector KV-transfer JSON,
per-role/per-topology ``vllm serve`` flags, and the multi-process container
scripts (DP loops, per-instance static-kernel workdirs) whose semantics
match the shell heredocs line-for-line.  Pure builders only: no subprocess,
no file writes (``launcher/a3_pd.py`` owns filesystem/runtime effects).
"""
from __future__ import annotations

import os
import shlex
from typing import Dict, List, Mapping, Optional, Sequence

from ..core.docker_spec import VolumeMount
from ..core.soc import SocProfile
from ..core.topology import InstanceSpec
from .base import BaseStack, ModelAdapter
from .presets import resolve_preset

PROXY_SCRIPT_PATH = (
    "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/"
    "load_balance_proxy_server_example.py"
)

_CHAT_KWARGS = '{"enable_thinking": false}'
_SPECULATIVE = '{"num_speculative_tokens": 5, "method": "dspark"}'
_ENGRAM_SHARED = '{"cpu_offload": true, "dp_shared_memory": true}'
_ENGRAM_PLAIN = '{"cpu_offload": true}'
_COMPILATION_DECODE = (
    '{"cudagraph_mode": "FULL_DECODE_ONLY", '
    '"cudagraph_capture_sizes": [6, 12, 24, 48, 96, 192]}'
)
_ADDL_PREFILL_16 = (
    '{"enable_cpu_binding": true, "weight_nz_mode": 2, "enable_fused_mc2": 3, '
    '"enable_flashcomm1": false, "multistream_overlap_shared_expert": false, '
    '"enable_shared_expert_dp": true, "enable_pcp_o_proj_weight_sharding": false}'
)
_ADDL_PREFILL_8_TEMPLATE = (
    '{"enable_cpu_binding": true, "weight_nz_mode": 2, "enable_fused_mc2": 3, '
    '"enable_flashcomm1": false, "multistream_overlap_shared_expert": false, '
    '"enable_shared_expert_dp": %s, "enable_pcp_o_proj_weight_sharding": false}'
)
_ADDL_DECODE = (
    '{"ascend_compilation_config": {"enable_npugraph_ex": false, '
    '"enable_static_kernel": true}, "enable_cpu_binding": true, '
    '"weight_nz_mode": 2, "recompute_scheduler_enable": true, '
    '"enable_fused_mc2": 0, "enable_shared_expert_dp": false, '
    '"multistream_overlap_shared_expert": true, '
    '"multistream_dsv4_dsa_overlap": false, '
    '"multistream_engram_overlap": false}'
)
_LD_LIBRARY_PATH_LINE = (
    'export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages/'
    'memcache_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib/"'
)
_MMC_DEFAULT_PATH = "/data/config/mmc-local.conf"

_PREFILL_DISABLES = (
    "DSV41_OPT_ASYNC_DEV_META",
    "DSV41_OPT_EP8_MOE",
    "DSV41_OPT_EP8_FORCE_ALLGATHER",
    "DSV41_OPT_MHC",
    "DSV41_OPT_QB8",
    "DSV41_OPT_W8A8_NZ",
    "DSV41_OPT_MOE_W4A8_A3",
    "DSV41_OPT_ROPE_SCATTER_A2",
    "DSV41_OPT_MOE_INIT_REUSE_DQ",
    "DSV41_OPT_HOP8_AR",
    "DSV41_OPT_HOP8_FUSE_ADD",
)


def _env_or(env, key, default):
    # type: (Mapping[str, str], str, str) -> str
    value = env.get(key, "")
    return value if value else default


def _nic(env):
    # type: (Mapping[str, str]) -> str
    return env.get("PD_NIC") or env.get("NIC_NAME") or "bond0"


def _topology_name(soc, env):
    # type: (SocProfile, Mapping[str, str]) -> str
    if soc.arch_family == "a3":
        return env.get("A3_TOPOLOGY") or "dp2_tp8_ep16"
    return env.get("TOPOLOGY") or "nPmD"


def build_opp_path(include_qli, env):
    # type: (bool, Mapping[str, str]) -> str
    """Colon-joined ASCEND_CUSTOM_OPP_PATH (QLI first, then INT8KV, then base)."""
    parts = []
    if include_qli and env.get("CUSTOM_OPP_QLI_V2"):
        parts.append("/workspace/custom_opp_qli_v2/vendors/custom_transformer")
    if env.get("CUSTOM_OPP_INT8KV"):
        parts.append("/workspace/custom_opp_int8kv/vendors/custom_transformer")
    parts.append(
        "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    )
    return ":".join(parts)


def kv_transfer_config(role, kv_port, engine_id, kv_offload):
    # type: (str, int, str, bool) -> str
    """Exact --kv-transfer-config JSON (compact, shell-identical key order)."""
    role_word = "kv_producer" if role == "prefill" else "kv_consumer"
    port_str = str(kv_port)
    if not kv_offload:
        return (
            '{"kv_connector":"MooncakeConnectorV2","kv_role":"%s",'
            '"kv_port":"%s","engine_id":"%s"}' % (role_word, port_str, engine_id)
        )
    layerwise = "true" if role == "prefill" else "false"
    return (
        '{"kv_connector":"MultiConnector","kv_role":"%s",'
        '"kv_port":"%s","engine_id":"%s",'
        '"kv_connector_extra_config":{"connectors":['
        '{"kv_connector":"MooncakeConnectorV2","kv_role":"%s","kv_port":"%s"},'
        '{"kv_connector":"AscendStoreConnector","kv_role":"%s",'
        '"kv_connector_extra_config":{"backend":"memcache",'
        '"lookup_rpc_port":"0","use_layerwise":%s}}]}}'
        % (role_word, port_str, engine_id, role_word, port_str, role_word, layerwise)
    )


class DeepSeekV41Adapter(ModelAdapter):
    """DeepSeek-V4.1-Flash profile for Ascend A2/A3 (see module docstring)."""

    model_id = "deepseek_v41"

    # -- base stack ---------------------------------------------------------
    def resolve_base_stack(self, soc, env):
        # type: (SocProfile, Mapping[str, str]) -> BaseStack
        if soc.arch_family == "a3":
            series = _env_or(env, "SERIES_FILE", "series.a3.conf")
            extra = (
                ("RUNTIME_ROOT", env.get("RUNTIME_ROOT", "")),
                ("CACHE_DIR", env.get("CACHE_DIR", "")),
                ("A3_KERNELS_DIR", env.get("A3_KERNELS_DIR", "")),
            )
        else:
            series = _env_or(env, "SERIES_FILE", "series.conf")
            extra = (("RUNTIME_ROOT", env.get("RUNTIME_ROOT", "")),)
        return BaseStack(
            image=env.get("IMAGE", ""),
            src_dir=env.get("SRC_DIR", ""),
            series_file=series,
            extra=extra,
        )

    # -- vLLM serve args ------------------------------------------------------
    def build_vllm_args(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> List[str]
        return self.build_rank_args(instance, soc, env, rank=0)

    def build_rank_args(self, instance, soc, env, rank=0):
        # type: (InstanceSpec, SocProfile, Mapping[str, str], int) -> List[str]
        """Concrete ``vllm serve`` argv for one rank of ``instance``."""
        topo = _topology_name(soc, env)
        preset = resolve_preset(soc, topo, instance.role)
        par = instance.parallel
        is_prefill = instance.role == "prefill"
        prefix = "P_" if is_prefill else "D_"
        gpu_util = _env_or(env, prefix + "GPU_UTIL", preset.gpu_util)
        bat = _env_or(env, prefix + "MAX_NUM_BATCHED_TOKENS", preset.max_num_batched_tokens)
        seqs = _env_or(env, prefix + "MAX_NUM_SEQS", preset.max_num_seqs)
        model = env.get("MODEL", "")
        served = _env_or(env, "SERVED_NAME", "DeepSeek-V4.1-Flash")
        maxlen = _env_or(env, "MAXLEN", "1048576")
        kv_dtype = _env_or(env, "KV_DTYPE", "int8_swa_bf16")
        port = instance.ports[rank] if rank < len(instance.ports) else instance.ports[0]

        kv = instance.kv
        if kv is not None:
            kv_port = kv.kv_port
            engine_id = kv.engine_id
        else:
            kv_port = int(_env_or(env, prefix + "KV_PORT", "30000" if is_prefill else "30100"))
            engine_id = "0" if is_prefill else "1"
        offload = env.get(prefix + "KV_OFFLOAD", "") == "1"
        if kv is not None and kv.kv_offload:
            offload = True
        kv_json = kv_transfer_config(instance.role, kv_port, engine_id, offload)

        single_p = topo == "single_node_1p1d"
        dp2_d = topo == "dp2_tp8_ep16" and not is_prefill
        args = ["vllm", "serve", model, "--host", "0.0.0.0", "--port", str(port)]
        if is_prefill and not single_p:
            args += [
                "--data-parallel-size", str(par.dp),
                "--data-parallel-rank", str(rank),
                "--data-parallel-address", env.get("P_IP", ""),
                "--data-parallel-rpc-port", _env_or(env, "P_DP_RPC_PORT", "12321"),
            ]
        elif dp2_d:
            args += [
                "--data-parallel-size", str(par.dp),
                "--data-parallel-rank", str(rank),
                "--data-parallel-address", env.get("D_IP", ""),
                "--data-parallel-rpc-port", _env_or(env, "D_DP_RPC_PORT", "12321"),
            ]
        args += [
            "--tensor-parallel-size", str(par.tp),
            "--prefill-context-parallel-size", str(par.pcp),
        ]
        if par.ep:
            args.append("--enable-expert-parallel")
        args += [
            "--default-chat-template-kwargs", _CHAT_KWARGS,
            "--seed", "1024",
            "--served-model-name", served,
            "--max-model-len", maxlen,
            "--max-num-batched-tokens", bat,
        ]
        if is_prefill and single_p:
            lpt = _env_or(env, "P_LONG_PREFILL_THRESHOLD", preset.long_prefill_threshold or "4096")
            args += ["--long-prefill-token-threshold", lpt]
        args += ["--max-num-seqs", seqs]
        if not is_prefill:
            args += ["--async-scheduling"]
        args += [
            "--block-size", "128",
        ]
        if kv_dtype != "auto":
            args += ["--kv-cache-dtype", kv_dtype]
        if is_prefill:
            args += [
                "--speculative-config", _SPECULATIVE,
                "--trust-remote-code",
            ]
        else:
            args += [
                "--no-enable-prefix-caching",
                "--no-swa-bounded-replay",
                "--trust-remote-code",
            ]
        args += [
            "--tokenizer-mode", "deepseek_v41",
            "--reasoning-parser", "deepseek_v41",
            "--tool-call-parser", "deepseek_v41",
            "--enable-auto-tool-choice",
            "--safetensors-load-strategy", "lazy",
            "--gpu-memory-utilization", gpu_util,
            "--quantization", "ascend",
        ]
        if is_prefill:
            args += [
                "--enforce-eager",
                "--swa-bounded-replay",
                "--enable-prefix-caching",
                "--enable-chunked-prefill",
                "--enable-prompt-tokens-details",
            ]
        else:
            args += ["--speculative-config", _SPECULATIVE, "--compilation-config", _COMPILATION_DECODE]
        args += ["--engram-config", _ENGRAM_SHARED if (not is_prefill and dp2_d) or (is_prefill and not single_p) else _ENGRAM_PLAIN]
        if is_prefill:
            if single_p:
                shared = _env_or(env, "P_SHARED_EXPERT_DP", "true")
                args += ["--additional-config", _ADDL_PREFILL_8_TEMPLATE % shared]
            else:
                args += ["--additional-config", _ADDL_PREFILL_16]
        else:
            args += ["--additional-config", _ADDL_DECODE]
        args += ["--kv-transfer-config", kv_json]
        return args

    def visible_devices(self, instance, rank=0):
        # type: (InstanceSpec, int) -> str
        chunk = instance.parallel.tp * instance.parallel.pcp
        if chunk <= 0:
            chunk = len(instance.devices) or 1
        part = instance.devices[rank * chunk:(rank + 1) * chunk]
        if not part:
            part = instance.devices
        return ",".join(str(d) for d in part)

    # -- extra env ------------------------------------------------------------
    def build_extra_env(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> Dict[str, str]
        """Ordered container exports for this instance (script-rendered)."""
        topo = _topology_name(soc, env)
        nic = _nic(env)
        hccl_env = dict(soc.default_hccl_env)
        expansion = hccl_env.get("HCCL_OP_EXPANSION_MODE", "AIV")
        out = {}  # type: Dict[str, str]
        if instance.role == "prefill":
            out["HCCL_IF_IP"] = env.get("P_IP", "")
            out["GLOO_SOCKET_IFNAME"] = nic
            out["TP_SOCKET_IFNAME"] = nic
            out["HCCL_SOCKET_IFNAME"] = nic
            out["VLLM_USE_V2_MODEL_RUNNER"] = "1"
            out["VLLM_USE_FASTOKENS"] = "1"
            out["VLLM_ENGINE_READY_TIMEOUT_S"] = "36000"
            out["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
            out["HCCL_EXEC_TIMEOUT"] = "3600"
            out["HCCL_BUFFSIZE"] = "1024"
            out["HCCL_OP_EXPANSION_MODE"] = expansion
            out["PYTHONHASHSEED"] = "0"
            out["ASCEND_CUSTOM_OPP_PATH"] = build_opp_path(False, env)
            out["MC_TRANSFER_TIMEOUT"] = _env_or(env, "MC_TRANSFER_TIMEOUT", "120000")
            for key in _PREFILL_DISABLES:
                out[key] = "0"
            if env.get("P_KV_OFFLOAD", "") == "1":
                out["MMC_LOCAL_CONFIG_PATH"] = _env_or(env, "MMC_LOCAL_CONFIG_PATH", _MMC_DEFAULT_PATH)
            return out

        # Decode (A3).  Shell order: VLLM runner flags, socket/HCCL, cache.
        out["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        out["VLLM_USE_FASTOKENS"] = "1"
        out["VLLM_ENGINE_READY_TIMEOUT_S"] = "36000"
        out["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
        out["HCCL_IF_IP"] = env.get("D_IP", "")
        out["GLOO_SOCKET_IFNAME"] = nic
        out["TP_SOCKET_IFNAME"] = nic
        out["HCCL_SOCKET_IFNAME"] = nic
        out["HCCL_EXEC_TIMEOUT"] = "3600"
        out["HCCL_BUFFSIZE"] = "1024"
        out["HCCL_OP_EXPANSION_MODE"] = expansion
        out["PYTHONHASHSEED"] = "0"
        cache_dir = env.get("CACHE_DIR", "")
        ep8_family = topo in ("2x_tp8_ep8", "single_node_1p1d")
        out["VLLM_CACHE_ROOT"] = cache_dir + ("/vllm_cache_ep8" if ep8_family else "/vllm_cache")
        out["VLLM_ASCEND_STATIC_KERNEL_OP_CACHE"] = "1"
        out["VLLM_ASCEND_STATIC_KERNEL_OP_CACHE_DIR"] = cache_dir + "/static_kernel_op_cache"
        out["ASCEND_CUSTOM_OPP_PATH"] = build_opp_path(True, env)
        out["MC_TRANSFER_TIMEOUT"] = _env_or(env, "MC_TRANSFER_TIMEOUT", "120000")

        kernels = env.get("A3_KERNELS_DIR", "")
        runtime_root = env.get("RUNTIME_ROOT", "")
        if ep8_family:
            out["DSV41_OPT_ASYNC_DEV_META"] = "0"
            out["DSV41_OPT_EP8_MOE"] = _env_or(env, "DSV41_OPT_EP8_MOE", "1")
            out["DSV41_OPT_EP8_MAX_T"] = _env_or(env, "DSV41_OPT_EP8_MAX_T", "48")
            out["DSV41_OPT_EP8_SO"] = kernels + "/ep8_a3/ep8_a3_op.so"
            out["DSV41_OPT_EP8_FORCE_ALLGATHER"] = _env_or(env, "DSV41_OPT_EP8_FORCE_ALLGATHER", "1")
            out["DSV41_OPT_HOP8_AR"] = _env_or(env, "DSV41_OPT_HOP8_AR", "1")
            out["DSV41_OPT_HOP8_MAX_M"] = _env_or(env, "DSV41_OPT_HOP8_MAX_M", "24")
            out["DSV41_OPT_HOP8_FUSE_ADD"] = _env_or(env, "DSV41_OPT_HOP8_FUSE_ADD", "1")
            out["DSV41_OPT_HOP8_SO"] = kernels + "/hop8_a3/hop8_a3.so"
            out["DSV41_OPT_ROPE_SCATTER_A2"] = _env_or(env, "DSV41_OPT_ROPE_SCATTER_A2", "1")
            out["DSV41_OPT_ROPE_MAX_M"] = _env_or(env, "DSV41_OPT_ROPE_MAX_M", "192")
            out["DSV41_OPT_ROPE_SCATTER_A2_SO"] = kernels + "/rope_scatter_a2/lx_rope_scatter.so"
            out["DSV41_OPT_MOE_INIT_REUSE_DQ"] = _env_or(env, "DSV41_OPT_MOE_INIT_REUSE_DQ", "1")
            out["DSV41_OPT_MOE_W4A8_A3"] = "0"
        else:
            out["DSV41_OPT_ASYNC_DEV_META"] = "0"
            out["DSV41_OPT_EP8_MOE"] = "0"
            out["DSV41_OPT_EP8_FORCE_ALLGATHER"] = "0"
            out["DSV41_OPT_ROPE_SCATTER_A2"] = "0"
            out["DSV41_OPT_MOE_INIT_REUSE_DQ"] = "0"
            out["DSV41_OPT_HOP8_AR"] = "0"
            out["DSV41_OPT_HOP8_FUSE_ADD"] = "0"

        out["DSV41_OPT_MHC"] = _env_or(env, "DSV41_OPT_MHC", "1")
        out["DSV41_OPT_REPLAY_SMLA_DEDUP"] = _env_or(env, "DSV41_OPT_REPLAY_SMLA_DEDUP", "1")
        out["DSV41_OPT_MHC_MAX_M"] = _env_or(env, "DSV41_OPT_MHC_MAX_M", "192")
        out["DSV41_OPT_MHC_CAPTURE_MAX_M"] = _env_or(env, "DSV41_OPT_MHC_CAPTURE_MAX_M", "96")
        if ep8_family:
            out["DSV41_OPT_MHC_FUSE_DQ"] = _env_or(env, "DSV41_OPT_MHC_FUSE_DQ", "1")
        else:
            out["DSV41_OPT_MHC_FUSE_DQ"] = "0"
        out["DSV41_OPT_MHC_FUSE_GATE"] = _env_or(env, "DSV41_OPT_MHC_FUSE_GATE", "1")
        out["DSV41_OPT_MHC_GATE_MAX_M"] = _env_or(env, "DSV41_OPT_MHC_GATE_MAX_M", "96")
        out["DSV41_OPT_MHC_SO"] = kernels + "/mhc_a3/mhc_a3.so"
        out["DSV41_OPT_QB8"] = _env_or(env, "DSV41_OPT_QB8", "1")
        out["DSV41_OPT_QB8_MODE"] = _env_or(env, "DSV41_OPT_QB8_MODE", "6")
        out["DSV41_OPT_QB8_MAX_M"] = _env_or(env, "DSV41_OPT_QB8_MAX_M", "192")
        out["DSV41_OPT_QB8_SO"] = kernels + "/qkv_a2/qkv910.so"
        out["DSV41_OPT_W8A8_NZ"] = _env_or(env, "DSV41_OPT_W8A8_NZ", "1")
        out["DSV41_OPT_W8NZ_SD_MAX_M"] = _env_or(env, "DSV41_OPT_W8NZ_SD_MAX_M", "192")
        out["DSV41_OPT_W8NZ_SGU_MAX_M"] = _env_or(env, "DSV41_OPT_W8NZ_SGU_MAX_M", "0")
        out["DSV41_OPT_W8A8_NZ_SO"] = kernels + "/w8a8_nz/lx_w8a8_nz.so"
        if ep8_family:
            out["DSV41_OPT_MARKERS_LOG"] = runtime_root + "/dsv41_a3_ep8_markers.log"
        else:
            out["DSV41_OPT_MOE_W4A8_A3"] = _env_or(env, "DSV41_OPT_MOE_W4A8_A3", "1")
            out["DSV41_OPT_MOE_W4A8_A3_SO"] = kernels + "/moe_w4a8_a3/liblx_moe_w4a8_a3.so"
            out["DSV41_OPT_MOE_W4A8_A3_MAX_M"] = _env_or(env, "DSV41_OPT_MOE_W4A8_A3_MAX_M", "384")
            out["DSV41_OPT_MOE_W4A8_A3_UP_TILE"] = _env_or(env, "DSV41_OPT_MOE_W4A8_A3_UP_TILE", "256")
            out["DSV41_OPT_MOE_W4A8_A3_UP_SCHED"] = _env_or(env, "DSV41_OPT_MOE_W4A8_A3_UP_SCHED", "2")
            out["DSV41_OPT_MOE_W4A8_A3_DOWN_TILE"] = _env_or(env, "DSV41_OPT_MOE_W4A8_A3_DOWN_TILE", "256")
            out["DSV41_OPT_MOE_W4A8_A3_DOWN_SCHED"] = _env_or(env, "DSV41_OPT_MOE_W4A8_A3_DOWN_SCHED", "4")
            out["DSV41_OPT_MARKERS_LOG"] = runtime_root + "/dsv41_a3_ep16_markers.log"
        out["VLLM_ASCEND_V41_A3_ASYNC_METADATA"] = _env_or(env, "VLLM_ASCEND_V41_A3_ASYNC_METADATA", "1")
        out["VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX"] = _env_or(env, "VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX", "1")
        out["VLLM_ASCEND_V41_TRITON_SLOT_MAPPING"] = "1"
        out["VLLM_ASCEND_V41_MOE_MASK_RANGE"] = "1"
        out["VLLM_ASCEND_V41_QLI_NO_CANDIDATE"] = "1"
        out["VLLM_ASCEND_V41_ENGRAM_WKV_TP"] = "1"
        out["VLLM_ASCEND_V41_TRITON_ROPE_SCATTER"] = "0"
        if env.get("D_KV_OFFLOAD", "") == "1":
            out["MMC_LOCAL_CONFIG_PATH"] = _env_or(env, "MMC_LOCAL_CONFIG_PATH", _MMC_DEFAULT_PATH)
        return out

    # -- extra mounts -----------------------------------------------------------
    def build_extra_mounts(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> List[VolumeMount]
        mounts = []  # type: List[VolumeMount]
        if instance.role == "decode":
            kernels_dir = env.get("A3_KERNELS_DIR", "")
            if kernels_dir and os.path.isdir(kernels_dir):
                mounts.append(VolumeMount(kernels_dir, kernels_dir, "ro"))
        int8kv = env.get("CUSTOM_OPP_INT8KV", "")
        if int8kv:
            mounts.append(VolumeMount(int8kv, "/workspace/custom_opp_int8kv", "ro"))
        if instance.role == "decode":
            qli = env.get("CUSTOM_OPP_QLI_V2", "")
            if qli:
                mounts.append(VolumeMount(qli, "/workspace/custom_opp_qli_v2", "ro"))
        offload_key = "P_KV_OFFLOAD" if instance.role == "prefill" else "D_KV_OFFLOAD"
        if env.get(offload_key, "") == "1":
            mmc_path = env.get("MMC_LOCAL_CONFIG_PATH", "")
            if mmc_path:
                parent = os.path.dirname(mmc_path)
                if parent:
                    mounts.append(VolumeMount(parent, parent, "ro"))
            startup = env.get("MMC_STARTUP_SCRIPT", "")
            if startup:
                parent = os.path.dirname(startup)
                if parent:
                    mounts.append(VolumeMount(parent, parent, "ro"))
        return mounts

    # -- validation ---------------------------------------------------------------
    def validate(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> None
        if instance.role in ("prefill", "decode") and instance.kv is None:
            raise ValueError(
                "instance %r (%s) requires a KV endpoint for PD serving"
                % (instance.name, instance.role)
            )
        if not env.get("MODEL"):
            raise ValueError("MODEL is not set (required to build vLLM serve args)")


def _export_lines(env_dict):
    # type: (Dict[str, str]) -> List[str]
    lines = []
    for key, value in env_dict.items():
        lines.append("export %s=%s" % (key, shlex.quote(value)))
    return lines


def _shell_line(args, replacements):
    # type: (List[str], Dict[int, str]) -> str
    """Join args with shlex quoting, substituting raw shell text at indexes."""
    parts = []
    for idx, arg in enumerate(args):
        if idx in replacements:
            parts.append(replacements[idx])
        else:
            parts.append(shlex.quote(arg))
    return " ".join(parts)


def _index_after(args, flag):
    # type: (List[str], str) -> int
    return args.index(flag) + 1


def build_prefill_script(instance, soc, env, adapter):
    # type: (InstanceSpec, SocProfile, Mapping[str, str], DeepSeekV41Adapter) -> str
    """Inner Prefill container script (semantics = start-pd-a3.sh heredocs)."""
    topo = _topology_name(soc, env)
    single = topo == "single_node_1p1d"
    offload = env.get("P_KV_OFFLOAD", "") == "1"
    kv = instance.kv
    kv_json = kv_transfer_config(
        "prefill", kv.kv_port if kv else 0, kv.engine_id if kv else "0", offload
    )
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", "", "unset https_proxy http_proxy"]
    lines.extend(_export_lines(adapter.build_extra_env(instance, soc, env)))
    lines.append("")
    lines.append("# Keep Decode-only AscendC kernels disabled on Prefill")
    if offload:
        lines.append(_LD_LIBRARY_PATH_LINE)
    lines.append("KV_CONFIG='%s'" % kv_json)
    lines.append("")
    args = adapter.build_rank_args(instance, soc, env, rank=0)
    kv_idx = _index_after(args, "--kv-transfer-config")
    if single:
        lines.append(
            "# 8-Die Prefill: PCP2 x TP4 + EP8 on Dies 0..7 (port %d)" % instance.ports[0]
        )
        lines.append("export ASCEND_RT_VISIBLE_DEVICES=%s" % shlex.quote(adapter.visible_devices(instance, 0)))
        lines.append("exec " + _shell_line(args, {kv_idx: '"$KV_CONFIG"'}))
    else:
        lines.append(
            "# DP%d x PCP4 x TP1 + EP on ports %d .. %d"
            % (instance.parallel.dp, instance.ports[0], instance.ports[-1])
        )
        last_rank = instance.parallel.dp - 1
        lines.append("for local_rank in $(seq 0 %d); do" % last_rank)
        chunk = instance.parallel.tp * instance.parallel.pcp
        terms = []
        for off in range(chunk):
            if off == 0:
                terms.append("$((local_rank * %d))" % chunk)
            else:
                terms.append("$((local_rank * %d + %d))" % (chunk, off))
        lines.append(
            '  export ASCEND_RT_VISIBLE_DEVICES="%s"' % ",".join(terms)
        )
        port_idx = _index_after(args, "--port")
        rank_idx = _index_after(args, "--data-parallel-rank")
        replacements = {
            port_idx: '"$((%d + local_rank))"' % instance.ports[0],
            rank_idx: '"$local_rank"',
            kv_idx: '"$KV_CONFIG"',
        }
        lines.append("  " + _shell_line(args, replacements) + " &")
        lines.append("  sleep 3")
        lines.append("done")
        lines.append("wait")
    return "\n".join(lines) + "\n"


def build_decode_script(instances, soc, env, adapter):
    # type: (Sequence[InstanceSpec], SocProfile, Mapping[str, str], DeepSeekV41Adapter) -> str
    """Inner Decode container script (dp2 loop or EP8 per-instance loop).

    ``instances`` holds the logical decode instance(s) of the plan (one for
    dp2/single, two for 2x_tp8_ep8), mirroring the shell's single-container
    multi-process layout.
    """
    instance = instances[0]
    topo = _topology_name(soc, env)
    ep8_family = topo in ("2x_tp8_ep8", "single_node_1p1d")
    offload = env.get("D_KV_OFFLOAD", "") == "1"
    cache_dir = env.get("CACHE_DIR", "")
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "unset https_proxy http_proxy VLLM_DISABLE_COMPILE_CACHE",
    ]
    lines.extend(_export_lines(adapter.build_extra_env(instance, soc, env)))
    lines.append("")
    if ep8_family:
        lines.append(
            "mkdir -p %s %s %s %s"
            % (
                shlex.quote(cache_dir + "/static_kernel_work_ep8_0"),
                shlex.quote(cache_dir + "/static_kernel_work_ep8_1"),
                shlex.quote(cache_dir + "/vllm_cache_ep8"),
                shlex.quote(cache_dir + "/static_kernel_op_cache"),
            )
        )
        lines.append("")
        inst_list = "0" if topo == "single_node_1p1d" else "0 1"
        lines.append("# A3 Decode (TP8+EP8, DP=1): AllGather + ep8_a3 + rope_scatter + mhc_fuse_dq")
        if offload:
            lines.append(_LD_LIBRARY_PATH_LINE)
        lines.append("for inst in %s; do" % inst_list)
        base_port = instance.ports[0]
        base_kv = instance.kv.kv_port if instance.kv else 0
        lines.append('  if [ "%s" = "single_node_1p1d" ]; then' % topo)
        lines.append('    DEVS="%s"' % adapter.visible_devices(instance, 0))
        lines.append('    PORT="%d"' % base_port)
        lines.append('    KV_PORT="%d"' % base_kv)
        lines.append('    ENG_ID="1"')
        lines.append('    WORKDIR="%s"' % (cache_dir + "/static_kernel_work_ep8_0"))
        lines.append('  elif [ "$inst" = "0" ]; then')
        lines.append('    DEVS="%s"' % adapter.visible_devices(instance, 0))
        lines.append('    PORT="%d"' % base_port)
        lines.append('    KV_PORT="%d"' % base_kv)
        lines.append('    ENG_ID="1"')
        lines.append('    WORKDIR="%s"' % (cache_dir + "/static_kernel_work_ep8_0"))
        lines.append("  else")
        if len(instances) > 1:
            second_devices = adapter.visible_devices(instances[1], 0)
        else:
            start = instance.devices[0] + len(instance.devices)
            second_devices = ",".join(
                str(d) for d in range(start, start + len(instance.devices))
            )
        lines.append('    DEVS="%s"' % second_devices)
        lines.append('    PORT="$((%d + 1))"' % base_port)
        lines.append('    KV_PORT="$((%d + 1))"' % base_kv)
        lines.append('    ENG_ID="2"')
        lines.append('    WORKDIR="%s"' % (cache_dir + "/static_kernel_work_ep8_1"))
        lines.append("  fi")
        lines.append("")
        if offload:
            lines.append(
                "  KV_CONFIG='{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_consumer\","
                "\"kv_port\":\"'\"$KV_PORT\"'\",\"engine_id\":\"'\"$ENG_ID\"'\","
                "\"kv_connector_extra_config\":{\"connectors\":["
                "{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_consumer\","
                "\"kv_port\":\"'\"$KV_PORT\"'\"},"
                "{\"kv_connector\":\"AscendStoreConnector\",\"kv_role\":\"kv_consumer\","
                "\"kv_connector_extra_config\":{\"backend\":\"memcache\","
                "\"lookup_rpc_port\":\"0\",\"use_layerwise\":false}}]}}'"
            )
        else:
            lines.append(
                "  KV_CONFIG='{\"kv_connector\":\"MooncakeConnectorV2\","
                "\"kv_role\":\"kv_consumer\",\"kv_port\":\"'\"$KV_PORT\"'\","
                "\"engine_id\":\"'\"$ENG_ID\"'\"}'"
            )
        lines.append("")
        lines.append("  (")
        lines.append('    cd "$WORKDIR"')
        lines.append('    export ASCEND_RT_VISIBLE_DEVICES="$DEVS"')
        args = adapter.build_rank_args(instance, soc, env, rank=0)
        replacements = {
            _index_after(args, "--port"): '"$PORT"',
            _index_after(args, "--kv-transfer-config"): '"$KV_CONFIG"',
        }
        lines.append("    exec " + _shell_line(args, replacements))
        lines.append("  ) &")
        lines.append("  sleep 5")
        lines.append("done")
        lines.append("wait")
        return "\n".join(lines) + "\n"

    # dp2_tp8_ep16
    workdir = cache_dir + "/static_kernel_work"
    lines.append(
        "mkdir -p %s %s %s"
        % (
            shlex.quote(workdir),
            shlex.quote(cache_dir + "/vllm_cache"),
            shlex.quote(cache_dir + "/static_kernel_op_cache"),
        )
    )
    lines.append("cd %s" % shlex.quote(workdir))
    lines.append("")
    lines.append("# A3 Decode (DP2xTP8+EP16) 20-AIC/40-AIV AscendC kernels")
    if offload:
        lines.append(_LD_LIBRARY_PATH_LINE)
    kv = instance.kv
    kv_json = kv_transfer_config(
        "decode", kv.kv_port if kv else 0, kv.engine_id if kv else "1", offload
    )
    lines.append("KV_CONFIG='%s'" % kv_json)
    lines.append("")
    lines.append("# 16 dies -> DP2 x TP8 + EP16 on ports %d .. %d" % (instance.ports[0], instance.ports[-1]))
    lines.append("for local_rank in 0 1; do")
    lines.append('  if [ "$local_rank" = "0" ]; then')
    lines.append('    export ASCEND_RT_VISIBLE_DEVICES="%s"' % adapter.visible_devices(instance, 0))
    lines.append("  else")
    lines.append('    export ASCEND_RT_VISIBLE_DEVICES="%s"' % adapter.visible_devices(instance, 1))
    lines.append("  fi")
    args = adapter.build_rank_args(instance, soc, env, rank=0)
    replacements = {
        _index_after(args, "--port"): '"$((%d + local_rank))"' % instance.ports[0],
        _index_after(args, "--data-parallel-rank"): '"$local_rank"',
        _index_after(args, "--kv-transfer-config"): '"$KV_CONFIG"',
    }
    lines.append("  " + _shell_line(args, replacements) + " &")
    lines.append("  sleep 3")
    lines.append("done")
    lines.append("wait")
    return "\n".join(lines) + "\n"


__all__ = [
    "PROXY_SCRIPT_PATH",
    "DeepSeekV41Adapter",
    "build_decode_script",
    "build_opp_path",
    "build_prefill_script",
    "kv_transfer_config",
]
