"""Python migration of start-pd-a3.sh (Ascend A3 multi-topology PD launcher).

Behavioral parity with the shell original: same env file
(``pd/cluster.a3.env``), defaults, single-node port shift, mounts, inner
container scripts, proxy command, status/stop semantics.  Env precedence:
non-empty caller env vars override file values (shell parity for
``A3_TOPOLOGY``; caller-wins for the rest, matching ``launcher.pd_cli``).
``prepare`` delegates to ``launcher.prepare`` (Phase C unified tree
preparation, including the optional BUILD_KERNELS docker build).
Plan/spec construction is pure; only script file writes and
``core.runtime`` calls touch the outside world.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .core import runtime as core_runtime
from .core.docker_spec import (
    ContainerSpec,
    VolumeMount,
    build_davinci_devices,
    format_shell_command,
    render_docker_run,
)
from .core.soc import SOC_REGISTRY, SocProfile, detect_soc, lookup_soc_profile, parse_npu_smi_info
from .core.topology import (
    ClusterPlan,
    InstanceSpec,
    KvEndpoint,
    ParallelConfig,
    ProxySpec,
    validate_cluster_plan,
)
from .env_parser import parse_env_file
from .prepare import prepare_tree
from .profiles.deepseek_v41 import (
    PROXY_SCRIPT_PATH,
    DeepSeekV41Adapter,
    build_decode_script,
    build_prefill_script,
)
from .profiles.presets import resolve_preset

USAGE_TEXT = """Unified Multi-Topology Ascend A3 (910C / 9362, 16-Die/node) PD launcher for DeepSeek V4.1-Flash.

Supported A3_TOPOLOGY modes (set in pd/cluster.a3.env or via env override):
  1. dp2_tp8_ep16 (default, 2-Node 1P1D):
     - P node (16 dies): DP4 x PCP4 x TP1 + EP  (ports 7100-7103), eager mode
     - D node (16 dies): DP2 x TP8 + EP16       (ports 7100-7101), MC2 + moe_w4a8_a3 (MAX_M=384)
  2. 2x_tp8_ep8 (2-Node 1P2D, low-concurrency fast decode + instance fault isolation):
     - P node (16 dies): DP4 x PCP4 x TP1 + EP  (ports 7100-7103), eager mode
     - D node (16 dies): 2 x independent (TP8 + EP8, DP=1) (ports 7100, 7101),
                         AllGather + ep20_mid + rope_scatter_a2 + mhc_fuse_dq
  3. single_node_1p1d (1-Node 1P1D, single 16-Die A3 server):
     - P container (Dies 0..7):  PCP2 x TP4 + EP8 (port 7100), eager mode, MegaMoe(mc2=3) + BAT=8192 + lpt=4096
     - D container (Dies 8..15): 1 x (TP8 + EP8, DP=1) (port 7102),
                                 AllGather + ep20_mid + rope_scatter_a2 + mhc_fuse_dq

Usage:
  bash start-pd-a3.sh prepare        # build patched A3 source tree (BUILD_KERNELS=1 also compiles all 6 .so)
  bash start-pd-a3.sh p | prefill    # start Prefill container
  bash start-pd-a3.sh d | decode     # start Decode container
  bash start-pd-a3.sh proxy          # start Load-Balance Proxy (CPU-only)
  bash start-pd-a3.sh status         # show A3 PD containers and 16-die NPU HBM
  bash start-pd-a3.sh stop           # stop A3 PD containers and wait for HBM drain

Pass DRY_RUN=1 to print the generated docker run command without launching."""

_TOPOLOGIES = ("dp2_tp8_ep16", "2x_tp8_ep8", "single_node_1p1d")
_ACTIONS = ("prepare", "p", "prefill", "d", "decode", "proxy", "status", "stop")
_DEFAULT_SOC_ID = "910c_9362_16die_64g"
_ADAPTER = DeepSeekV41Adapter()


class A3ConfigError(ValueError):
    """Raised when cluster.a3.env / caller env is invalid for A3 launch."""


def _get(env, key, default):
    # type: (Mapping[str, str], str, str) -> str
    value = env.get(key, "")
    return value if value else default


def _int(env, key, default):
    # type: (Mapping[str, str], str, int) -> int
    raw = _get(env, key, str(default))
    try:
        return int(raw.strip())
    except ValueError:
        raise A3ConfigError("%s=%r (expected integer)" % (key, raw))


def load_a3_env(env_file, caller_env=None):
    # type: (str, Optional[Mapping[str, str]]) -> Dict[str, str]
    """Load cluster.a3.env scalars; non-empty caller env vars win."""
    caller = dict(caller_env) if caller_env is not None else {}
    scalars, _arrays = parse_env_file(env_file, base_env=caller)
    merged = dict(scalars)
    for key, value in caller.items():
        if value != "":
            merged[key] = value
    return merged


def resolve_defaults(env):
    # type: (Mapping[str, str]) -> Dict[str, str]
    """Apply shell defaults + validate topology + single-node port shift."""
    out = dict(env)
    topology = _get(out, "A3_TOPOLOGY", "dp2_tp8_ep16")
    out["A3_TOPOLOGY"] = topology
    if topology not in _TOPOLOGIES:
        raise A3ConfigError(
            "unknown A3_TOPOLOGY=%r (expected: dp2_tp8_ep16|2x_tp8_ep8|single_node_1p1d)"
            % (topology,)
        )
    defaults = {
        "DRY_RUN": "0",
        "BUILD_KERNELS": "0",
        "P_NAME": "dsv41-a3-p",
        "D_NAME": "dsv41-a3-d",
        "PROXY_NAME": "dsv41-a3-proxy",
        "P_PORT_BASE": "7100",
        "D_PORT_BASE": "7100",
        "P_DP_RPC_PORT": "12321",
        "D_DP_RPC_PORT": "12321",
        "P_KV_PORT": "30000",
        "D_KV_PORT": "30100",
        "MC_TRANSFER_TIMEOUT": "120000",
        "MAXLEN": "1048576",
        "KV_DTYPE": "int8_swa_bf16",
        "SERVED_NAME": "DeepSeek-V4.1-Flash",
        "PROXY_PORT": "8000",
        "PROXY_WORKERS": "4",
        "NIC_NAME": "bond0",
    }
    for key, value in defaults.items():
        if not out.get(key):
            out[key] = value
    if topology == "single_node_1p1d" and out["D_PORT_BASE"] == out["P_PORT_BASE"]:
        out["D_PORT_BASE"] = str(int(out["P_PORT_BASE"]) + 2)
    return out


def _parallel(preset):
    # type: (object) -> ParallelConfig
    return ParallelConfig(dp=preset.dp, tp=preset.tp, pcp=preset.pcp, ep=preset.ep)


def build_cluster_plan(env, soc=None):
    # type: (Mapping[str, str], Optional[SocProfile]) -> ClusterPlan
    """Build + validate the ClusterPlan for the resolved A3 env."""
    resolved = resolve_defaults(env)
    topology = resolved["A3_TOPOLOGY"]
    if soc is None:
        soc = lookup_soc_profile(_get(resolved, "SOC_ID", _DEFAULT_SOC_ID))
    p_preset = resolve_preset(soc, topology, "prefill")
    d_preset = resolve_preset(soc, topology, "decode")
    p_base = _int(resolved, "P_PORT_BASE", 7100)
    d_base = _int(resolved, "D_PORT_BASE", 7100)
    p_kv = _int(resolved, "P_KV_PORT", 30000)
    d_kv = _int(resolved, "D_KV_PORT", 30100)
    p_name = resolved["P_NAME"]
    d_name = resolved["D_NAME"]

    if topology == "single_node_1p1d":
        p_devices = tuple(range(0, 8))
        p_ports = (p_base,)
    else:
        p_devices = tuple(range(0, 16))
        p_ports = tuple(p_base + i for i in range(p_preset.dp))
    prefill = InstanceSpec(
        name=p_name,
        role="prefill",
        host_ip=resolved.get("P_IP", ""),
        container_name=p_name,
        devices=p_devices,
        ports=p_ports,
        parallel=_parallel(p_preset),
        kv=KvEndpoint(
            kv_port=p_kv, engine_id="0",
            kv_offload=resolved.get("P_KV_OFFLOAD", "") == "1",
        ),
    )

    decode_instances = []  # type: List[InstanceSpec]
    d_offload = resolved.get("D_KV_OFFLOAD", "") == "1"
    if topology == "dp2_tp8_ep16":
        decode_instances.append(
            InstanceSpec(
                name=d_name, role="decode", host_ip=resolved.get("D_IP", ""),
                container_name=d_name, devices=tuple(range(0, 16)),
                ports=(d_base, d_base + 1), parallel=_parallel(d_preset),
                kv=KvEndpoint(kv_port=d_kv, engine_id="1", kv_offload=d_offload),
            )
        )
    elif topology == "2x_tp8_ep8":
        decode_instances.append(
            InstanceSpec(
                name=d_name + "-0", role="decode", host_ip=resolved.get("D_IP", ""),
                container_name=d_name, devices=tuple(range(0, 8)),
                ports=(d_base,), parallel=_parallel(d_preset),
                kv=KvEndpoint(kv_port=d_kv, engine_id="1", kv_offload=d_offload),
            )
        )
        decode_instances.append(
            InstanceSpec(
                name=d_name + "-1", role="decode", host_ip=resolved.get("D_IP", ""),
                container_name=d_name, devices=tuple(range(8, 16)),
                ports=(d_base + 1,), parallel=_parallel(d_preset),
                kv=KvEndpoint(kv_port=d_kv + 1, engine_id="2", kv_offload=d_offload),
            )
        )
    else:  # single_node_1p1d
        decode_instances.append(
            InstanceSpec(
                name=d_name, role="decode", host_ip=resolved.get("D_IP", ""),
                container_name=d_name, devices=tuple(range(8, 16)),
                ports=(d_base,), parallel=_parallel(d_preset),
                kv=KvEndpoint(kv_port=d_kv, engine_id="1", kv_offload=d_offload),
            )
        )

    instances = tuple([prefill] + decode_instances)
    proxy = ProxySpec(
        host_ip=_get(resolved, "PROXY_IP", resolved.get("P_IP", "")),
        container_name=resolved["PROXY_NAME"],
        port=_int(resolved, "PROXY_PORT", 8000),
        workers=_int(resolved, "PROXY_WORKERS", 4),
        prefill_endpoints=tuple(
            "%s:%d" % (resolved.get("P_IP", ""), p) for p in p_ports
        ),
        decode_endpoints=tuple(
            "%s:%d" % (resolved.get("D_IP", ""), p)
            for inst in decode_instances
            for p in inst.ports
        ),
        prefill_affinity=resolved.get("PROXY_PREFILL_AFFINITY", "") in ("1", "true", "True"),
    )
    plan = ClusterPlan(soc=soc, topology_name=topology, instances=instances, proxy=proxy)
    validate_cluster_plan(plan)
    for inst in instances:
        _ADAPTER.validate(inst, soc, resolved)
    return plan


def _driver_mounts(soc):
    # type: (SocProfile) -> List[VolumeMount]
    return [VolumeMount(h, c) for (h, c) in soc.default_driver_mounts]


def _base_mounts(role, env):
    # type: (str, Mapping[str, str]) -> List[VolumeMount]
    model = env.get("MODEL", "")
    runtime = env.get("RUNTIME_ROOT", "")
    src = env.get("SRC_DIR", "")
    mounts = [
        VolumeMount(model, model, "ro"),
        VolumeMount(runtime, runtime, "rw"),
    ]
    if role == "decode":
        cache = env.get("CACHE_DIR", "")
        mounts.append(VolumeMount(cache, cache, "rw"))
    mounts.append(VolumeMount(src + "/vllm", "/vllm-workspace/vllm", "ro"))
    mounts.append(VolumeMount(src + "/vllm-ascend", "/vllm-workspace/vllm-ascend", "ro"))
    return mounts


def _container_command(env, offload_key, script_path):
    # type: (Mapping[str, str], str, str) -> Tuple[str, ...]
    startup = env.get("MMC_STARTUP_SCRIPT", "")
    if env.get(offload_key, "") == "1" and startup:
        wrap = "sh '%s' > /dev/null 2>&1 & exec bash '%s'" % (startup, script_path)
        return ("bash", "-c", wrap)
    return ("bash", script_path)


def build_prefill_spec(env, soc, plan):
    # type: (Mapping[str, str], SocProfile, ClusterPlan) -> ContainerSpec
    resolved = resolve_defaults(env)
    inst = [i for i in plan.instances if i.role == "prefill"][0]
    script_name = (
        "run_prefill_a3_8die.sh"
        if plan.topology_name == "single_node_1p1d"
        else "run_prefill_a3.sh"
    )
    script_path = resolved.get("RUNTIME_ROOT", "") + "/" + script_name
    mounts = _driver_mounts(soc) + _base_mounts("prefill", resolved)
    mounts += _ADAPTER.build_extra_mounts(inst, soc, resolved)
    return ContainerSpec(
        name=inst.container_name,
        image=resolved.get("IMAGE", ""),
        command=_container_command(resolved, "P_KV_OFFLOAD", script_path),
        devices=build_davinci_devices(inst.devices),
        mounts=tuple(mounts),
        env=(),
        network="host",
        ipc="host",
        privileged=True,
        detach=True,
    )


def build_decode_spec(env, soc, plan):
    # type: (Mapping[str, str], SocProfile, ClusterPlan) -> ContainerSpec
    resolved = resolve_defaults(env)
    decodes = [i for i in plan.instances if i.role == "decode"]
    topo = plan.topology_name
    if topo == "single_node_1p1d":
        script_name = "run_decode_a3_single_ep8.sh"
    elif topo == "2x_tp8_ep8":
        script_name = "run_decode_a3_2xep8.sh"
    else:
        script_name = "run_decode_a3.sh"
    script_path = resolved.get("RUNTIME_ROOT", "") + "/" + script_name
    all_devices = []
    for inst in decodes:
        for die in inst.devices:
            if die not in all_devices:
                all_devices.append(die)
    mounts = _driver_mounts(soc) + _base_mounts("decode", resolved)
    mounts += _ADAPTER.build_extra_mounts(decodes[0], soc, resolved)
    return ContainerSpec(
        name=decodes[0].container_name,
        image=resolved.get("IMAGE", ""),
        command=_container_command(resolved, "D_KV_OFFLOAD", script_path),
        devices=build_davinci_devices(tuple(all_devices)),
        mounts=tuple(mounts),
        env=(),
        network="host",
        ipc="host",
        privileged=True,
        detach=True,
    )


def build_proxy_spec(env, soc, plan, extra_args=()):
    # type: (Mapping[str, str], SocProfile, ClusterPlan, Sequence[str]) -> ContainerSpec
    resolved = resolve_defaults(env)
    proxy = plan.proxy
    if proxy is None:
        raise A3ConfigError("cluster plan has no proxy spec")
    p_inst = [i for i in plan.instances if i.role == "prefill"][0]
    d_insts = [i for i in plan.instances if i.role == "decode"]
    p_hosts = [p_inst.host_ip] * len(p_inst.ports) if plan.topology_name != "single_node_1p1d" else [p_inst.host_ip]
    p_ports = [str(p) for p in p_inst.ports]
    d_hosts = []
    d_ports = []
    for inst in d_insts:
        for p in inst.ports:
            d_hosts.append(inst.host_ip)
            d_ports.append(str(p))
    log_dir = resolved.get("RUNTIME_ROOT", "") + "/" + proxy.container_name
    src = resolved.get("SRC_DIR", "")
    command = [
        PROXY_SCRIPT_PATH,
        "--host", "0.0.0.0",
        "--port", str(proxy.port),
        "--workers", str(proxy.workers),
        "--prefiller-hosts",
    ] + p_hosts + ["--prefiller-ports"] + p_ports + ["--decoder-hosts"] + d_hosts + ["--decoder-ports"] + d_ports
    command.extend(extra_args)
    return ContainerSpec(
        name=proxy.container_name,
        image=resolved.get("IMAGE", ""),
        command=tuple(command),
        entrypoint="python3",
        mounts=(
            VolumeMount(log_dir, "/workspace/logs", "rw"),
            VolumeMount(src + "/vllm-ascend", "/vllm-workspace/vllm-ascend", "ro"),
        ),
        env=(),
        network="host",
        ipc="",
        privileged=False,
        detach=True,
        extra_docker_args=("--restart", "unless-stopped", "--security-opt", "seccomp=unconfined"),
    )


def _write_script(path, content):
    # type: (str, str) -> None
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    try:
        os.chmod(path, 0o755)
    except OSError:
        pass


def _ensure_dirs(env, role, topology):
    # type: (Mapping[str, str], str, str) -> None
    runtime = env.get("RUNTIME_ROOT", "")
    if runtime:
        os.makedirs(runtime, exist_ok=True)
    if role == "decode":
        cache = env.get("CACHE_DIR", "")
        if cache:
            os.makedirs(cache + "/static_kernel_op_cache", exist_ok=True)
            if topology == "dp2_tp8_ep16":
                os.makedirs(cache + "/vllm_cache", exist_ok=True)
                os.makedirs(cache + "/static_kernel_work", exist_ok=True)
            else:
                os.makedirs(cache + "/vllm_cache_ep8", exist_ok=True)
                os.makedirs(cache + "/static_kernel_work_ep8_0", exist_ok=True)
                os.makedirs(cache + "/static_kernel_work_ep8_1", exist_ok=True)


def _dry(env):
    # type: (Mapping[str, str]) -> bool
    return env.get("DRY_RUN", "") == "1"


def _print_dry(spec):
    # type: (ContainerSpec) -> None
    print("DRY_RUN: " + format_shell_command(render_docker_run(spec)))


def _action_prefill(env, soc, plan, runner):
    # type: (Mapping[str, str], SocProfile, ClusterPlan, object) -> int
    spec = build_prefill_spec(env, soc, plan)
    if _dry(env):
        _print_dry(spec)
        return 0
    _ensure_dirs(env, "prefill", plan.topology_name)
    inst = [i for i in plan.instances if i.role == "prefill"][0]
    script_path = spec.command[-1] if spec.command else ""
    content = build_prefill_script(inst, soc, env, _ADAPTER)
    if env.get("P_KV_OFFLOAD", "") == "1" and env.get("MMC_STARTUP_SCRIPT", ""):
        content_path = env.get("RUNTIME_ROOT", "") + (
            "/run_prefill_a3_8die.sh"
            if plan.topology_name == "single_node_1p1d"
            else "/run_prefill_a3.sh"
        )
        _write_script(content_path, content)
    else:
        _write_script(script_path, content)
    core_runtime.docker_rm_force(spec.name, runner=runner)
    result = core_runtime.docker_run(spec, runner=runner)
    if result.returncode == 0:
        if plan.topology_name == "single_node_1p1d":
            print(
                "[a3-pd] Prefill started (%s, topology=%s): PCP2 x TP4 + EP8 on %s:%d"
                % (spec.name, plan.topology_name, inst.host_ip, inst.ports[0])
            )
        else:
            print(
                "[a3-pd] Prefill started (%s, topology=%s): DP%d x PCP4 x TP1 + EP on %s:%d..%d"
                % (spec.name, plan.topology_name, inst.parallel.dp, inst.host_ip, inst.ports[0], inst.ports[-1])
            )
    return result.returncode


def _action_decode(env, soc, plan, runner):
    # type: (Mapping[str, str], SocProfile, ClusterPlan, object) -> int
    spec = build_decode_spec(env, soc, plan)
    if _dry(env):
        _print_dry(spec)
        return 0
    _ensure_dirs(env, "decode", plan.topology_name)
    decodes = tuple(i for i in plan.instances if i.role == "decode")
    script_path = spec.command[-1] if spec.command else ""
    content = build_decode_script(decodes, soc, env, _ADAPTER)
    if env.get("D_KV_OFFLOAD", "") == "1" and env.get("MMC_STARTUP_SCRIPT", ""):
        topo = plan.topology_name
        name = (
            "run_decode_a3_single_ep8.sh" if topo == "single_node_1p1d"
            else "run_decode_a3_2xep8.sh" if topo == "2x_tp8_ep8"
            else "run_decode_a3.sh"
        )
        _write_script(env.get("RUNTIME_ROOT", "") + "/" + name, content)
    else:
        _write_script(script_path, content)
    core_runtime.docker_rm_force(spec.name, runner=runner)
    result = core_runtime.docker_run(spec, runner=runner)
    if result.returncode == 0:
        first = decodes[0]
        if plan.topology_name == "single_node_1p1d":
            print(
                "[a3-pd] Decode started (%s, topology=single_node_1p1d): 1 x (TP8 + EP8, Dies 8..15) on %s:%d"
                % (spec.name, first.host_ip, first.ports[0])
            )
        elif plan.topology_name == "2x_tp8_ep8":
            print(
                "[a3-pd] Decode started (%s, topology=2x_tp8_ep8): 2 x independent (TP8 + EP8) on %s:%d..%d"
                % (spec.name, first.host_ip, first.ports[0], first.ports[-1])
            )
        else:
            print(
                "[a3-pd] Decode started (%s, topology=dp2_tp8_ep16): DP2 x TP8 + EP16 on %s:%d..%d"
                % (spec.name, first.host_ip, first.ports[0], first.ports[-1])
            )
    return result.returncode


def _action_proxy(env, soc, plan, extra_args, runner):
    # type: (Mapping[str, str], SocProfile, ClusterPlan, Sequence[str], object) -> int
    spec = build_proxy_spec(env, soc, plan, extra_args=extra_args)
    if _dry(env):
        _print_dry(spec)
        return 0
    log_dir = env.get("RUNTIME_ROOT", "") + "/" + spec.name
    if log_dir.strip("/"):
        os.makedirs(log_dir, exist_ok=True)
    core_runtime.docker_rm_force(spec.name, runner=runner)
    result = core_runtime.docker_run(spec, runner=runner)
    if result.returncode == 0:
        proxy = plan.proxy
        p_hosts = []
        p_ports = []
        for inst in plan.instances:
            if inst.role == "prefill":
                for p in inst.ports:
                    p_hosts.append(inst.host_ip)
                    p_ports.append(str(p))
        d_hosts = []
        d_ports = []
        for inst in plan.instances:
            if inst.role == "decode":
                for p in inst.ports:
                    d_hosts.append(inst.host_ip)
                    d_ports.append(str(p))
        print(
            "[a3-pd] Proxy started (%s, topology=%s) listening on 0.0.0.0:%d"
            % (spec.name, plan.topology_name, proxy.port if proxy else 0)
        )
        print("[a3-pd]   Prefillers: %s ports %s" % (" ".join(p_hosts), " ".join(p_ports)))
        print("[a3-pd]   Decoders:   %s ports %s" % (" ".join(d_hosts), " ".join(d_ports)))
    return result.returncode


def _action_status(env, runner):
    # type: (Mapping[str, str], object) -> int
    names = (env.get("P_NAME", ""), env.get("D_NAME", ""), env.get("PROXY_NAME", ""))
    try:
        result = core_runtime.run_command(
            ["docker", "ps", "-a", "--format", "table {{.Names}}\\t{{.Status}}\\t{{.Image}}"],
            runner=runner,
        )
        for line in result.stdout.splitlines():
            if "NAMES" in line or any(n and n in line for n in names):
                print(line)
    except (OSError, RuntimeError):
        pass
    try:
        text = core_runtime.query_npu_smi_info(runner=runner)
        for line in text.splitlines():
            if "910" in line or "65536" in line:
                print(line)
    except (OSError, RuntimeError):
        pass
    return 0


def _action_stop(env, runner, sleep_fn):
    # type: (Mapping[str, str], object, object) -> int
    names = [env.get("P_NAME", ""), env.get("D_NAME", ""), env.get("PROXY_NAME", "")]
    try:
        present = core_runtime.docker_ps_matching(runner=runner)
    except (OSError, RuntimeError):
        present = []
    for cname in names:
        if cname and cname in present:
            print("[a3-pd] Stopping %s..." % cname)
            core_runtime.docker_rm_force(cname, runner=runner)
    try:
        core_runtime.query_npu_smi_info(runner=runner)
    except (OSError, RuntimeError):
        return 0
    print("[a3-pd] Waiting for 16-die NPU HBM to drain (<5000 MiB)...")
    for i in range(1, 16):
        sleep_fn(2)
        try:
            text = core_runtime.query_npu_smi_info(runner=runner)
        except (OSError, RuntimeError):
            return 0
        max_hbm = parse_npu_smi_info(text).max_hbm_used_mb
        print("  t=%ds max_hbm=%dMiB" % (i * 2, max_hbm))
        if max_hbm < 5000:
            print("[a3-pd] NPU HBM drained cleanly.")
            break
    return 0


def _action_prepare(env, repo_root, caller_env, extra_args, runner):
    # type: (Mapping[str, str], str, Mapping[str, str], Sequence[str], object) -> int
    """``prepare`` via the unified launcher.prepare (tree + kernels)."""
    child_env = dict(caller_env)
    child_env.update(env)
    child_env["IMAGE"] = env.get("IMAGE", "")
    child_env["SRC_DIR"] = env.get("SRC_DIR", "")
    # Flag passthrough kept from the shell-delegation era: the old bash
    # script ignored argv, so unknown tokens stay ignored here too.
    for tok in extra_args:
        if tok == "--force":
            child_env["FORCE"] = "1"
        elif tok in ("--dry-run", "--dry_run"):
            child_env["DRY_RUN"] = "1"
        elif tok == "--build-kernels":
            child_env["BUILD_KERNELS"] = "1"
    return prepare_tree(
        "a3", repo_root, child_env, runner=runner, dry_run=_dry(child_env))


def _resolve_soc(env, runner):
    # type: (Mapping[str, str], object) -> SocProfile
    override = env.get("SOC_ID", "")
    if override:
        return lookup_soc_profile(override)
    if runner is not None or env.get("DRY_RUN", "") == "1":
        return SOC_REGISTRY[_DEFAULT_SOC_ID]
    try:
        return detect_soc()
    except Exception as exc:  # noqa: BLE001 - fall back to canonical A3 profile
        print(
            "[a3-pd] WARN: SoC auto-detection failed (%s); assuming %s"
            % (exc, _DEFAULT_SOC_ID),
            file=sys.stderr,
        )
        return SOC_REGISTRY[_DEFAULT_SOC_ID]


def main(argv, repo_root=None, caller_env=None, runner=None, sleep=None):
    # type: (Sequence[str], Optional[str], Optional[Mapping[str, str]], object, object) -> int
    """Dispatch ``python3 -m launcher a3 <action> [args...]``."""
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    caller = dict(caller_env) if caller_env is not None else dict(os.environ)
    sleep_fn = sleep if sleep is not None else time.sleep
    if not argv:
        print(USAGE_TEXT, file=sys.stderr)
        return 2
    action = argv[0]
    extra_args = list(argv[1:])
    env_file = caller.get("CLUSTER_ENV") or os.path.join(root, "pd", "cluster.a3.env")
    if not os.path.isfile(env_file):
        print(
            "FATAL: missing %s (copy %s to %s first)"
            % (env_file, os.path.join(root, "pd", "cluster.a3.env.example"), env_file),
            file=sys.stderr,
        )
        return 2
    try:
        env = resolve_defaults(load_a3_env(env_file, caller_env=caller))
    except ValueError as exc:
        print("FATAL: %s" % exc, file=sys.stderr)
        return 2
    if action not in _ACTIONS:
        print(
            "FATAL: unknown action '%s' (expected: prepare|p|d|proxy|status|stop)" % action,
            file=sys.stderr,
        )
        return 2
    if action == "prepare":
        # IMAGE/SRC_DIR come from the loaded env (same as shell sourcing).
        return _action_prepare(env, root, caller, extra_args, runner)
    if action == "status":
        return _action_status(env, runner)
    if action == "stop":
        return _action_stop(env, runner, sleep_fn)

    soc = _resolve_soc(env, runner)
    try:
        plan = build_cluster_plan(env, soc)
    except ValueError as exc:
        print("FATAL: %s" % exc, file=sys.stderr)
        return 2
    if action in ("p", "prefill"):
        return _action_prefill(env, soc, plan, runner)
    if action in ("d", "decode"):
        return _action_decode(env, soc, plan, runner)
    # proxy
    return _action_proxy(env, soc, plan, extra_args, runner)


__all__ = [
    "A3ConfigError",
    "USAGE_TEXT",
    "build_cluster_plan",
    "build_decode_spec",
    "build_prefill_spec",
    "build_proxy_spec",
    "load_a3_env",
    "main",
    "resolve_defaults",
]
