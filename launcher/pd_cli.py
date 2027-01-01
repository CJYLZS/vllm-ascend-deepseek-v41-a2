"""Core implementation of start-pd.sh (generic nPmD launcher, pure stdlib, Python 3.7+)."""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .cluster import ClusterConfig, ClusterConfigError, detect_local_role, load_cluster_config

PROXY_NAME = "dsv41-pd-proxy"
PROXY_SCRIPT = (
    "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/"
    "load_balance_proxy_server_example.py"
)
_PD_CONTAINER_RE = re.compile(r"^dsv41-(p[0-9]+|d[0-9]+|pd-proxy|standalone)$")
_PD_STATUS_RE = re.compile(r"NAMES|dsv41-(p[0-9]+|d[0-9]+|pd-proxy|pd-mmc-meta|standalone)")
_ROLE_ACTION_RE = re.compile(r"^([pd])([1-9][0-9]*)$")

USAGE_TEXT = """Unified generic nPmD Ascend A2 (910B3/910B4) launcher for DeepSeek V4.1-Flash.
Usage:
  bash start-pd.sh prepare       # build/verify patched tree without touching NPUs
  bash start-pd.sh p1 | p2 | pN  # start Prefill role on Prefill node 1..N (eager, STATIC_KERNEL=0)
  bash start-pd.sh d1 | d2 | dM  # start Decode role on Decode node 1..M (ACLGraph + STATIC_KERNEL=1)
  bash start-pd.sh auto          # auto-detect local p<k>/d<k> role from NIC IP and start it
  bash start-pd.sh proxy         # start nPmD load-balance proxy (CPU-only)
  bash start-pd.sh standalone    # emergency fallback: single-node TP8 server
  bash start-pd.sh status        # show PD containers and NPU HBM on current host
  bash start-pd.sh stop          # stop PD containers on current host and wait HBM drain
Pass DRY_RUN=1 to print the generated docker run command without launching."""


def _base_child_env(cfg: ClusterConfig, caller_env: Mapping[str, str]) -> Dict[str, str]:
    """Merge process env + cluster.env scalars (caller env takes precedence)."""
    env = dict(caller_env)
    for k, v in cfg.scalars.items():
        if k not in env or env[k] == "":
            env[k] = v
    env["KV_OFFLOAD"] = env.get("KV_OFFLOAD") or "0"
    env["KV_META_HOST"] = cfg.kv_meta_host
    env["KV_META_NAME"] = cfg.kv_meta_name
    env["DRY_RUN"] = env.get("DRY_RUN") or "0"
    return env


def build_prepare_invocation(
    repo_root: str,
    cfg: ClusterConfig,
    caller_env: Mapping[str, str],
    extra_args: Sequence[str],
) -> Tuple[List[str], Dict[str, str]]:
    env = _base_child_env(cfg, caller_env)
    env["PREPARE_ONLY"] = "1"
    env["NAME"] = "dsv41-pd-prepare"
    env["KV_OFFLOAD"] = "0"
    env["PD_ROLE"] = "none"
    cmd = ["bash", os.path.join(repo_root, "start-server.sh")] + list(extra_args)
    return cmd, env


def build_prefill_invocation(
    repo_root: str,
    cfg: ClusterConfig,
    idx: int,
    caller_env: Mapping[str, str],
    extra_args: Sequence[str],
) -> Tuple[List[str], Dict[str, str]]:
    node = cfg.get_prefill(idx)
    env = _base_child_env(cfg, caller_env)
    p_tp = env.get("P_TP") or "2"
    d_tp = env.get("D_TP") or "8"
    p_pcp_str = env.get("P_PCP") or "4"
    p_lpt_str = env.get("P_LONG_PREFILL_THRESHOLD") or "8192"

    env["PD_ROLE"] = "prefill"
    env["KV_OFFLOAD"] = env.get("P_KV_OFFLOAD") or env.get("KV_OFFLOAD") or "0"
    if not caller_env.get("KV_START_META"):
        env["KV_START_META"] = "1" if cfg.kv_meta_host == node.ip else "0"
    env["PD_KV_LOOKUP_RPC_PORT"] = str(node.lookup_rpc_port)
    env["STATIC_KERNEL"] = caller_env.get("STATIC_KERNEL") or env.get("STATIC_KERNEL") or "0"
    env["TP"] = caller_env.get("TP") or p_tp
    env["PD_PREFILL_TP"] = caller_env.get("PD_PREFILL_TP") or p_tp
    env["PD_DECODE_TP"] = caller_env.get("PD_DECODE_TP") or d_tp
    env["BAT"] = caller_env.get("BAT") or env.get("P_BAT") or "16384"
    env["GPU_UTIL"] = caller_env.get("GPU_UTIL") or env.get("P_GPU_UTIL") or "0.88"
    env["NUM_GPU_BLOCKS_OVERRIDE"] = (
        caller_env.get("NUM_GPU_BLOCKS_OVERRIDE")
        if "NUM_GPU_BLOCKS_OVERRIDE" in caller_env
        else env.get("P_NUM_GPU_BLOCKS_OVERRIDE", "")
    )
    env["NAME"] = node.container_name
    env["PORT"] = str(node.port)
    env["PD_KV_PORT"] = str(node.kv_port)
    env["PD_ENGINE_ID"] = node.engine_id
    env["PD_LOCAL_IP"] = node.ip
    env["PD_NIC"] = cfg.nic_name

    p_args: List[str] = []
    tp_int = int(env["TP"]) if env["TP"].isdigit() else 2
    pcp_int = int(p_pcp_str) if p_pcp_str.isdigit() else 1
    if pcp_int > 1:
        p_args.extend(["--prefill-context-parallel-size", str(pcp_int)])
        # 0006-tp-shard-qli is decode-only (PCP=1); disable under PCP>1 to avoid QLIv2 AICore 507015
        if not env.get("VLLM_ASCEND_V41_TP_SHARD_QLI"):
            env["VLLM_ASCEND_V41_TP_SHARD_QLI"] = "0"
        if not env.get("KV_LOCAL_RANKS"):
            env["KV_LOCAL_RANKS"] = str(tp_int * pcp_int)
    else:
        if not env.get("KV_LOCAL_RANKS"):
            env["KV_LOCAL_RANKS"] = str(tp_int)

    if p_lpt_str.isdigit() and int(p_lpt_str) > 0:
        p_args.extend(["--long-prefill-token-threshold", p_lpt_str])

    cmd = ["bash", os.path.join(repo_root, "start-server.sh")] + p_args + list(extra_args)
    return cmd, env


def build_decode_invocation(
    repo_root: str,
    cfg: ClusterConfig,
    idx: int,
    caller_env: Mapping[str, str],
    extra_args: Sequence[str],
) -> Tuple[List[str], Dict[str, str]]:
    node = cfg.get_decode(idx)
    env = _base_child_env(cfg, caller_env)
    p_tp = env.get("P_TP") or "2"
    d_tp = env.get("D_TP") or "8"

    env["PD_ROLE"] = "decode"
    env["KV_OFFLOAD"] = env.get("D_KV_OFFLOAD") or env.get("KV_OFFLOAD") or "0"
    if not caller_env.get("KV_START_META"):
        env["KV_START_META"] = "1" if cfg.kv_meta_host == node.ip else "0"
    env["PD_KV_LOOKUP_RPC_PORT"] = str(node.lookup_rpc_port)
    env["STATIC_KERNEL"] = caller_env.get("STATIC_KERNEL") or env.get("STATIC_KERNEL") or "1"
    env["TP"] = caller_env.get("TP") or d_tp
    env["PD_PREFILL_TP"] = caller_env.get("PD_PREFILL_TP") or p_tp
    env["PD_DECODE_TP"] = caller_env.get("PD_DECODE_TP") or d_tp
    if not env.get("KV_LOCAL_RANKS"):
        env["KV_LOCAL_RANKS"] = env["TP"]
    env["GPU_UTIL"] = caller_env.get("GPU_UTIL") or env.get("D_GPU_UTIL") or "0.92"
    env["NUM_GPU_BLOCKS_OVERRIDE"] = (
        caller_env.get("NUM_GPU_BLOCKS_OVERRIDE")
        if "NUM_GPU_BLOCKS_OVERRIDE" in caller_env
        else (env.get("D_NUM_GPU_BLOCKS_OVERRIDE") or "60000")
    )
    env["NAME"] = node.container_name
    env["PORT"] = str(node.port)
    env["PD_KV_PORT"] = str(node.kv_port)
    env["PD_ENGINE_ID"] = node.engine_id
    env["PD_LOCAL_IP"] = node.ip
    env["PD_NIC"] = cfg.nic_name

    cmd = ["bash", os.path.join(repo_root, "start-server.sh")] + list(extra_args)
    return cmd, env


def build_standalone_invocation(
    repo_root: str,
    cfg: ClusterConfig,
    caller_env: Mapping[str, str],
    extra_args: Sequence[str],
) -> Tuple[List[str], Dict[str, str]]:
    env = _base_child_env(cfg, caller_env)
    env["PD_ROLE"] = "none"
    env["KV_OFFLOAD"] = "0"
    env["STATIC_KERNEL"] = caller_env.get("STATIC_KERNEL") or env.get("STATIC_KERNEL") or "1"
    env["NAME"] = caller_env.get("STANDALONE_NAME") or env.get("STANDALONE_NAME") or "dsv41-standalone"
    env["PORT"] = caller_env.get("STANDALONE_PORT") or env.get("STANDALONE_PORT") or str(cfg.proxy_port)
    cmd = ["bash", os.path.join(repo_root, "start-server.sh")] + list(extra_args)
    return cmd, env


def build_proxy_docker_cmd(cfg: ClusterConfig, extra_args: Sequence[str]) -> List[str]:
    if not cfg.image:
        raise ClusterConfigError("IMAGE is empty in %s (required to launch proxy)" % cfg.env_file)
    proxy_log_dir = os.path.join(cfg.runtime_root, PROXY_NAME)
    cmd: List[str] = [
        "docker", "run", "-d",
        "--name", PROXY_NAME,
        "--network", "host",
        "--restart", "unless-stopped",
        "--security-opt", "seccomp=unconfined",
        "-v", "%s:/workspace/logs:rw" % proxy_log_dir,
        "--entrypoint", "python3",
        cfg.image,
        PROXY_SCRIPT,
        "--host", "0.0.0.0",
        "--port", str(cfg.proxy_port),
        "--prefiller-hosts",
    ]
    cmd.extend(n.ip for n in cfg.prefill_nodes)
    cmd.append("--prefiller-ports")
    cmd.extend(str(n.port) for n in cfg.prefill_nodes)
    cmd.append("--decoder-hosts")
    cmd.extend(n.ip for n in cfg.decode_nodes)
    cmd.append("--decoder-ports")
    cmd.extend(str(n.port) for n in cfg.decode_nodes)
    if cfg.proxy_prefill_affinity:
        cmd.append("--enable-prefill-affinity")
    cmd.extend(["--workers", str(cfg.proxy_workers)])
    cmd.extend(extra_args)
    return cmd


def filter_pd_containers(
    names: Sequence[str],
    include_meta: bool = False,
    meta_name: str = "dsv41-pd-mmc-meta",
) -> List[str]:
    matched: List[str] = []
    for name in names:
        n = name.strip()
        if not n:
            continue
        if _PD_CONTAINER_RE.match(n):
            matched.append(n)
        elif include_meta and n == meta_name:
            matched.append(n)
    return matched


def _run_proxy(cfg: ClusterConfig, dry_run: bool, extra_args: Sequence[str]) -> int:
    cmd = build_proxy_docker_cmd(cfg, extra_args)
    if dry_run:
        print(" ".join(shlex.quote(arg) for arg in cmd))
        return 0
    proxy_log_dir = os.path.join(cfg.runtime_root, PROXY_NAME)
    os.makedirs(proxy_log_dir, exist_ok=True)
    subprocess.run(
        ["docker", "rm", "-f", PROXY_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return proc.returncode
    print(
        "[pd] Proxy started (%s, topology=%s, workers=%d, affinity=%d) listening on 0.0.0.0:%d"
        % (
            PROXY_NAME,
            cfg.topology,
            cfg.proxy_workers,
            1 if cfg.proxy_prefill_affinity else 0,
            cfg.proxy_port,
        )
    )
    print("[pd]   Prefillers (%d): %s" % (cfg.p_count, cfg.format_endpoints("prefill")))
    print("[pd]   Decoders   (%d): %s" % (cfg.d_count, cfg.format_endpoints("decode")))
    print(
        "[pd]   Note: built-in proxy does not expose /health (returns 404); "
        "check backend /health or /v1/chat/completions."
    )
    return 0


def _run_status(cfg: ClusterConfig, env: Mapping[str, str]) -> int:
    print("=== PD Topology: %s (P=%d, D=%d) ===" % (cfg.topology, cfg.p_count, cfg.d_count))
    if shutil.which("docker"):
        proc = subprocess.run(
            ["docker", "ps", "-a", "--format", "table {{.Names}}\t{{.Status}}\t{{.Image}}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        )
        for line in proc.stdout.splitlines():
            if _PD_STATUS_RE.search(line) or (cfg.kv_meta_name and cfg.kv_meta_name in line):
                print(line)
    else:
        print("  (docker not found)")

    kv_on = (
        env.get("KV_OFFLOAD") == "1"
        or env.get("P_KV_OFFLOAD") == "1"
        or env.get("D_KV_OFFLOAD") == "1"
    )
    if kv_on:
        print("=== MemCache Meta (%s:%d) ===" % (cfg.kv_meta_host, cfg.kv_metrics_port))
        url = "http://%s:%d/metrics" % (cfg.kv_meta_host, cfg.kv_metrics_port)
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                lines = [
                    ln
                    for ln in resp.read().decode("utf-8", errors="replace").splitlines()
                    if ln.startswith(("memcache_", "mmc_"))
                ]
                for ln in lines[:15]:
                    print(ln)
        except (urllib.error.URLError, OSError):
            print("  (unreachable)")

    if shutil.which("npu-smi"):
        npu = subprocess.run(
            ["npu-smi", "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        )
        for line in npu.stdout.splitlines():
            if re.search(r"^\| [0-7] |65536", line):
                print(line)
    return 0


def _parse_max_hbm_mib(npu_smi_output: str) -> int:
    max_hbm = 0
    for line in npu_smi_output.splitlines():
        if "65536" not in line:
            continue
        m = re.search(r"(\d+)\s*/\s*65536", line)
        if m:
            val = int(m.group(1))
            if val > max_hbm:
                max_hbm = val
    return max_hbm


def _run_stop(cfg: ClusterConfig, env: Mapping[str, str]) -> int:
    if shutil.which("docker"):
        proc = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        )
        targets = filter_pd_containers(
            proc.stdout.splitlines(),
            include_meta=(env.get("STOP_META") == "1"),
            meta_name=cfg.kv_meta_name,
        )
        for cname in targets:
            print("[pd] Stopping %s..." % cname)
            subprocess.run(
                ["docker", "rm", "-f", cname],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    else:
        print("[pd] WARN: docker not found; skipping container stop", file=sys.stderr)

    if shutil.which("npu-smi"):
        print("[pd] Waiting for NPU HBM to drain (<5000 MiB)...")
        for i in range(1, 16):
            time.sleep(2)
            npu = subprocess.run(
                ["npu-smi", "info"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
            )
            max_hbm = _parse_max_hbm_mib(npu.stdout)
            print("  t=%ds max_hbm=%dMiB" % (i * 2, max_hbm))
            if max_hbm < 5000:
                print("[pd] NPU HBM drained cleanly.")
                break
    return 0


def main(
    argv: Sequence[str],
    repo_root: Optional[str] = None,
    caller_env: Optional[Mapping[str, str]] = None,
) -> int:
    if not argv:
        print(USAGE_TEXT, file=sys.stderr)
        return 2

    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_map = dict(caller_env) if caller_env is not None else dict(os.environ)
    env_file = env_map.get("CLUSTER_ENV") or os.path.join(root, "pd", "cluster.env")

    action = argv[0]
    extra_args = list(argv[1:])

    try:
        cfg = load_cluster_config(env_file, caller_env=env_map)
        if action == "auto":
            action = detect_local_role(cfg)
            print(
                "[pd] Auto-detected local role: %s (topology=%s, nic=%s)"
                % (action, cfg.topology, cfg.nic_name)
            )

        dry_run = env_map.get("DRY_RUN") == "1"

        if action == "prepare":
            cmd, child_env = build_prepare_invocation(root, cfg, env_map, extra_args)
            return subprocess.call(cmd, env=child_env)

        role_match = _ROLE_ACTION_RE.match(action)
        if role_match:
            kind, idx_str = role_match.group(1), role_match.group(2)
            idx = int(idx_str)
            if kind == "p":
                cmd, child_env = build_prefill_invocation(root, cfg, idx, env_map, extra_args)
            else:
                cmd, child_env = build_decode_invocation(root, cfg, idx, env_map, extra_args)
            return subprocess.call(cmd, env=child_env)

        if action == "proxy":
            return _run_proxy(cfg, dry_run=dry_run, extra_args=extra_args)

        if action == "standalone":
            cmd, child_env = build_standalone_invocation(root, cfg, env_map, extra_args)
            return subprocess.call(cmd, env=child_env)

        if action == "status":
            return _run_status(cfg, _base_child_env(cfg, env_map))

        if action == "stop":
            return _run_stop(cfg, _base_child_env(cfg, env_map))

        print(
            "FATAL: unknown action %r (expected: prepare|p1..p%d|d1..d%d|auto|proxy|standalone|status|stop)"
            % (action, cfg.p_count, cfg.d_count),
            file=sys.stderr,
        )
        return 2
    except (FileNotFoundError, ClusterConfigError, ValueError) as exc:
        print("FATAL: %s" % exc, file=sys.stderr)
        return 2
