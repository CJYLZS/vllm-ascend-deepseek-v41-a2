"""Python port of kv_offload.sh: MemCache KV-offload plan + meta runtime.

Pure plan building (validation, conf contents, meta ``ContainerSpec``,
mounts/env/KV-transfer JSON, hugepage policy) mirrors ``kv_offload_plan``;
only :func:`ensure_kv_offload_runtime` touches the outside world (conf
file writes, docker/ss probes and meta startup through injectable
runners/http getters).  ``build_kv_offload_plan`` never writes files and
never spawns processes; pass ``command_exists``/``hugepages_dir_exists``/
``meminfo_text`` to make host probes deterministic in tests.
"""
from __future__ import annotations

import os
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from .docker_spec import ContainerSpec, VolumeMount
from .runtime import docker_rm_force, docker_run, run_command

KV_TRANSFER_CONFIG_JSON = (
    '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both",'
    '"kv_connector_extra_config":{"backend":"memcache"}}'
)
_META_LAUNCH_CMD = '-c'
_META_EXEC_ARG = 'exec python -c "from memcache_hybrid import MetaService; MetaService.main()"'
_TREE_FIX_REL_PATH = (
    "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py"
)
_TREE_FIX_MARKER = "_preempted_req_ids.discard(request.req_id)"
_DRAM_RE = re.compile(r"^[0-9]+(\.[0-9]+)?$")
_UINT_RE = re.compile(r"^[0-9]+$")
_TCP_PORT_RE = re.compile(r"tcp://[^:\s]*:([0-9]+)")
_METRICS_PORT_RE = re.compile(r"metrics_url.*:([0-9]+)")


class KvOffloadError(ValueError):
    """Plan/tree-fix validation failure carrying the shell exit code."""

    def __init__(self, message, exit_code=2):
        # type: (str, int) -> None
        super(KvOffloadError, self).__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class KvOffloadPlan(object):
    enabled: bool
    meta_container_spec: Optional[ContainerSpec] = None
    mmc_local_conf_content: Optional[str] = None
    mmc_local_conf_path: str = ""
    mmc_meta_conf_content: Optional[str] = None
    mmc_meta_conf_path: str = ""
    kv_conf_dir: str = ""
    kv_conf_in_ct: str = "/workspace/kvconf"
    extra_mounts: Tuple[VolumeMount, ...] = ()
    extra_env: Tuple[Tuple[str, str], ...] = ()
    kv_transfer_config_json: Optional[str] = None
    warnings: Tuple[str, ...] = ()
    meta_name: str = ""
    meta_host: str = "127.0.0.1"
    meta_port: int = 5100
    store_port: int = 6100
    metrics_port: int = 8100
    start_meta: bool = True


def _get(env, key, default):
    # type: (Mapping[str, str], str, str) -> str
    value = env.get(key, "")
    return value if value else default


def _parse_meminfo(text):
    # type: (str) -> Tuple[Optional[int], Optional[int]]
    free_pages = None  # type: Optional[int]
    page_kb = None  # type: Optional[int]
    for line in text.splitlines():
        if line.startswith("HugePages_Free:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                free_pages = int(parts[1])
        elif line.startswith("Hugepagesize:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                page_kb = int(parts[1])
    return free_pages, page_kb


def build_kv_offload_plan(env, repo_root, command_exists=None,
                          hugepages_dir_exists=None, meminfo_text=None):
    # type: (Mapping[str, str], str, Optional[Callable[[str], bool]], Optional[bool], Optional[str]) -> KvOffloadPlan
    """Validate env and build the KV-offload plan (pure; no writes/spawns).

    ``repo_root`` is accepted for call-site symmetry with the shell
    entry points; the plan itself is driven entirely by ``env`` (the
    caller supplies the per-instance ``KV_CONF_DIR``), as in kv_offload.sh.
    Raises KvOffloadError with the shell exit code (1/2) on bad input.
    """
    offload = _get(env, "KV_OFFLOAD", "0")
    if offload not in ("0", "1"):
        raise KvOffloadError(
            "FATAL: KV_OFFLOAD=%s (expected 0/1)" % offload, exit_code=2
        )
    if offload != "1":
        return KvOffloadPlan(enabled=False)

    exists_fn = command_exists
    if exists_fn is None:
        exists_fn = lambda name: shutil.which(name) is not None
    for tool in ("docker", "curl"):
        if not exists_fn(tool):
            raise KvOffloadError(
                "FATAL: KV_OFFLOAD=1 but required command %s is missing" % tool,
                exit_code=1,
            )
    image = env.get("IMAGE", "")
    if not image:
        raise KvOffloadError(
            "FATAL: KV_OFFLOAD=1 requires IMAGE (needed to start the meta container)",
            exit_code=1,
        )
    conf_dir = _get(env, "KV_CONF_DIR", "")
    if not conf_dir:
        raise KvOffloadError(
            "FATAL: KV_OFFLOAD=1 but KV_CONF_DIR is not set "
            "(caller must provide a per-instance absolute path)",
            exit_code=2,
        )
    if not os.path.isabs(conf_dir):
        raise KvOffloadError(
            "FATAL: KV_CONF_DIR=%s must be an absolute path" % conf_dir,
            exit_code=2,
        )

    dram = _get(env, "KV_DRAM_GB", "16")
    if not _DRAM_RE.match(dram):
        raise KvOffloadError(
            "FATAL: KV_DRAM_GB=%s (expected a number, unit GB, per rank)" % dram,
            exit_code=2,
        )
    world = _get(env, "KV_WORLD_SIZE", "256")
    if not _UINT_RE.match(world):
        raise KvOffloadError(
            "FATAL: KV_WORLD_SIZE=%s (expected a positive integer)" % world,
            exit_code=2,
        )

    meta_port_s = _get(env, "KV_META_PORT", "5100")
    store_port_s = _get(env, "KV_STORE_PORT", "6100")
    metrics_port_s = _get(env, "KV_METRICS_PORT", "8100")
    service_port = env.get("PORT", "")
    for port_s in (meta_port_s, store_port_s, metrics_port_s):
        if not _UINT_RE.match(port_s):
            raise KvOffloadError(
                "FATAL: invalid KV port %r" % port_s, exit_code=2
            )
        if service_port and port_s == service_port:
            raise KvOffloadError(
                "FATAL: KV port %s collides with the vLLM --port %s "
                "(change KV_META_PORT/KV_STORE_PORT/KV_METRICS_PORT)"
                % (port_s, service_port),
                exit_code=2,
            )

    hugepages_mode = _get(env, "KV_HUGEPAGES", "auto")
    if hugepages_mode not in ("auto", "0", "1"):
        raise KvOffloadError(
            "FATAL: KV_HUGEPAGES=%s (expected auto|1|0)" % hugepages_mode,
            exit_code=2,
        )
    protocol = _get(env, "KV_PROTOCOL", "host_shm")
    warnings = []  # type: List[str]
    if protocol not in ("host_shm", "host_tcp", "device_rdma", "host_rdma"):
        raise KvOffloadError(
            "FATAL: unknown KV_PROTOCOL=%s "
            "(expected host_shm|host_tcp|device_rdma|host_rdma)" % protocol,
            exit_code=2,
        )
    if protocol == "host_rdma":
        warnings.append(
            "[kv] WARNING: host_rdma needs a host RDMA NIC and a complete "
            "libmf_hybm_accoffload.so; on failure switch to device_rdma or host_tcp."
        )

    ranks_raw = env.get("KV_LOCAL_RANKS") or env.get("TP") or "8"
    try:
        ranks = int(ranks_raw)
    except ValueError:
        raise KvOffloadError(
            "FATAL: KV_LOCAL_RANKS/TP=%r (expected integer rank count)" % ranks_raw,
            exit_code=2,
        )
    machine = "%.1f" % (float(dram) * ranks)

    meta_host = _get(env, "KV_META_HOST", "127.0.0.1")
    meta_name = _get(
        env, "KV_META_NAME", _get(env, "NAME", "dsv41-rc2") + "-mmc-meta"
    )
    conf_in_ct = _get(env, "KV_CONF_IN_CT", "/workspace/kvconf")
    start_meta = _get(env, "KV_START_META", "1") != "0"

    local_conf = (
        "ock.mmc.meta_service_url = tcp://%s:%s\n"
        "ock.mmc.local_service.config_store_url = tcp://%s:%s\n"
        "ock.mmc.log_level = info\n"
        "ock.mmc.local_service.world_size = %s\n"
        "ock.mmc.local_service.protocol = %s\n"
        "ock.mmc.local_service.dram.size = %sGB\n"
        % (meta_host, meta_port_s, meta_host, store_port_s, world, protocol, dram)
    )
    meta_conf = (
        "ock.mmc.meta_service_url = tcp://%s:%s\n"
        "ock.mmc.meta_service.config_store_url = tcp://%s:%s\n"
        "ock.mmc.meta_service.metrics_url = http://%s:%s\n"
        "ock.mmc.log_level = info\n"
        % (meta_host, meta_port_s, meta_host, store_port_s, meta_host, metrics_port_s)
    )
    local_path = os.path.join(conf_dir, "mmc-local.conf")
    meta_path = os.path.join(conf_dir, "mmc-meta.conf")

    hp_exists = hugepages_dir_exists
    if hp_exists is None:
        hp_exists = os.path.isdir("/dev/hugepages")
    hp_mount = False
    if hugepages_mode == "1":
        if not hp_exists:
            raise KvOffloadError(
                "FATAL: KV_HUGEPAGES=1 but /dev/hugepages does not exist on "
                "this host (mount hugetlbfs or use KV_HUGEPAGES=auto/0)",
                exit_code=2,
            )
        hp_mount = True
    elif hugepages_mode == "auto":
        hp_mount = bool(hp_exists)

    if hp_mount:
        info_text = meminfo_text
        unreadable = False
        if info_text is None:
            try:
                with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                    info_text = fh.read()
            except OSError:
                unreadable = True
        if unreadable:
            hp_status = "mounted (meminfo unreadable)"
        else:
            free_pages, page_kb = _parse_meminfo(info_text or "")
            if free_pages is not None and page_kb is not None:
                free_gb = "%.1f" % (free_pages * page_kb / 1048576.0)
                if free_pages > 0:
                    hp_status = "mounted (free=%sGB)" % free_gb
                    if float(free_gb) < float(machine):
                        warnings.append(
                            "[kv] WARNING: host free hugepages total only %sGB, "
                            "below the whole-machine KV pool demand %sGB. HYBM "
                            "only checks HugePages_Free > 0 and will try "
                            "hugetlbfs and may fail during allocation; expand "
                            "hugepages (vm.nr_hugepages) or set KV_HUGEPAGES=0 "
                            "to force /dev/shm fallback."
                            % (free_gb, machine)
                        )
                else:
                    hp_status = "mounted (free=0, fallback /dev/shm)"
            else:
                hp_status = "mounted (meminfo unavailable)"
    elif hugepages_mode == "auto":
        hp_status = "off (/dev/hugepages missing, fallback /dev/shm)"
    else:
        hp_status = "off"

    mounts = [VolumeMount(conf_dir, conf_in_ct, "ro")]
    if hp_mount:
        mounts.append(VolumeMount("/dev/hugepages", "/dev/hugepages", ""))
    extra_env = (
        ("MMC_LOCAL_CONFIG_PATH", conf_in_ct + "/mmc-local.conf"),
        ("PYTHONHASHSEED", "0"),
    )

    meta_spec = None  # type: Optional[ContainerSpec]
    if start_meta:
        meta_spec = ContainerSpec(
            name=meta_name,
            image=image,
            command=(_META_LAUNCH_CMD, _META_EXEC_ARG),
            entrypoint="bash",
            mounts=(VolumeMount(conf_dir, conf_in_ct, "ro"),),
            env=(("MMC_META_CONFIG_PATH", conf_in_ct + "/mmc-meta.conf"),),
            network="host",
            ipc="",
            privileged=False,
            detach=True,
            extra_docker_args=(
                "--restart", "unless-stopped",
                "--security-opt", "seccomp=unconfined",
            ),
        )

    warnings.append(
        "[kv] kv_offload=1 protocol=%s dram=%sGB/rank (machine %sGB, %s rank) "
        "hugepages=%s" % (protocol, dram, machine, ranks_raw, hp_status)
    )
    warnings.append("[kv] conf=%s -> %s" % (local_path, conf_in_ct + "/mmc-local.conf"))
    warnings.append(
        "[kv] meta=%s (%s:%s/:%s/:%s, start_meta=%s)"
        % (
            meta_name, meta_host, meta_port_s, store_port_s, metrics_port_s,
            "1" if start_meta else "0",
        )
    )

    return KvOffloadPlan(
        enabled=True,
        meta_container_spec=meta_spec,
        mmc_local_conf_content=local_conf,
        mmc_local_conf_path=local_path,
        mmc_meta_conf_content=meta_conf,
        mmc_meta_conf_path=meta_path,
        kv_conf_dir=conf_dir,
        kv_conf_in_ct=conf_in_ct,
        extra_mounts=tuple(mounts),
        extra_env=extra_env,
        kv_transfer_config_json=KV_TRANSFER_CONFIG_JSON,
        warnings=tuple(warnings),
        meta_name=meta_name,
        meta_host=meta_host,
        meta_port=int(meta_port_s),
        store_port=int(store_port_s),
        metrics_port=int(metrics_port_s),
        start_meta=start_meta,
    )


def _default_http_get(url):
    # type: (str) -> bool
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status < 400
    except Exception:
        return False


def _extract_meta_conf_path(name, runner):
    # type: (str, object) -> str
    try:
        result = run_command(
            ["docker", "inspect", "-f",
             "{{range .Config.Env}}{{println .}}{{end}}", name],
            runner=runner,
        )
        for line in result.stdout.splitlines():
            if line.startswith("MMC_META_CONFIG_PATH="):
                return line.split("=", 1)[1].strip()
    except Exception:
        pass
    try:
        result = run_command(
            ["docker", "inspect", "-f", '{{join .Config.Cmd " "}}', name],
            runner=runner,
        )
        for token in result.stdout.split():
            if token.startswith("MMC_META_CONFIG_PATH="):
                return token.split("=", 1)[1].strip()
    except Exception:
        pass
    return ""


def _ports_from_ss(runner):
    # type: (object) -> str
    try:
        result = run_command(["ss", "-ltn"], runner=runner)
        return result.stdout if result.returncode == 0 else ""
    except Exception:
        return ""


def _metrics_url(plan):
    # type: (KvOffloadPlan) -> str
    return "http://%s:%d/metrics" % (plan.meta_host, plan.metrics_port)


def ensure_kv_offload_runtime(plan, dry_run=False, runner=None, sleep=None, http_get=None):
    # type: (KvOffloadPlan, bool, object, Optional[Callable[[float], None]], Optional[Callable[[str], bool]]) -> int
    """Write confs and ensure the meta container (shell exit codes).

    Returns 0 on success (including disabled/dry-run no-ops) and 6 on
    meta-service failures, mirroring kv_offload_ensure_meta's ``exit 6``.
    ``dry_run=True`` is a complete no-op: no file writes, no runner calls.
    """
    if not plan.enabled:
        return 0
    if dry_run:
        return 0
    sleep_fn = sleep if sleep is not None else time.sleep
    getter = http_get if http_get is not None else _default_http_get

    if plan.kv_conf_dir:
        os.makedirs(plan.kv_conf_dir, exist_ok=True)
    if plan.mmc_local_conf_content is not None and plan.mmc_local_conf_path:
        with open(plan.mmc_local_conf_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(plan.mmc_local_conf_content)
    if plan.mmc_meta_conf_content is not None and plan.mmc_meta_conf_path:
        with open(plan.mmc_meta_conf_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(plan.mmc_meta_conf_content)

    url = _metrics_url(plan)
    if not plan.start_meta:
        return 0 if getter(url) else 6

    name = plan.meta_name
    running = False
    try:
        inspect = run_command(
            ["docker", "inspect", "-f", "{{.State.Running}}", name], runner=runner
        )
        running = inspect.returncode == 0 and inspect.stdout.strip() == "true"
    except Exception:
        running = False

    wanted = sorted(set([str(plan.meta_port), str(plan.store_port), str(plan.metrics_port)]))
    want_str = ",".join(wanted)

    if running:
        meta_conf = _extract_meta_conf_path(name, runner)
        found_ports = []  # type: List[str]
        if meta_conf:
            try:
                cat = run_command(["docker", "exec", name, "cat", meta_conf], runner=runner)
                for line in cat.stdout.splitlines():
                    for match in _TCP_PORT_RE.finditer(line):
                        found_ports.append(match.group(1))
                    m2 = _METRICS_PORT_RE.search(line)
                    if m2 is not None:
                        found_ports.append(m2.group(1))
            except Exception:
                found_ports = []
        found_str = ",".join(sorted(set(found_ports)))
        if found_str:
            return 0 if found_str == want_str else 6
        ss_out = _ports_from_ss(runner)
        for port in (plan.meta_port, plan.store_port, plan.metrics_port):
            if (":%d " % port) not in ss_out:
                return 6
        return 0

    ss_out = _ports_from_ss(runner)
    for port in (plan.meta_port, plan.store_port, plan.metrics_port):
        if (":%d " % port) in ss_out:
            return 6

    docker_rm_force(name, runner=runner)
    if plan.meta_container_spec is None:
        return 6
    started = docker_run(plan.meta_container_spec, runner=runner)
    if started.returncode != 0:
        return 6
    for attempt in range(60):
        if getter(url):
            return 0
        if attempt < 59:
            sleep_fn(1)
    return 6


def verify_kv_tree_fix(tree_root, env):
    # type: (str, Mapping[str, str]) -> Optional[str]
    """MRV2 resume-fix gate (kv_offload_require_tree_fix).

    Returns None when verified (or KV offload is disabled), a warning
    string when ``KV_ALLOW_UNFIXED_TREE=1`` lets an unfixed tree through,
    and raises KvOffloadError(exit_code=8) otherwise.
    """
    if _get(env, "KV_OFFLOAD", "0") != "1":
        return None
    sched_path = os.path.join(tree_root, _TREE_FIX_REL_PATH) if tree_root else ""
    why = ""
    if not tree_root:
        why = "the mounted tree is the image stock tree (SRC=0)"
    elif not os.path.isfile(sched_path):
        why = "missing %s" % sched_path
    else:
        try:
            with open(sched_path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
        except OSError:
            content = ""
        if _TREE_FIX_MARKER in content:
            return None
        why = (
            "pool_scheduler.py under %s lacks the "
            "_preempted_req_ids.discard(request.req_id) line" % tree_root
        )
    if _get(env, "KV_ALLOW_UNFIXED_TREE", "0") == "1":
        return (
            "[kv] WARNING: %s; KV_ALLOW_UNFIXED_TREE=1 lets it through -- "
            "preempted requests may keep stale block keys (wrong KV hits "
            "with no log error)." % why
        )
    raise KvOffloadError(
        "FATAL: KV_OFFLOAD=1 but the source tree lacks the KV pool MRV2 "
        "resume fix.\n"
        "       reason: %s\n"
        "       consequence: after preemption, pool keys stay bound to the "
        "wrong blocks -- a hit reads another request's KV (correctness bug, "
        "no log error).\n"
        "       remedies: (1) mount a patched tree (v0300+ branches satisfy "
        "this upstream; rc2 base via patches/0101-kvpool-mrv2-resume.patch): "
        "SRC_ROOT=<patch-repo>/<tree-dir> bash start-server.sh; "
        "(2) add 0101 to series.conf on rc2 bases; "
        "(3) knowingly run unfixed: KV_ALLOW_UNFIXED_TREE=1 bash start-server.sh"
        % why,
        exit_code=8,
    )


def setup_kv_offload(env, repo_root, dry_run=False, runner=None, sleep=None, http_get=None, **plan_kwargs):
    # type: (Mapping[str, str], str, bool, object, Optional[Callable[[float], None]], Optional[Callable[[str], bool]], object) -> int
    """kv_offload_setup equivalent: build plan, then ensure runtime."""
    plan = build_kv_offload_plan(env, repo_root, **plan_kwargs)
    return ensure_kv_offload_runtime(
        plan, dry_run=dry_run, runner=runner, sleep=sleep, http_get=http_get
    )


__all__ = [
    "KV_TRANSFER_CONFIG_JSON",
    "KvOffloadError",
    "KvOffloadPlan",
    "build_kv_offload_plan",
    "ensure_kv_offload_runtime",
    "setup_kv_offload",
    "verify_kv_tree_fix",
]
