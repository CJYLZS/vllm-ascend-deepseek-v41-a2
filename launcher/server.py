"""Python migration of start-server.sh (A2 single-node TP8/EP8 server).

Plan vs Execute separation (mirrors launcher.a3_pd):

* :func:`build_server_plan` is pure/deterministic.  It resolves every
  default/validation/env knob from the shell original, loads
  ``base.conf`` via ``core.base_config``, builds the KV-offload plan via
  ``core.kv_offload``, composes the exact ``vllm serve`` arguments and
  the ``ContainerSpec`` (devices, mounts, env, PD/MultiConnector JSON).
  Host probes (image inspect, PGO dest, jemalloc) run only when an
  explicit ``runner`` callable is supplied and ``dry_run`` is false;
  filesystem reads are limited to ``base.conf``/``series.conf`` and the
  injectable ``path_exists`` checks (MODEL config.json, PGO .so).
* :func:`prepare_a2_tree` owns the patch-tree fingerprint/rebuild,
  artifact+gate checks and OPP/A2-kernel builds (the Phase-C seam to
  unify with the A3 prepare path).
* :func:`execute_server_plan` is the thin side-effect layer: foreign
  container/port guards, tree prepare, KV tree-fix gate + meta runtime,
  log header, background ``docker run --rm`` launch and the ``WAIT=1``
  readiness/self-checks.  ``dry_run=True`` prints the rendered command
  and makes zero runner calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .core.base_config import load_base_config, probe_jemalloc, probe_pgo_dest
from .core.docker_spec import (
    ContainerSpec,
    VolumeMount,
    build_davinci_devices,
    format_shell_command,
    render_docker_run,
)
from .core.kv_offload import (
    KV_TRANSFER_CONFIG_JSON,
    KvOffloadError,
    KvOffloadPlan,
    build_kv_offload_plan,
    ensure_kv_offload_runtime,
    verify_kv_tree_fix,
)
from .core.runtime import docker_rm_force, docker_run, run_command

_DRIVER_MOUNTS = (
    VolumeMount("/usr/local/dcmi", "/usr/local/dcmi", "ro"),
    VolumeMount("/usr/local/Ascend/driver/lib64", "/usr/local/Ascend/driver/lib64", "ro"),
    VolumeMount("/usr/local/Ascend/driver/version.info", "/usr/local/Ascend/driver/version.info", "ro"),
    VolumeMount("/usr/local/Ascend/driver/tools/hccn_tool", "/usr/local/Ascend/driver/tools/hccn_tool", "ro"),
    VolumeMount("/usr/local/bin/npu-smi", "/usr/local/bin/npu-smi", "ro"),
    VolumeMount("/etc/ascend_install.info", "/etc/ascend_install.info", "ro"),
    VolumeMount("/etc/hccn.conf", "/etc/hccn.conf", "ro"),
)

_TAR_EXCLUDES = (
    "--exclude=vllm-ascend/csrc/build",
    "--exclude=vllm-ascend/csrc/build_cache",
    "--exclude=vllm-ascend/csrc/build_out",
    "--exclude=vllm-ascend/csrc/output",
    "--exclude=vllm/rust/target",
)

_SMLA_BUILD_SCRIPT = """
set -euo pipefail
if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
  source "${ASCEND_HOME_PATH}/bin/setenv.bash" || true
fi
export PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/aarch64-linux/bin:$PATH"
rm -rf /tmp/smla_build
mkdir -p /tmp/smla_build
cp -a /src_csrc /tmp/smla_build/csrc
cd /tmp/smla_build/csrc
./build.sh --pkg --soc=ascend910b --ops=sparse_flash_mla_vllm --vendor_name=custom
rm -rf /out/vendors
./build_out/cann-ops-transformer-custom_linux-aarch64.run --install-path=/out
chmod -R a+rX /out
"""

_INT8_BUILD_SCRIPT = """
set -euo pipefail
if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
  source "${ASCEND_HOME_PATH}/bin/setenv.bash" || true
fi
export PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/aarch64-linux/bin:$PATH"
rm -rf /tmp/int8_build
mkdir -p /tmp/int8_build
cp -a /src_csrc /tmp/int8_build/csrc
cd /tmp/int8_build/csrc
./build.sh --pkg --soc=ascend910b --ops="sparse_flash_mla_int8_kv;hc_pre;grouped_matmul_swiglu_quant_v2;quant_lightning_indexer_v2;quant_lightning_indexer_v2_metadata" --vendor_name=custom
rm -rf /out/vendors
./build_out/cann-ops-transformer-custom_linux-aarch64.run --install-path=/out
chmod -R a+rX /out
"""

_BINDING_BUILD_SCRIPT = """
set -euo pipefail
if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
  source "${ASCEND_HOME_PATH}/bin/setenv.bash" || true
fi
cd /src_va
PYBIN=$(python3 -m pybind11 --cmakedir)
TORCH_NPU_PATH=$(python3 -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))")
SOC_ARG="${SOC_VERSION:-ascend910b}"
case "$SOC_ARG" in
  910b) SOC_ARG=ascend910b1 ;;
  910c) SOC_ARG=ascend910_9392 ;;
  310p) SOC_ARG=ascend310p1 ;;
esac
rm -rf /tmp/vllm_c_build
cmake -S . -B /tmp/vllm_c_build \\
  -DCMAKE_BUILD_TYPE=Release \\
  -DCMAKE_INSTALL_PREFIX=/src_va/vllm_ascend \\
  -DCMAKE_PREFIX_PATH="$PYBIN" \\
  -DSOC_VERSION="$SOC_ARG" \\
  -DTORCH_NPU_PATH="$TORCH_NPU_PATH" \\
  -DASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}" \\
  -DPYTHON_EXECUTABLE="$(command -v python3)" \\
  -DPYTHON_INCLUDE_PATH="$(python3 -c "import sysconfig; print(sysconfig.get_paths()[\\"include\\"])")" \\
  -DFETCHCONTENT_BASE_DIR=/src_va/.deps \\
  -DCMAKE_EXPORT_COMPILE_COMMANDS=OFF
cmake --build /tmp/vllm_c_build --target vllm_ascend_C -j="${BINDING_BUILD_JOBS:-16}"
cmake --install /tmp/vllm_c_build
"""

_INT8_OPP_DIRS = (
    "csrc/attention/sparse_flash_mla_int8_kv",
    "csrc/moe/hc_pre",
    "csrc/gmm/grouped_matmul_swiglu_quant_v2",
    "csrc/attention/quant_lightning_indexer_v2",
    "csrc/attention/quant_lightning_indexer_v2_metadata",
)

_UINT_RE = re.compile(r"^[0-9]+$")
_POS_UINT_RE = re.compile(r"^[1-9][0-9]*$")


class ServerError(ValueError):
    """Validation/runtime failure carrying the shell exit code."""

    def __init__(self, message, exit_code=2):
        # type: (str, int) -> None
        super(ServerError, self).__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class ServerPlan(object):
    """Resolved A2 server launch plan (pure data; see module docstring)."""

    env: Mapping[str, str]
    base_cfg: object
    kv_plan: KvOffloadPlan
    prepare_only: bool = False
    pd_role: str = "none"
    container_spec: Optional[ContainerSpec] = None
    vllm_args: Tuple[str, ...] = ()
    kv_transfer_config: Optional[Dict[str, object]] = None
    warnings: Tuple[str, ...] = ()
    # Extra resolved paths kept alongside the spec'd fields for execute/tests.
    repo_root: str = ""
    log_path: str = ""


def _get(env, key, default):
    # type: (Mapping[str, str], str, str) -> str
    value = env.get(key, "")
    return value if value else default


def _norm_bool01(env, key, default, warnings=None):
    # type: (Mapping[str, str], str, str, Optional[List[str]]) -> str
    """Shell ``1|true|True -> true`` / ``0|false|False -> false`` normaliser."""
    raw = _get(env, key, default)
    if raw in ("1", "true", "True"):
        return "true"
    if raw in ("0", "false", "False"):
        return "false"
    raise ServerError("FATAL: %s=%s (expected 0/1)" % (key, raw), exit_code=2)


def _short_hostname():
    # type: () -> str
    try:
        return socket.gethostname().split(".")[0] or "localhost"
    except Exception:
        return "localhost"


def _read_lines(path):
    # type: (str) -> List[str]
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except OSError:
        return []


def _series_has(repo_root, prefix):
    # type: (str, str) -> bool
    for line in _read_lines(os.path.join(repo_root, "series.conf")):
        if line.startswith(prefix):
            return True
    return False


def series_list(repo_root, env):
    # type: (str, Mapping[str, str],) -> List[str]
    """Patch list from series.conf (comments stripped) + MM 1001 append."""
    out = []  # type: List[str]
    for line in _read_lines(os.path.join(repo_root, "series.conf")):
        stripped = line.split("#", 1)[0].rstrip()
        if stripped:
            out.append(stripped)
    if _get(env, "MM_ENCODER_PARALLEL", "1") == "1":
        out.append("1001-mm-encoder-data-parallel.patch")
    return out


def _md5_hex(data):
    # type: (bytes) -> str
    return hashlib.md5(data).hexdigest()


def _file_md5_line(path, display):
    # type: (str, str) -> str
    try:
        with open(path, "rb") as fh:
            return "%s  %s\n" % (_md5_hex(fh.read()), display)
    except OSError:
        return ""


def _run(runner, argv):
    # type: (object, Sequence[str]) -> object
    return run_command(list(argv), runner=runner)


def _image_identity(image, runner):
    # type: (str, object) -> str
    try:
        result = _run(runner, ["docker", "image", "inspect", image,
                               "--format", "{{.Id}}"])
        ident = result.stdout.strip()
        if result.returncode == 0 and ident:
            return ident
    except Exception:
        pass
    return "UNKNOWN-IMAGE"


def series_fingerprint(repo_root, env, image, runner=None):
    # type: (str, Mapping[str, str], str, object) -> str
    """Series+image fingerprint (line 1 of .patches-applied)."""
    patches = series_list(repo_root, env)
    chunks = []  # type: List[str]
    chunks.append("image=%s\n" % _image_identity(image, runner))
    chunks.append(
        "features=vllm_1214:%s,ec:%s,mm_parallel:%s,ttft_cpu_opt:%s\n"
        % (_get(env, "VLLM_1214_PATCH", "0"), _get(env, "EC_PATCH", "0"),
           _get(env, "MM_ENCODER_PARALLEL", "1"),
           _get(env, "VLLM_TTFT_CPU_OPT_PATCH", "1"))
    )
    for name in patches:
        chunks.append("%s\n" % name)
    for name in patches:
        path = os.path.join(repo_root, "patches", name)
        if os.path.isfile(path):
            chunks.append(_file_md5_line(path, "patches/%s" % name))
        else:
            chunks.append("MISSING %s\n" % name)
    vllm_patch = os.path.join(repo_root, "vllm.patch")
    if os.path.isfile(vllm_patch):
        chunks.append(_file_md5_line(vllm_patch, "vllm.patch"))
    if _get(env, "VLLM_TTFT_CPU_OPT_PATCH", "1") == "1":
        ttft = os.path.join(repo_root, "vllm-ttft-cpu-opt.patch")
        if os.path.isfile(ttft):
            chunks.append(_file_md5_line(ttft, "vllm-ttft-cpu-opt.patch"))
    return _md5_hex("".join(chunks).encode("utf-8"))


def tree_state_fingerprint(src_dir, runner=None):
    # type: (str, object) -> str
    chunks = []  # type: List[str]
    for sub in ("vllm-ascend", "vllm"):
        chunks.append("== /%s\n" % sub)
        tree = os.path.join(src_dir, sub)
        if os.path.exists(os.path.join(tree, ".git")):
            try:
                status = _run(runner, ["git", "-C", tree, "status", "--porcelain"])
                chunks.append(status.stdout if status.returncode == 0 else "GIT-ERROR\n")
            except Exception:
                chunks.append("GIT-ERROR\n")
            try:
                diff = _run(runner, ["git", "-C", tree, "diff"])
                chunks.append(diff.stdout if diff.returncode == 0 else "GIT-DIFF-ERROR\n")
            except Exception:
                chunks.append("GIT-DIFF-ERROR\n")
        else:
            chunks.append("NO-GIT\n")
    return _md5_hex("".join(chunks).encode("utf-8"))


def _dir_fingerprint(image_id, dirs):
    # type: (str, Sequence[str]) -> str
    chunks = ["image=%s\n" % image_id]
    for directory in dirs:
        if not os.path.isdir(directory):
            chunks.append("missing\n")
            continue
        entries = []  # type: List[Tuple[str, str]]
        for root, dirnames, filenames in os.walk(directory):
            dirnames.sort()
            for name in sorted(filenames):
                full = os.path.join(root, name)
                entries.append((full, os.path.relpath(full, directory)))
        entries.sort()
        for full, rel in entries:
            try:
                with open(full, "rb") as fh:
                    chunks.append("%s  %s\n" % (hashlib.sha256(fh.read()).hexdigest(), rel))
            except OSError:
                chunks.append("missing\n")
    return hashlib.sha256("".join(chunks).encode("utf-8")).hexdigest()


def _parse_passthru(text):
    # type: (str) -> List[Tuple[str, str]]
    tokens = text.split()
    envs = []  # type: List[Tuple[str, str]]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-e", "--env") and i + 1 < len(tokens):
            pair = tokens[i + 1]
            if "=" in pair:
                key, value = pair.split("=", 1)
                envs.append((key, value))
            i += 2
            continue
        if tok.startswith("--env=") and "=" in tok[6:]:
            pair = tok[6:]
            key, value = pair.split("=", 1)
            envs.append((key, value))
        i += 1
    return envs


def _passthru_default(env):
    # type: (Mapping[str, str]) -> str
    return (
        "-e VLLM_ASCEND_V41_TRITON_SLOT_MAPPING=1 "
        "-e VLLM_ASCEND_ROPE_INDEX_SELECT=1 "
        "-e VLLM_ASCEND_V41_MOE_MASK_RANGE=1 "
        "-e VLLM_ASCEND_V41_QLI_NO_CANDIDATE=1 "
        "-e VLLM_ASCEND_V41_ENGRAM_WKV_TP=1 "
        "-e VLLM_ASCEND_V41_TP_SHARD_QLI=%s "
        "-e HCCL_OP_EXPANSION_MODE=AIV "
        "-e VLLM_USE_BREAKABLE_CUDAGRAPH=1"
        % _get(env, "VLLM_ASCEND_V41_TP_SHARD_QLI", "1")
    )


def build_server_plan(repo_root, caller_env, extra_args=(), runner=None,
                      path_exists=None, command_exists=None,
                      meminfo_text=None, dry_run=False):
    # type: (str, Mapping[str, str], Sequence[str], object, Optional[Callable[[str], bool]], Optional[Callable[[str], bool]], Optional[str], bool) -> ServerPlan
    """Resolve the full A2 server plan (pure; see module docstring).

    ``path_exists`` (if given) answers file-existence questions
    (MODEL/config.json, PGO .so).  ``command_exists`` (if given) gates
    the docker/tar prerequisite checks.  Docker probes (image identity,
    PGO destination, jemalloc) run only when ``runner`` is not None and
    the run is not a dry run.
    """
    extra = list(extra_args)
    raw = dict(caller_env)
    warnings = []  # type: List[str]
    eff = {}  # type: Dict[str, str]
    eff.update(raw)

    def put(key, value):
        # type: (str, str) -> str
        eff[key] = value
        return value

    def resolve(key, default):
        # type: (str, str) -> str
        return put(key, _get(raw, key, default))

    # ---- DEVICE gate ----------------------------------------------------
    device = _get(raw, "DEVICE", "a2")
    device_lc = device.lower()
    if device_lc in ("a3", "910c", "9362"):
        raise ServerError(
            "FATAL: start-server.sh is A2-only (910B3); for A3 (910C) use "
            "start-pd-a3.sh (docs/a3-pd-1p1d-ep16.md / docs/a3-pd-1p2d-ep8.md)",
            exit_code=2,
        )
    if device_lc not in ("a2", "910b", "910b3", "910b4", "910b4-1"):
        raise ServerError(
            "FATAL: DEVICE=%s (expected a2; for A3 use start-pd-a3.sh)" % device,
            exit_code=2,
        )
    eff["DEVICE"] = device

    repo_root_eff = repo_root if os.path.isabs(repo_root) else os.path.abspath(repo_root)
    base_cfg = load_base_config(repo_root_eff)

    # ---- Image / model --------------------------------------------------
    image = put("IMAGE", _get(raw, "IMAGE", base_cfg.base_image))
    if not image:
        raise ServerError(
            "FATAL: IMAGE must be set (IMAGE=<image>) or BASE_IMAGE in base.conf",
            exit_code=2,
        )
    model = raw.get("MODEL", "")
    if not model:
        raise ServerError(
            "FATAL: MODEL must be set (MODEL=<weights dir> with config.json)",
            exit_code=2,
        )
    eff["MODEL"] = model
    exists_fn = path_exists
    if exists_fn is None:
        exists_fn = os.path.isfile
    if not exists_fn(os.path.join(model, "config.json")):
        raise ServerError("FATAL: %s/config.json does not exist" % model, exit_code=1)

    dry = bool(dry_run) or _get(raw, "DRY_RUN", "0") == "1"
    eff["DRY_RUN"] = "1" if dry else _get(raw, "DRY_RUN", "0")

    # Image id mismatch warning (probe only with an explicit runner).
    if (runner is not None and not dry and base_cfg.base_image_id
            and image == base_cfg.base_image):
        try:
            probe = _run(runner, ["docker", "image", "inspect", image,
                                  "--format", "{{.Id}}"])
            actual_id = probe.stdout.strip()
        except Exception:
            actual_id = ""
        if actual_id and actual_id != base_cfg.base_image_id:
            warnings.extend([
                "[start] WARNING: actual Id of %s differs from base.conf" % image,
                "[start]       base.conf : %s" % base_cfg.base_image_id,
                "[start]       actual    : %s" % actual_id,
                "[start]       tag re-pushed? this branch's measured data "
                "only holds for the base.conf Id.",
            ])

    # ---- Tunables --------------------------------------------------------
    resolve("PORT", "8000")
    resolve("NAME", "dsv41")
    resolve("SERVED_NAME", "DeepSeek-V4.1-Flash")
    resolve("TP", "8")
    resolve("MAXLEN", "1048576")
    resolve("BAT", "4096")
    resolve("MAX_SEQS", "32")
    resolve("GPU_UTIL", "0.94")
    resolve("RENDERER_NUM_WORKERS", "8")
    resolve("BLOCK", "128")
    resolve("SPEC_TOKENS", "5")
    resolve("VLLM_1214_PATCH", "0")
    resolve("EC_PATCH", "0")
    resolve("VLLM_TTFT_CPU_OPT_PATCH", "1")
    resolve("MM_ENCODER_PARALLEL", "1")
    resolve("MM_ENCODER_TP_MODE", "data")
    resolve("ENCODER_CACHE_TOKENS", "32768")
    resolve("ENCODER_COMPUTE_TOKENS", "0")
    for key in ("VLLM_1214_PATCH", "EC_PATCH", "MM_ENCODER_PARALLEL",
                "VLLM_TTFT_CPU_OPT_PATCH"):
        if eff[key] not in ("0", "1"):
            raise ServerError(
                "FATAL: %s=%s (expected 0/1)" % (key, eff[key]), exit_code=2)
    if eff["MM_ENCODER_TP_MODE"] not in ("data", "weights"):
        raise ServerError(
            "FATAL: MM_ENCODER_TP_MODE=%s (expected data/weights)"
            % eff["MM_ENCODER_TP_MODE"], exit_code=2)
    for key in ("ENCODER_CACHE_TOKENS", "ENCODER_COMPUTE_TOKENS"):
        if not _UINT_RE.match(eff[key]):
            raise ServerError(
                "FATAL: %s=%s (expected non-negative integer)" % (key, eff[key]),
                exit_code=2)

    eff["MULTISTREAM_SHARED_EXPERT"] = _norm_bool01(
        raw, "MULTISTREAM_SHARED_EXPERT", "1")

    pd_role = resolve("PD_ROLE", "none")
    if pd_role not in ("none", "prefill", "decode"):
        raise ServerError(
            "FATAL: PD_ROLE=%s (expected none/prefill/decode)" % pd_role,
            exit_code=2)

    # STATIC_KERNEL: prefill defaults off (eager), everything else on.
    static_default = "0" if pd_role == "prefill" else "1"
    eff["STATIC_KERNEL"] = _norm_bool01(raw, "STATIC_KERNEL", static_default)
    eff["SUPER_KERNEL"] = _norm_bool01(raw, "SUPER_KERNEL", "0")

    src_dir = put("SRC_DIR", _get(raw, "SRC_DIR", base_cfg.base_tree or os.path.join(repo_root_eff, "tree")))

    # PGO .so path (existence adjudicated below, after A2 defaults).
    pgo_explicit = bool(raw.get("PGO_SO", ""))
    pgo_so = raw.get("PGO_SO", "")
    if not pgo_so and base_cfg.base_pgo_so:
        pgo_so = base_cfg.base_pgo_so
    if pgo_so:
        pgo_so = os.path.normpath(os.path.abspath(pgo_so))
    if _get(raw, "PGO", "1") == "0":
        pgo_so = ""
    eff["PGO_SO"] = pgo_so

    hostname = _short_hostname()
    log_dir = raw.get("LOG_DIR", "")
    if not log_dir:
        runtime_root = raw.get("RUNTIME_ROOT", "")
        if runtime_root:
            log_dir = os.path.join(os.path.normpath(os.path.abspath(runtime_root)),
                                   hostname, eff["NAME"])
        else:
            log_dir = os.path.join(repo_root_eff, "runtime", hostname, eff["NAME"])
    eff["LOG_DIR"] = log_dir
    cache_dir = resolve("CACHE_DIR", os.path.join(log_dir, "cache"))
    pycache_dir = resolve("PYCACHE_DIR", os.path.join(log_dir, "run", "pycache"))
    triton_cache = resolve("TRITON_CACHE_DIR", os.path.join(cache_dir, "triton"))
    numba_cache = resolve("NUMBA_CACHE_DIR", os.path.join(cache_dir, "numba"))
    sk_cache = resolve("STATIC_KERNEL_CACHE_DIR",
                       os.path.join(cache_dir, "static_kernel_compile_outputs"))
    sk_install = resolve("STATIC_KERNEL_INSTALL_CACHE_DIR",
                         os.path.join(cache_dir, "static_kernel_install_cache"))

    resolve("VLLM_ASCEND_V41_COMPACT_KV_SLOTS", "1")
    has_0011 = _series_has(repo_root_eff, "0011-")
    quant_default = "nope448_int8" if has_0011 else "none"
    quant_raw = _get(raw, "VLLM_ASCEND_V41_LONG_KV_QUANT", quant_default)
    quant_lc = quant_raw.lower()
    if quant_lc in ("", "0", "false", "off", "none", "bf16"):
        quant = "none"
    elif quant_lc == "nope448_int8":
        quant = "nope448_int8"
    else:
        raise ServerError(
            "FATAL: VLLM_ASCEND_V41_LONG_KV_QUANT=%s "
            "(expected nope448_int8 or off/none)" % quant_raw, exit_code=2)
    if not has_0011 and quant != "none":
        warnings.append(
            "[start] NOTE: series.conf does not enable 0011; "
            "VLLM_ASCEND_V41_LONG_KV_QUANT=%s forced back to none "
            "(OPP build skipped)" % quant)
        quant = "none"
    eff["VLLM_ASCEND_V41_LONG_KV_QUANT"] = quant

    custom_opp_dir = resolve("CUSTOM_OPP_DIR", os.path.join(src_dir, "custom_opp_smla_kv8"))

    int8_raw = resolve("INT8_LONG_KV", "1")
    if int8_raw not in ("0", "1"):
        raise ServerError(
            "FATAL: INT8_LONG_KV=%s (expected 0/1)" % int8_raw, exit_code=2)
    int8_enabled = int8_raw == "1"
    if not _series_has(repo_root_eff, "0013-"):
        if int8_enabled:
            warnings.append(
                "[start] NOTE: series.conf does not enable 0013; "
                "INT8_LONG_KV forced back to 0 (no --kv-cache-dtype)")
        int8_enabled = False
        eff["INT8_LONG_KV"] = "0"

    custom_opp_int8_dir = resolve(
        "CUSTOM_OPP_INT8_DIR", os.path.join(src_dir, "custom_opp_int8kv"))
    binding_fp_file = resolve(
        "BINDING_FINGERPRINT_FILE", os.path.join(src_dir, ".binding-fingerprint"))

    a2_raw = resolve("A2_ASCENDC_KERNELS", "1")
    if a2_raw not in ("0", "1"):
        raise ServerError(
            "FATAL: A2_ASCENDC_KERNELS=%s (expected 0/1)" % a2_raw, exit_code=2)
    a2_enabled = a2_raw == "1"
    a2_kernels_dir = resolve(
        "A2_DECODE_KERNELS_DIR", os.path.join(src_dir, "a2_decode_kernels"))

    # NUM_GPU_BLOCKS_OVERRIDE: presence-sensitive (pd_cli always sets it).
    if "NUM_GPU_BLOCKS_OVERRIDE" in raw:
        blocks_raw = raw.get("NUM_GPU_BLOCKS_OVERRIDE", "")
    elif int8_enabled:
        blocks_raw = "68000"
    elif quant == "nope448_int8" and eff["VLLM_ASCEND_V41_COMPACT_KV_SLOTS"] == "1":
        blocks_raw = "67793"
    else:
        blocks_raw = ""
    blocks_lc = blocks_raw.lower()
    if blocks_lc in ("", "0", "auto", "off", "none"):
        blocks = ""
    elif _POS_UINT_RE.match(blocks_raw):
        blocks = blocks_raw
    else:
        raise ServerError(
            "FATAL: NUM_GPU_BLOCKS_OVERRIDE=%s (expected positive int or 0/auto)"
            % blocks_raw, exit_code=2)
    eff["NUM_GPU_BLOCKS_OVERRIDE"] = blocks

    kv_conf_dir = resolve("KV_CONF_DIR", os.path.join(log_dir, "kv"))
    if not os.path.isabs(kv_conf_dir):
        kv_conf_dir = put("KV_CONF_DIR", os.path.abspath(kv_conf_dir))

    resolve("CUDAGRAPH_MODE", "FULL_AND_PIECEWISE")
    resolve("PREFILL_CUDAGRAPH_SIZES", "16,32,64,128,144,192,256,512")
    resolve("DECODE_CUDAGRAPH_REQ_SIZES",
            "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,28,32")
    resolve("CUDAGRAPH_SIZES",
            "1,2,4,8,16,24,30,32,40,48,54,56,64,72,78,80,88,96,102,104,112,"
            "120,126,128,136,144,150,152,160,168,174,176,184,192")

    passthru_str = put("PASSTHRU_ENVS_STR",
                       _get(raw, "PASSTHRU_ENVS_STR", _passthru_default(raw)))
    passthru_envs = _parse_passthru(passthru_str)

    prepare_raw = resolve("PREPARE_ONLY", "0")
    if prepare_raw not in ("0", "1"):
        raise ServerError(
            "FATAL: PREPARE_ONLY=%s (expected 0/1)" % prepare_raw, exit_code=2)
    prepare_only = prepare_raw == "1"

    # Optional docker/tar prerequisites (only when the caller supplies
    # a command_exists probe; host checks proper live in execute).
    if command_exists is not None:
        for tool in ("docker", "tar"):
            if not command_exists(tool):
                raise ServerError("FATAL: missing command %s" % tool, exit_code=1)
        if runner is not None and not dry:
            insp = _run(runner, ["docker", "image", "inspect", image])
            if insp.returncode != 0:
                raise ServerError(
                    "FATAL: image %s not present locally (docker pull/load first)"
                    % image, exit_code=1)

    # ---- KV offload plan (pure) -----------------------------------------
    # Pass the resolved env so KV_LOCAL_RANKS/TP/NAME/PORT defaults line up.
    kv_env = dict(eff)
    kv_env["IMAGE"] = image
    kv_plan = build_kv_offload_plan(
        kv_env, repo_root_eff,
        command_exists=command_exists, meminfo_text=meminfo_text)
    kv_active = bool(kv_plan.enabled)

    # ---- PGO mount -------------------------------------------------------
    pgo_dest_eff = ""
    pgo_mounts = []  # type: List[VolumeMount]
    if pgo_so and not exists_fn(pgo_so):
        if pgo_explicit:
            raise ServerError("FATAL: PGO_SO=%s does not exist" % pgo_so, exit_code=1)
        warnings.append(
            "[start] default PGO artifact not found (%s); skipping PGO "
            "(see README section 5; costs ~3-5%% latency)" % pgo_so)
        pgo_so = ""
        eff["PGO_SO"] = ""
    if pgo_so:
        override_dest = raw.get("PGO_DEST", "")
        if runner is not None and not dry and not override_dest:
            pgo_dest_eff, probe_warning = probe_pgo_dest(
                image, base_cfg, override_pgo_dest="", runner=runner,
                dry_run=dry)
            if probe_warning:
                warnings.append(probe_warning)
        elif override_dest:
            pgo_dest_eff = override_dest
        elif base_cfg.base_pgo_dest_hint:
            pgo_dest_eff = base_cfg.base_pgo_dest_hint
        else:
            ver = base_cfg.base_py_ver_eff or "3.12.13"
            minor = ver.rsplit(".", 1)[0] if "." in ver else ver
            pgo_dest_eff = "/usr/local/python%s/lib/libpython%s.so.1.0" % (ver, minor)
        eff["PGO_DEST_EFF"] = pgo_dest_eff
        pgo_mounts.append(VolumeMount(pgo_so, pgo_dest_eff, "ro"))
        if (base_cfg.base_pgo_artifact_pyver and base_cfg.base_python_ver
                and base_cfg.base_pgo_artifact_pyver != base_cfg.base_python_ver):
            warnings.append(
                "[start] NOTE: PGO artifact built with python %s, image has "
                "%s (cross-version mount, measured usable)"
                % (base_cfg.base_pgo_artifact_pyver, base_cfg.base_python_ver))

    # ---- OPP / A2 mounts + envs (build decisions live in execute) -------
    opp_envs = [("VLLM_ASCEND_V41_LONG_KV_QUANT", quant)]
    opp_mounts = []  # type: List[VolumeMount]
    opp_override = raw.get("VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH", "")
    if quant == "nope448_int8":
        if opp_override:
            opp_envs.append(("VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH", opp_override))
        else:
            opp_mounts.append(VolumeMount(
                custom_opp_dir, "/workspace/custom_opp_smla_kv8", "ro"))
            opp_envs.append((
                "VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH",
                "/workspace/custom_opp_smla_kv8/vendors/custom_transformer"))
    if int8_enabled:
        opp_mounts.append(VolumeMount(
            custom_opp_int8_dir, "/workspace/custom_opp_int8kv", "ro"))
        opp_envs.append((
            "ASCEND_CUSTOM_OPP_PATH",
            "/workspace/custom_opp_int8kv/vendors/custom_transformer:"
            "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/"
            "vendors/custom_transformer"))

    a2_envs = []  # type: List[Tuple[str, str]]
    a2_mounts = []  # type: List[VolumeMount]
    if a2_enabled:
        a2_mounts.append(VolumeMount(
            a2_kernels_dir, "/workspace/a2_decode_kernels", "ro"))
        a2_defaults = (
            ("DSV41_OPT_ROPE_SCATTER", "1"), ("DSV41_OPT_ROPE_MAX_M", "192"),
            ("DSV41_OPT_ROPE_SCATTER_A2", "1"), ("DSV41_OPT_MHC", "1"),
            ("DSV41_OPT_MHC_MAX_M", "4096"), ("DSV41_OPT_MHC_CAPTURE_MAX_M", "96"),
            ("DSV41_OPT_MHC_FUSE_DQ", "1"), ("DSV41_OPT_MHC_FUSE_GATE", "1"),
            ("DSV41_OPT_MHC_GATE_MAX_M", "96"), ("DSV41_OPT_MOE_INIT_REUSE_DQ", "1"),
            ("DSV41_OPT_EP8_MOE", "1"), ("DSV41_OPT_EP8_MAX_T", "48"),
            ("DSV41_OPT_QB8", "1"), ("DSV41_OPT_QB8_MODE", "6"),
            ("DSV41_OPT_QB8_MAX_M", "128"), ("DSV41_OPT_W8A8_NZ", "1"),
            ("DSV41_OPT_W8NZ_SD_MAX_M", "192"), ("DSV41_OPT_ASYNC_DEV_META", "1"),
            ("DSV41_OPT_REPLAY_SMLA_DEDUP", "1"),
        )
        for key, default in a2_defaults:
            a2_envs.append((key, _get(raw, key, default)))
        for key in ("DSV41_OPT_MHC_SO", "DSV41_OPT_EP8_SO", "DSV41_OPT_QB8_SO",
                    "DSV41_OPT_W8A8_NZ_SO", "DSV41_OPT_ROPE_SCATTER_A2_SO"):
            if raw.get(key, ""):
                a2_envs.append((key, raw[key]))

    # ---- Compilation / additional / speculative JSON ---------------------
    if eff["CUDAGRAPH_MODE"] in ("FULL_AND_PIECEWISE", "PIECEWISE"):
        compilation_json = (
            '{"cudagraph_mode":"%s",'
            '"prefill_cudagraph_capture_token_sizes":[%s],'
            '"decode_cudagraph_capture_request_sizes":[%s]}'
            % (eff["CUDAGRAPH_MODE"], eff["PREFILL_CUDAGRAPH_SIZES"],
               eff["DECODE_CUDAGRAPH_REQ_SIZES"]))
    else:
        compilation_json = (
            '{"cudagraph_mode":"%s","cudagraph_capture_sizes":[%s]}'
            % (eff["CUDAGRAPH_MODE"], eff["CUDAGRAPH_SIZES"]))
    addl_json = (
        '{"enable_cpu_binding":true,'
        '"ascend_compilation_config":{"enable_npugraph_ex":false,'
        '"enable_static_kernel":%s,"enable_super_kernel":%s},'
        '"multistream_overlap_shared_expert":%s}'
        % (eff["STATIC_KERNEL"], eff["SUPER_KERNEL"],
           eff["MULTISTREAM_SHARED_EXPERT"]))
    spec_eager = "true" if pd_role == "prefill" else "false"
    spec_json = ('{"method":"dspark","num_speculative_tokens":%s,'
                 '"enforce_eager":%s}' % (eff["SPEC_TOKENS"], spec_eager))
    mtload_json = '{"enable_multithread_load":true,"num_threads":128}'
    comp_args = (["--enforce-eager"] if pd_role == "prefill"
                 else ["--compilation-config", compilation_json])

    # ---- jemalloc ---------------------------------------------------------
    jemalloc_eff = ""
    if "JEMALLOC" in raw:
        jemalloc_eff = raw.get("JEMALLOC", "")
    elif runner is not None and not dry:
        jemalloc_eff, jm_warning = probe_jemalloc(
            image, raw, runner=runner, dry_run=dry)
        if jm_warning:
            warnings.append(jm_warning)
    eff["JEMALLOC_EFF"] = jemalloc_eff

    # ---- PD role JSON ------------------------------------------------------
    pd_envs = []  # type: List[Tuple[str, str]]
    pd_args = []  # type: List[str]
    pd_kt_json = None  # type: Optional[str]
    kv_args = []  # type: List[str]
    kv_dict = json.loads(KV_TRANSFER_CONFIG_JSON) if kv_active else None
    if kv_active and pd_role == "none":
        kv_args = ["--kv-transfer-config", KV_TRANSFER_CONFIG_JSON]

    if pd_role != "none":
        eff["PD_PREFILL_TP"] = _get(raw, "PD_PREFILL_TP", eff["TP"])
        eff["PD_DECODE_TP"] = _get(raw, "PD_DECODE_TP", eff["TP"])
        eff["PD_ENGINE_ID"] = _get(raw, "PD_ENGINE_ID", eff["NAME"])
        mc_timeout = _get(raw, "MC_TRANSFER_TIMEOUT", "120000")
        mc_conn = _get(raw, "VLLM_MOONCAKE_CONNECTOR_TIMEOUT", "1800")
        pd_kv_port = _get(raw, "PD_KV_PORT",
                          "30001" if pd_role == "prefill" else "30101")
        pd_kv_role = "kv_producer" if pd_role == "prefill" else "kv_consumer"
        if not _UINT_RE.match(pd_kv_port):
            raise ServerError(
                "FATAL: PD_KV_PORT=%s (expected integer)" % pd_kv_port,
                exit_code=2)
        if 20000 <= int(pd_kv_port) < 28000:
            raise ServerError(
                "FATAL: PD_KV_PORT=%s falls in ADXL dynamic range "
                "[20000, 28000); use 30000+" % pd_kv_port, exit_code=2)
        pd_envs.append(("MC_TRANSFER_TIMEOUT", mc_timeout))
        pd_envs.append(("VLLM_MOONCAKE_CONNECTOR_TIMEOUT", mc_conn))
        if raw.get("PD_LOCAL_IP", ""):
            pd_envs.append(("HCCL_IF_IP", raw["PD_LOCAL_IP"]))
        if raw.get("PD_NIC", ""):
            pd_envs.extend([
                ("GLOO_SOCKET_IFNAME", raw["PD_NIC"]),
                ("TP_SOCKET_IFNAME", raw["PD_NIC"]),
                ("HCCL_SOCKET_IFNAME", raw["PD_NIC"]),
            ])
        mc_extra = ('{"prefill":{"dp_size":1,"tp_size":%s},'
                    '"decode":{"dp_size":1,"tp_size":%s}'
                    % (eff["PD_PREFILL_TP"], eff["PD_DECODE_TP"]))
        pull_mode = raw.get("PD_PULL_TRANSFER_MODE", "")
        if pull_mode:
            if pull_mode not in ("batch", "request"):
                raise ServerError(
                    "FATAL: PD_PULL_TRANSFER_MODE=%s (expected batch/request)"
                    % pull_mode, exit_code=2)
            mc_extra += ',"pull_transfer_mode":"%s"' % pull_mode
        mc_extra += "}"
        eff["PD_KV_PORT"] = pd_kv_port
        eff["PD_MC_EXTRA"] = mc_extra
        if kv_active:
            kv_args = []
            protocol = _get(raw, "KV_PROTOCOL", "host_shm")
            if protocol == "device_rdma":
                pd_envs.append(("HCCL_INTRA_ROCE_ENABLE",
                                _get(raw, "HCCL_INTRA_ROCE_ENABLE", "1")))
            lookup = _get(raw, "PD_KV_LOOKUP_RPC_PORT",
                          "0" if pd_role == "prefill" else "1")
            eff["PD_LOOKUP_RPC"] = lookup
            if pd_role == "prefill":
                store_extra = ('{"backend":"memcache","lookup_rpc_port":"%s",'
                               '"use_layerwise":false}' % lookup)
            else:
                save_raw = _get(raw, "PD_SAVE_DECODE_CACHE", "1")
                if save_raw in ("1", "true", "True"):
                    save_dec = "true"
                elif save_raw in ("0", "false", "False"):
                    save_dec = "false"
                else:
                    raise ServerError(
                        "FATAL: PD_SAVE_DECODE_CACHE=%s (expected 0/1)"
                        % save_raw, exit_code=2)
                store_extra = (
                    '{"backend":"memcache","lookup_rpc_port":"%s",'
                    '"save_decode_cache":%s,"use_layerwise":false}'
                    % (lookup, save_dec))
            pd_kt_json = (
                '{"kv_connector":"MultiConnector","kv_role":"%s",'
                '"engine_id":"%s","kv_connector_extra_config":{"connectors":['
                '{"kv_connector":"MooncakeConnectorV2","kv_role":"%s",'
                '"kv_port":"%s","kv_connector_extra_config":%s},'
                '{"kv_connector":"AscendStoreConnector","kv_role":"%s",'
                '"kv_connector_extra_config":%s}]}}'
                % (pd_kv_role, eff["PD_ENGINE_ID"], pd_kv_role, pd_kv_port,
                   mc_extra, pd_kv_role, store_extra))
        else:
            pd_kt_json = (
                '{"kv_connector":"MooncakeConnectorV2","kv_role":"%s",'
                '"kv_port":"%s","engine_id":"%s",'
                '"kv_connector_extra_config":%s}'
                % (pd_kv_role, pd_kv_port, eff["PD_ENGINE_ID"], mc_extra))
        pd_args = ["--kv-transfer-config", pd_kt_json]
        try:
            kv_dict = json.loads(pd_kt_json)
        except ValueError:
            kv_dict = None

    # A manual --kv-transfer-config in extra_args wins for inspection.
    for idx, tok in enumerate(extra[:-1]):
        if tok == "--kv-transfer-config":
            try:
                kv_dict = json.loads(extra[idx + 1])
            except ValueError:
                pass

    # ---- vLLM args ---------------------------------------------------------
    mm_args = []  # type: List[str]
    if eff["MM_ENCODER_PARALLEL"] == "1":
        mm_args = ["--mm-encoder-tp-mode", eff["MM_ENCODER_TP_MODE"]]
    elif eff["MM_ENCODER_TP_MODE"] != "weights":
        warnings.append(
            "[start] WARN: MM_ENCODER_PARALLEL=0 ignores "
            "MM_ENCODER_TP_MODE=%s" % eff["MM_ENCODER_TP_MODE"])
    encoder_args = (["--encoder-cache-size", eff["ENCODER_CACHE_TOKENS"]]
                    if eff["ENCODER_CACHE_TOKENS"] != "0" else [])
    kv_dtype_args = ["--kv-cache-dtype", "int8_swa_bf16"] if int8_enabled else []
    extra_kv_args = (["--num-gpu-blocks-override", blocks] if blocks else [])

    vllm_args = []  # type: List[str]
    vllm_args += ["--served-model-name", eff["SERVED_NAME"],
                  "--host", "0.0.0.0", "--port", eff["PORT"],
                  "--tensor-parallel-size", eff["TP"],
                  "--enable-expert-parallel",
                  "--max-model-len", eff["MAXLEN"],
                  "--max-num-batched-tokens", eff["BAT"],
                  "--max-num-seqs", eff["MAX_SEQS"],
                  "--gpu-memory-utilization", eff["GPU_UTIL"],
                  "--block-size", eff["BLOCK"],
                  "--renderer-num-workers", eff["RENDERER_NUM_WORKERS"],
                  "--tokenizer-mode", "deepseek_v41",
                  "--reasoning-parser", "deepseek_v41",
                  "--tool-call-parser", "deepseek_v41",
                  "--enable-auto-tool-choice", "--trust-remote-code",
                  "--quantization", "ascend",
                  "--safetensors-load-strategy", "lazy"]
    vllm_args += comp_args
    vllm_args += ["--model-loader-extra-config", mtload_json,
                  "--additional-config", addl_json,
                  "--speculative-config", spec_json,
                  "--enable-prompt-tokens-details"]
    vllm_args += mm_args
    vllm_args += encoder_args
    vllm_args += kv_args
    vllm_args += kv_dtype_args
    vllm_args += extra_kv_args
    vllm_args += pd_args
    vllm_args += extra

    # ---- Container spec ------------------------------------------------------
    src_mode = _get(raw, "SRC_MOUNT_MODE", "ro")
    kv_envs = list(kv_plan.extra_env) if kv_active else []
    spec_env = [
        ("ASCEND_RT_VISIBLE_DEVICES", _get(raw, "DEVICES_SPEC", "0,1,2,3,4,5,6,7")),
        ("PYTHONPYCACHEPREFIX", "/workspace/run/pycache"),
        ("TRITON_ASCEND_ARCH", _get(raw, "TRITON_ARCH", "Ascend910B1")),
        ("VLLM_ENGINE_READY_TIMEOUT_S", _get(raw, "VLLM_ENGINE_READY_TIMEOUT_S", "3600")),
        ("TASK_QUEUE_ENABLE", "1"),
        ("OMP_NUM_THREADS", _get(raw, "OMP_NUM_THREADS", "10")),
        ("LOCAL_WORLD_SIZE", eff["TP"]),
        ("TE_PARALLEL_COMPILER", _get(raw, "TE_PARALLEL_COMPILER", "1")),
        ("CANN_KNOWLEDGE_BANK_PROCESS_NUM", _get(raw, "CANN_KNOWLEDGE_BANK_PROCESS_NUM", "1")),
        ("MAX_COMPILE_CORE_NUMBER", _get(raw, "MAX_COMPILE_CORE_NUMBER", "1")),
        ("VLLM_ASCEND_STATIC_KERNEL_JOBS", _get(raw, "VLLM_ASCEND_STATIC_KERNEL_JOBS", "96")),
        ("VLLM_ASCEND_STATIC_KERNEL_OP_CACHE", _get(raw, "VLLM_ASCEND_STATIC_KERNEL_OP_CACHE", "1")),
        ("VLLM_ASCEND_V41_COMPACT_KV_SLOTS", eff["VLLM_ASCEND_V41_COMPACT_KV_SLOTS"]),
    ]
    spec_env += opp_envs
    spec_env += a2_envs
    if jemalloc_eff:
        spec_env.append(("LD_PRELOAD", jemalloc_eff))
    spec_env += passthru_envs
    spec_env += kv_envs
    spec_env += pd_envs

    mounts = []  # type: List[VolumeMount]
    mounts += opp_mounts
    mounts += a2_mounts
    mounts += pgo_mounts
    mounts += list(_DRIVER_MOUNTS)
    mounts.append(VolumeMount("/tmp", "/tmp", ""))
    if kv_active:
        mounts += list(kv_plan.extra_mounts)
    mounts += [
        VolumeMount(model, model, "ro"),
        VolumeMount(os.path.join(log_dir, "run"), "/workspace/run", "rw"),
        VolumeMount(pycache_dir, "/workspace/run/pycache", "rw"),
        VolumeMount(os.path.join(log_dir, "logs"), "/workspace/logs", "rw"),
        VolumeMount(os.path.join(log_dir, "logs", "ascend_plog"), "/root/ascend", "rw"),
        VolumeMount(os.path.join(log_dir, "logs", "ascend_npulog"), "/var/log/npu", "rw"),
        VolumeMount(sk_cache, "/workspace/static_kernel_compile_outputs", "rw"),
        VolumeMount(sk_install, "/workspace/static_kernel_install_cache", "rw"),
        VolumeMount(os.path.join(cache_dir, "kernel_meta"), "/workspace/kernel_meta", "rw"),
        VolumeMount(os.path.join(cache_dir, "vllm_cache"), "/root/.cache/vllm", "rw"),
        VolumeMount(triton_cache, "/root/.triton", "rw"),
        VolumeMount(numba_cache, "/root/.cache/numba", "rw"),
        VolumeMount(os.path.join(src_dir, "vllm-ascend"),
                    "/vllm-workspace/vllm-ascend", src_mode),
        VolumeMount(os.path.join(src_dir, "vllm"), "/vllm-workspace/vllm", src_mode),
    ]

    container_spec = ContainerSpec(
        name=eff["NAME"],
        image=image,
        command=tuple(["serve", model] + vllm_args),
        entrypoint="vllm",
        devices=build_davinci_devices(range(8)),
        mounts=tuple(mounts),
        env=tuple(spec_env),
        network="host",
        ipc="",
        privileged=True,
        shm_size="512g",
        detach=False,
        remove=True,
        extra_docker_args=("-w", "/workspace"),
    )

    # Preserve caller keys not explicitly resolved (pd_cli passthrough).
    for key, value in raw.items():
        if key not in eff:
            eff[key] = value

    return ServerPlan(
        env=dict(eff),
        base_cfg=base_cfg,
        kv_plan=kv_plan,
        prepare_only=prepare_only,
        pd_role=pd_role,
        container_spec=container_spec,
        vllm_args=tuple(vllm_args),
        kv_transfer_config=kv_dict,
        warnings=tuple(warnings),
        repo_root=repo_root_eff,
        log_path=os.path.join(log_dir, "logs", "server.log"),
    )


def _emit(out, message):
    # type: (object, str) -> None
    if out is None:
        print(message)
    else:
        out.write(message + "\n")


def _emit_err(err, message):
    # type: (object, str) -> None
    if err is None:
        print(message, file=sys.stderr)
    else:
        err.write(message + "\n")


def _apply_patch(runner, git_ok, tree_dir, patch_file, label):
    # type: (object, bool, str, str, str) -> None
    if git_ok:
        result = _run(runner, ["git", "-C", tree_dir, "apply", patch_file])
        if result.returncode != 0:
            raise ServerError(
                "FATAL: git apply failed %s (use DRY_RUN=1 or check manually)"
                % label, exit_code=1)
    elif runner is None:
        with open(patch_file, "r", encoding="utf-8") as fh:
            proc = subprocess.run(["patch", "-p1", "-d", tree_dir],
                                  stdin=fh, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE,
                                  universal_newlines=True)
        if proc.returncode != 0:
            raise ServerError("FATAL: patch failed %s" % label, exit_code=1)
    else:
        result = _run(runner, ["patch", "-p1", "-d", tree_dir])
        if result.returncode != 0:
            raise ServerError("FATAL: patch failed %s" % label, exit_code=1)


def _docker_build_run(runner, argv, label):
    # type: (object, List[str], str) -> None
    result = _run(runner, argv)
    if result.returncode != 0:
        raise ServerError("FATAL: %s failed (rc=%d)" % (label, result.returncode),
                          exit_code=1)


def prepare_a2_tree(plan, runner=None, dry_run=False, out=None, err=None,
                    command_exists=None, path_exists=None):
    # type: (ServerPlan, object, bool, object, object, Optional[Callable[[str], bool]], Optional[Callable[[str], bool]]) -> int
    """Patch-tree fingerprint check/rebuild + artifact/gate/OPP builds.

    Phase-C seam: A3's ``prepare`` can later share this fingerprint and
    rebuild machinery.  ``runner=None`` means real subprocess execution;
    an injected runner records/simulates every external command (the
    tar extraction then runs docker-tar and host-tar as two recorded
    calls).  Raises :class:`ServerError` with shell exit codes.
    """
    if dry_run:
        return 0
    env = plan.env
    repo_root = plan.repo_root
    src_dir = env.get("SRC_DIR", "")
    image = env.get("IMAGE", "")
    exists = path_exists if path_exists is not None else os.path.exists

    git_ok = command_exists("git") if command_exists is not None else (
        shutil.which("git") is not None)

    image_id = _image_identity(image, runner)
    want_fp = series_fingerprint(repo_root, env, image, runner=runner)
    marker = os.path.join(src_dir, ".patches-applied")
    have_lines = _read_lines(marker) if exists(marker) else []
    have_fp = have_lines[0] if have_lines else ""
    have_state = have_lines[1] if len(have_lines) > 1 else ""

    need_prepare = False
    why = ""
    if want_fp != have_fp:
        need_prepare = True
        why = ("patch series or base image changed (want %s, tree has %s)"
               % (want_fp[:12], have_fp[:12]))
    elif not have_state:
        need_prepare = True
        why = "tree has no state fingerprint (built by an older version)"
    else:
        actual_state = tree_state_fingerprint(src_dir, runner=runner)
        if actual_state != have_state:
            need_prepare = True
            why = "tree contents differ from build time (modified/residue)"

    if _get(env, "SKIP_PREPARE", "0") == "1" and need_prepare:
        _emit_err(err, "[start] SKIP_PREPARE=1: skipping rebuild but tree "
                       "state is off -- %s" % why)
        need_prepare = False

    if need_prepare:
        if have_fp:
            _emit(out, "[start] rebuilding source tree -- %s" % why)
        else:
            _emit(out, "[start] preparing source tree -> %s "
                       "(first time ~1 min, ~0.6 GB)" % src_dir)
        if src_dir in ("/", "/mnt", "/mnt/nfs", "/mnt/nfs/services"):
            raise ServerError(
                "FATAL: refusing to delete trees under %s (SRC_DIR too shallow)"
                % src_dir, exit_code=2)
        if not os.path.isabs(src_dir):
            raise ServerError(
                "FATAL: SRC_DIR=%s must be absolute (rebuild deletes old tree)"
                % src_dir, exit_code=2)
        for sub in ("vllm-ascend", "vllm"):
            target = os.path.join(src_dir, sub)
            if os.path.exists(target):
                _emit(out, "[start]   clearing old %s" % sub)
                if os.path.isdir(target) and not os.path.islink(target):
                    shutil.rmtree(target)
                else:
                    os.remove(target)
        binding_file = env.get("BINDING_FINGERPRINT_FILE", "")
        if binding_file and os.path.isfile(binding_file):
            os.remove(binding_file)
        os.makedirs(os.path.join(src_dir, "vllm-ascend"), exist_ok=True)
        os.makedirs(os.path.join(src_dir, "vllm"), exist_ok=True)

        tar_argv = (["docker", "run", "--rm", "--entrypoint", "tar", image,
                     "-C", "/vllm-workspace", "-cf", "-"]
                    + list(_TAR_EXCLUDES) + ["vllm-ascend", "vllm"])
        if runner is None:
            docker_proc = subprocess.Popen(
                tar_argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            tar_proc = subprocess.Popen(
                ["tar", "-xf", "-", "-C", src_dir],
                stdin=docker_proc.stdout, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE)
            if docker_proc.stdout is not None:
                docker_proc.stdout.close()
            tar_out, tar_err = tar_proc.communicate()
            docker_err = docker_proc.communicate()[1] if docker_proc.stderr else b""
            if docker_proc.returncode != 0 or tar_proc.returncode != 0:
                raise ServerError(
                    "FATAL: extracting stock tree from %s failed (%s%s)"
                    % (image, docker_err.decode("utf-8", "replace"),
                       tar_err.decode("utf-8", "replace")), exit_code=1)
            _ = tar_out
        else:
            extracted = _run(runner, tar_argv)
            if extracted.returncode != 0:
                raise ServerError(
                    "FATAL: extracting stock tree from %s failed" % image,
                    exit_code=1)
            untarred = _run(runner, ["tar", "-xf", "-", "-C", src_dir])
            if untarred.returncode != 0:
                raise ServerError(
                    "FATAL: untarring stock tree into %s failed" % src_dir,
                    exit_code=1)

        if env.get("VLLM_1214_PATCH", "0") == "1":
            _emit_err(err, "[start]   NOTE: VLLM_1214_PATCH=1 is retired; "
                           "always using vllm.patch")
        vllm_patch = os.path.join(repo_root, "vllm.patch")
        if not os.path.isfile(vllm_patch):
            raise ServerError("FATAL: missing patch %s" % vllm_patch, exit_code=1)
        va_tree = os.path.join(src_dir, "vllm-ascend")
        for name in series_list(repo_root, env):
            patch_path = os.path.join(repo_root, "patches", name)
            if not os.path.isfile(patch_path):
                raise ServerError(
                    "FATAL: series entry %s does not exist" % name, exit_code=1)
            _apply_patch(runner, git_ok, va_tree, patch_path, name)
            _emit(out, "[start]   applied %s" % name)
        _apply_patch(runner, git_ok, os.path.join(src_dir, "vllm"),
                     vllm_patch, "vllm.patch")
        _emit(out, "[start]   applied vllm.patch")
        if env.get("EC_PATCH", "0") == "1":
            _emit(out, "[start]   NOTE: EC_PATCH=1 is retired; encoder cache "
                       "uses native --encoder-cache-size")
        if env.get("VLLM_TTFT_CPU_OPT_PATCH", "1") == "1":
            ttft_patch = os.path.join(repo_root, "vllm-ttft-cpu-opt.patch")
            if not os.path.isfile(ttft_patch):
                raise ServerError(
                    "FATAL: missing patch %s" % ttft_patch, exit_code=1)
            _apply_patch(runner, git_ok, os.path.join(src_dir, "vllm"),
                         ttft_patch, "vllm-ttft-cpu-opt.patch")
            _emit(out, "[start]   applied vllm-ttft-cpu-opt.patch")
        state_fp = tree_state_fingerprint(src_dir, runner=runner)
        with open(marker, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("%s\n%s\n%s\n" % (want_fp, state_fp, image_id))
        _emit(out, "[start] patches applied (fingerprint %s, tree state %s)"
              % (want_fp[:12], state_fp[:12]))

    # ---- Artifact + gate checks ------------------------------------------
    va_dir = os.path.join(src_dir, "vllm-ascend")
    for rel in ("vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so",
                "vllm_ascend/libvllm_ascend_kernels.so",
                "../vllm/vllm/vllm-rs"):
        artifact = os.path.normpath(os.path.join(va_dir, rel))
        if not exists(artifact):
            raise ServerError(
                "FATAL: missing build artifact %s (must come from the image)"
                % artifact, exit_code=1)
    passthru_str = env.get("PASSTHRU_ENVS_STR", "")
    gates = []
    for match in re.finditer(r"VLLM_ASCEND_[A-Z0-9_]+=1", passthru_str):
        gates.append(match.group(0)[:-2])
    missing = []
    envs_py = os.path.join(va_dir, "vllm_ascend", "envs.py")
    envs_text = ""
    if exists(envs_py):
        envs_text = "\n".join(_read_lines(envs_py))
    for gate in gates:
        if ('"%s"' % gate) not in envs_text:
            missing.append(gate)
    if missing:
        raise ServerError(
            "FATAL: these gates were passed =1 but envs.py does not define "
            "them:%s (patch not applied or SRC_DIR points at an unpatched tree)"
            % "".join(" " + g for g in missing), exit_code=3)

    skip_opp = _get(env, "SKIP_OPP_BUILD", "0") == "1"

    # ---- 0011 SMLA OPP -----------------------------------------------------
    quant = env.get("VLLM_ASCEND_V41_LONG_KV_QUANT", "none")
    opp_override = env.get("VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH", "")
    # NOTE: plan.env keeps the caller's override only when present in raw;
    # the resolved container env lives in the spec.  Re-derive override
    # presence from the spec env so execute matches plan mounts exactly.
    spec_env = dict(plan.container_spec.env) if plan.container_spec else {}
    override_in_spec = "VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH" in spec_env
    if quant == "nope448_int8" and not override_in_spec:
        custom_dir = env.get("CUSTOM_OPP_DIR", "")
        want_fp = _dir_fingerprint(image_id, [
            os.path.join(va_dir, "csrc/attention/sparse_flash_mla_vllm")])
        fp_file = os.path.join(custom_dir, ".opp-fingerprint")
        have_fp = ""
        if os.path.isfile(fp_file):
            have_fp = "\n".join(_read_lines(fp_file)).strip()
        op_impl = os.path.join(custom_dir, "vendors/custom_transformer/op_impl")
        if have_fp != want_fp or not os.path.isdir(op_impl):
            if skip_opp:
                _emit_err(err, "[start] SKIP_OPP_BUILD=1: skipping 0011 "
                               "custom SMLA OPP build")
            else:
                _emit(out, "[start] building 0011 custom SMLA OPP -> %s "
                           "(first time ~2-3 min)" % custom_dir)
                os.makedirs(custom_dir, exist_ok=True)
                _docker_build_run(runner, [
                    "docker", "run", "--rm", "--privileged",
                    "--entrypoint", "bash",
                    "-e", "CMAKE_BUILD_PARALLEL_LEVEL=%s"
                    % _get(env, "OPP_BUILD_JOBS", "64"),
                    "-v", "%s:/src_csrc:ro" % os.path.join(va_dir, "csrc"),
                    "-v", "%s:/out:rw" % custom_dir,
                    image, "-lc", _SMLA_BUILD_SCRIPT,
                ], "0011 SMLA OPP build")
                with open(fp_file, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(want_fp + "\n")
        else:
            _emit(out, "[start] reusing compiled SMLA OPP: %s (%s)"
                  % (custom_dir, want_fp[:12]))
    _ = opp_override

    # ---- 0013 INT8 OPP + binding -------------------------------------------
    if env.get("INT8_LONG_KV", "0") == "1":
        int8_dir = env.get("CUSTOM_OPP_INT8_DIR", "")
        want_fp = _dir_fingerprint(
            image_id, [os.path.join(va_dir, rel) for rel in _INT8_OPP_DIRS])
        fp_file = os.path.join(int8_dir, ".opp-fingerprint")
        have_fp = ""
        if os.path.isfile(fp_file):
            have_fp = "\n".join(_read_lines(fp_file)).strip()
        op_impl = os.path.join(int8_dir, "vendors/custom_transformer/op_impl")
        if have_fp != want_fp or not os.path.isdir(op_impl):
            if skip_opp:
                _emit_err(err, "[start] SKIP_OPP_BUILD=1: skipping 0013/0015/0018 "
                               "custom OPP build")
            else:
                _emit(out, "[start] building 0013+0015+0018 custom OPP -> %s "
                           "(first time ~3-6 min)" % int8_dir)
                os.makedirs(int8_dir, exist_ok=True)
                _docker_build_run(runner, [
                    "docker", "run", "--rm", "--privileged",
                    "--entrypoint", "bash",
                    "-e", "CMAKE_BUILD_PARALLEL_LEVEL=%s"
                    % _get(env, "OPP_BUILD_JOBS", "64"),
                    "-v", "%s:/src_csrc:ro" % os.path.join(va_dir, "csrc"),
                    "-v", "%s:/out:rw" % int8_dir,
                    image, "-lc", _INT8_BUILD_SCRIPT,
                ], "0013 INT8 OPP build")
                with open(fp_file, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(want_fp + "\n")
        else:
            _emit(out, "[start] reusing compiled INT8 OPP: %s (%s)"
                  % (int8_dir, want_fp[:12]))

        binding_so = os.path.join(
            va_dir, "vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so")
        binding_files = [
            os.path.join(va_dir, "csrc/torch_binding.cpp"),
            os.path.join(va_dir, "csrc/torch_binding_meta.cpp"),
            os.path.join(va_dir, "csrc/attention/sparse_flash_mla_int8_kv/"
                                 "sparse_flash_mla_int8_kv_torch_adpt.h"),
        ]
        binding_data = "image=%s\n" % image_id
        for path in binding_files:
            binding_data += _file_md5_line(path, path) or "missing\n"
        want_binding = hashlib.sha256(binding_data.encode("utf-8")).hexdigest()
        binding_file = env.get("BINDING_FINGERPRINT_FILE", "")
        have_binding = ""
        if binding_file and os.path.isfile(binding_file):
            have_binding = "\n".join(_read_lines(binding_file)).strip()
        if not os.path.isfile(binding_so) or have_binding != want_binding:
            if _get(env, "SKIP_BINDING_BUILD", "0") == "1":
                _emit_err(err, "[start] SKIP_BINDING_BUILD=1: skipping "
                               "vllm_ascend_C binding rebuild")
            else:
                _emit(out, "[start] rebuilding vllm_ascend_C binding "
                           "(0013 torch_binding, first time ~3-10 min)")
                _docker_build_run(runner, [
                    "docker", "run", "--rm", "--privileged",
                    "--entrypoint", "bash",
                    "-e", "BINDING_BUILD_JOBS=%s"
                    % _get(env, "BINDING_BUILD_JOBS", "16"),
                    "-v", "%s:/src_va:rw" % va_dir,
                    image, "-lc", _BINDING_BUILD_SCRIPT,
                ], "vllm_ascend_C binding build")
                if binding_file:
                    parent = os.path.dirname(binding_file)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    with open(binding_file, "w", encoding="utf-8",
                              newline="\n") as fh:
                        fh.write(want_binding + "\n")
        else:
            _emit(out, "[start] reusing compiled vllm_ascend_C binding (%s)"
                  % want_binding[:12])

    # ---- A2 decode kernels ---------------------------------------------------
    if env.get("A2_ASCENDC_KERNELS", "1") == "1":
        kernels_src = os.path.join(repo_root, "kernels/a2_decode")
        want_hash = _dir_fingerprint(image_id, [kernels_src])
        kernels_out = env.get("A2_DECODE_KERNELS_DIR", "")
        hash_file = os.path.join(kernels_out, ".build-hash")
        have_hash = ""
        if os.path.isfile(hash_file):
            have_hash = "\n".join(_read_lines(hash_file)).strip()
        required = ["mhc_a2/mhc_a2.so", "ep8_a2/ep20_op.so", "qkv_a2/qkv910.so",
                    "w8a8_nz/lx_w8a8_nz.so", "rope_scatter_a2/lx_rope_scatter.so"]
        fresh = have_hash == want_hash and all(
            os.path.isfile(os.path.join(kernels_out, rel)) for rel in required)
        if not fresh:
            _emit(out, "[start] building A2 decode kernels -> %s "
                       "(first time ~2-5 min)" % kernels_out)
            os.makedirs(kernels_out, exist_ok=True)
            _docker_build_run(runner, [
                "docker", "run", "--rm", "--privileged",
                "--entrypoint", "bash",
                "-v", "%s:/src_a2_decode:ro" % kernels_src,
                "-v", "%s:/out:rw" % kernels_out,
                "-v", "%s:/vllm-workspace/vllm-ascend:ro" % va_dir,
                image, "-lc", "bash /src_a2_decode/build.sh /out",
            ], "A2 decode kernel build")
            with open(hash_file, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(want_hash + "\n")
        else:
            _emit(out, "[start] reusing compiled A2 decode kernels: %s (%s)"
                  % (kernels_out, want_hash[:12]))
    return 0


def _count_lines(text, needle):
    # type: (str, str) -> int
    return sum(1 for line in text.splitlines() if needle in line)


def _wait_for_ready(plan, runner, sleep_fn, out, err):
    # type: (ServerPlan, object, Callable[[float], None], object, object) -> int
    env = plan.env
    name = env.get("NAME", "dsv41")
    log_path = plan.log_path
    ready_timeout = env.get("READY_TIMEOUT", "2700")
    try:
        ready_timeout_int = int(ready_timeout)
    except ValueError:
        ready_timeout_int = 2700
    elapsed = 0
    grace = 120
    while True:
        try:
            result = _run(runner, ["docker", "ps", "-a", "--filter",
                                   "name=^%s$" % name,
                                   "--format", "{{.Status}}"])
            status = result.stdout.splitlines()[0].strip() if result.stdout else ""
        except Exception:
            status = ""
        if not status:
            if elapsed >= grace:
                _emit_err(err, "[start] FATAL: container %s not seen within "
                               "%ds; see %s" % (name, grace, log_path))
                return 3
            sleep_fn(5)
            elapsed += 5
            continue
        if not (status.startswith("Up")):
            _emit_err(err, "[start] FATAL: container exited (%s); see %s"
                      % (status, log_path))
            return 3
        log_text = "\n".join(_read_lines(log_path))
        if "Application startup complete" in log_text:
            break
        if elapsed >= ready_timeout_int:
            _emit_err(err, "[start] FATAL: timed out waiting for READY")
            return 1
        sleep_fn(10)
        elapsed += 10
        if elapsed % 60 == 0:
            _emit(out, "[start] %ds ..." % elapsed)
    _emit(out, "[start] READY after %ds" % elapsed)

    log_text = "\n".join(_read_lines(log_path))
    tp = env.get("TP", "8")
    try:
        tp_int = int(tp)
    except ValueError:
        tp_int = 8
    n_v2 = _count_lines(log_text, "npu model runner v2 is in developing")
    n_v1 = sum(1 for line in log_text.splitlines()
               if "runtime_mode=FULL" in line or "[dspark-graph-capture]" in line)
    graph_nums = sorted(set(
        int(m) for m in re.findall(
            r"Capturing CUDA graphs \(FULL\):\s+[0-9]+%[^|]*\|\s+([0-9]+)/[0-9]+",
            log_text)))
    n_tgt = ",".join(str(n) for n in graph_nums)
    mrv1 = plan.base_cfg.base_mrv1_supported if plan.base_cfg else ""
    if (mrv1 or "1") == "1":
        _emit(out, "[start] check: V2 worker marks %d/%s, target graphs %s"
              % (n_v2, tp, n_tgt or "<none>"))
        _emit(out, "[start]       V1-only marks should be 0: %d" % n_v1)
        kv_sizes = re.findall(r"NPU KV cache size: [0-9,]+ tokens", log_text)
        if kv_sizes:
            _emit(out, "[start] %s" % kv_sizes[-1])
        if n_v2 < 1:
            _emit_err(err, "[start] FATAL: no V2 worker mark in log; may "
                           "still be running V1")
            return 4
        if n_v2 < tp_int:
            _emit_err(err, "[start] WARNING: only %d V2 marks, expected %s"
                      % (n_v2, tp))
        if n_v1 != 0:
            _emit_err(err, "[start] WARNING: %d V1-only log lines" % n_v1)
    else:
        _emit(out, "[start] check: base has no MRV1 (V2 is the only runner); "
                   "target graphs %s" % (n_tgt or "<none>"))
        if n_v1 != 0:
            _emit_err(err, "[start] WARNING: %d V1-only log lines" % n_v1)

    if env.get("KV_OFFLOAD", "0") == "1":
        n_conn = _count_lines(
            log_text, "Creating v1 connector with name: AscendStoreConnector")
        n_reg = _count_lines(log_text, "register capacity")
        d_hit = _count_lines(log_text, "use_hybrid: True")
        _emit(out, "[start] check: AscendStore connectors %d/%s, rank "
                   "registrations %d" % (n_conn, tp, n_reg))
        if n_conn < tp_int:
            _emit_err(err, "[start] FATAL: only %d connectors, expected %s"
                      % (n_conn, tp))
            return 7
        if n_reg < tp_int:
            _emit_err(err, "[start] FATAL: only %d ranks registered in meta"
                      % n_reg)
            return 7
        if d_hit < tp_int:
            _emit_err(err, "[start] WARNING: only %d use_hybrid lines, "
                           "expected %s" % (d_hit, tp))

    # prompt_tokens_details smoke (warning only, as in shell).
    url = "http://127.0.0.1:%s/v1/chat/completions" % env.get("PORT", "8000")
    payload = json.dumps({
        "model": env.get("SERVED_NAME", ""),
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 4,
    })
    details = ""
    if runner is not None:
        try:
            curl = _run(runner, ["curl", "-s", "-X", "POST", url,
                                 "-H", "Content-Type: application/json",
                                 "-d", payload])
            details = curl.stdout
        except Exception:
            details = ""
    else:
        try:
            request = urllib.request.Request(
                url, data=payload.encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(request, timeout=10) as response:
                details = response.read().decode("utf-8", "replace")
        except Exception:
            details = ""
    if "prompt_tokens_details" in details:
        _emit(out, "[start] check: usage contains prompt_tokens_details")
    else:
        _emit_err(err, "[start] WARNING: usage has no prompt_tokens_details")
    return 0


def execute_server_plan(plan, dry_run=False, runner=None, sleep=None,
                        out=None, err=None, http_get=None,
                        command_exists=None, path_exists=None):
    # type: (ServerPlan, bool, object, Optional[Callable[[float], None]], object, object, object, Optional[Callable[[str], bool]], Optional[Callable[[str], bool]]) -> int
    """Execute a ServerPlan (see module docstring for the flow).

    ``runner=None`` selects real subprocess execution (background
    launch via ``Popen`` mirroring the shell's ``nohup ... &``); an
    injected runner receives every command synchronously.  Returns the
    shell-style exit code.
    """
    env = plan.env
    sleep_fn = sleep if sleep is not None else time.sleep
    for warning in plan.warnings:
        _emit_err(err, warning)

    if dry_run or _get(env, "DRY_RUN", "0") == "1":
        if plan.container_spec is not None:
            _emit(out, "DRY_RUN: " + format_shell_command(
                render_docker_run(plan.container_spec)))
        return 0

    try:
        if not plan.prepare_only:
            # ---- Same-name / foreign / port guards ---------------------
            name = env.get("NAME", "dsv41")
            try:
                same = _run(runner, ["docker", "ps", "-q", "-f",
                                     "name=^%s$" % name])
                same_running = bool(same.stdout.strip()) and same.returncode == 0
            except Exception:
                same_running = False
            replacing = False
            if same_running:
                if _get(env, "FORCE", "0") == "1":
                    _emit(out, "[start] FORCE=1 -> docker stop -t 30 %s" % name)
                    _run(runner, ["docker", "stop", "-t", "30", name])
                    replacing = True
                else:
                    _emit_err(err, "[start] container %s already running; "
                                   "restart with FORCE=1" % name)
                    return 1
            allow_foreign = env.get("ALLOW_FOREIGN", "deepseek-v4") \
                if "ALLOW_FOREIGN" in env else "deepseek-v4"
            allowed = allow_foreign.split()
            foreign = []
            try:
                ps = _run(runner, ["docker", "ps", "--format", "{{.Names}}"])
                names = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip()]
            except Exception:
                names = []
            for cand in names:
                if cand == name or cand in allowed:
                    continue
                try:
                    insp = _run(runner, ["docker", "inspect", "-f",
                                         "{{json .HostConfig.Devices}}", cand])
                    if "/dev/davinci0" in insp.stdout:
                        foreign.append(cand)
                except Exception:
                    continue
            if foreign:
                _emit_err(err, "FATAL: other containers hold the 8 NPUs:%s"
                          % "".join(" " + f for f in foreign))
                _emit_err(err, "       FORCE=1 only stops %s. Use "
                               "ALLOW_FOREIGN=... or PREPARE_ONLY=1" % name)
                return 2
            try:
                ss = _run(runner, ["ss", "-ltn"])
                port_busy = (":%s " % env.get("PORT", "8000")) in ss.stdout
            except Exception:
                port_busy = False
            if port_busy and not replacing:
                _emit_err(err, "FATAL: port %s already in use (and %s not "
                               "running)" % (env.get("PORT", "8000"), name))
                return 2

        # ---- Tree prepare/check ----------------------------------------
        rc = prepare_a2_tree(plan, runner=runner, dry_run=False, out=out,
                             err=err, command_exists=command_exists,
                             path_exists=path_exists)
        if rc != 0:
            return rc

        # ---- KV tree-fix gate + meta runtime ---------------------------
        if plan.kv_plan is not None and plan.kv_plan.enabled:
            tree_warning = verify_kv_tree_fix(
                os.path.join(env.get("SRC_DIR", ""), "vllm-ascend"), env)
            if tree_warning:
                _emit_err(err, tree_warning)
            kv_rc = ensure_kv_offload_runtime(
                plan.kv_plan, dry_run=False, runner=runner, sleep=sleep_fn,
                http_get=http_get)
            if kv_rc != 0:
                _emit_err(err, "[start] FATAL: KV offload meta runtime "
                               "failed (rc=%d)" % kv_rc)
                return kv_rc

        if plan.prepare_only:
            _emit(out, "[start] PREPARE_ONLY=1 complete: %s"
                  % env.get("SRC_DIR", ""))
            marker = os.path.join(env.get("SRC_DIR", ""), ".patches-applied")
            first_two = " ".join(_read_lines(marker)[:2])
            _emit(out, "[start]   .patches-applied (first two lines): %s"
                  % first_two)
            _emit(out, "[start]   image: %s (%s)"
                  % (env.get("IMAGE", ""), _image_identity(env.get("IMAGE", ""), runner)))
            _emit(out, "[start]   features: vllm_1214_patch=%s ec_patch=%s "
                       "mm_encoder_parallel=%s mm_mode=%s"
                  % (env.get("VLLM_1214_PATCH", ""), env.get("EC_PATCH", ""),
                     env.get("MM_ENCODER_PARALLEL", ""),
                     env.get("MM_ENCODER_TP_MODE", "")))
            _emit(out, "[start]   series fingerprint + image Id verified; "
                       "gates defined; PGO dest %s"
                  % (env.get("PGO_DEST_EFF", "") or "<disabled>"))
            _emit(out, "[start]   container not started. To serve: drop "
                       "PREPARE_ONLY (stops/claims 8 NPUs first)")
            return 0

        # ---- Log header + launch ---------------------------------------
        log_dir = env.get("LOG_DIR", "")
        for sub in ("logs/ascend_plog", "logs/ascend_npulog", "run",
                    "cache/vllm_cache", "cache/kernel_meta", "cache/triton",
                    "cache/numba", "cache/static_kernel_compile_outputs",
                    "cache/static_kernel_install_cache"):
            os.makedirs(os.path.join(log_dir, sub), exist_ok=True)
        os.makedirs(env.get("PYCACHE_DIR", os.path.join(log_dir, "run/pycache")),
                    exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = os.path.join(log_dir, "logs", "server-%s.log" % stamp)
        # Point WAIT checks at the file we are about to write.
        launch_plan = plan
        try:
            object.__setattr__(launch_plan, "log_path", log_path)
        except Exception:
            launch_plan = plan
        kv_line = ("kv_offload=1 %sGB/rank %s meta=%s"
                   % (env.get("KV_DRAM_GB", ""), env.get("KV_PROTOCOL", ""),
                      env.get("KV_META_NAME", ""))) \
            if env.get("KV_OFFLOAD", "0") == "1" else "kv_offload=0"
        header = "\n".join([
            "==============================================================",
            "[start] %s host=%s image=%s model=%s"
            % (datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z"),
               _short_hostname(), env.get("IMAGE", ""), env.get("MODEL", "")),
            "[start] bat=%s maxlen=%s max_seqs=%s util=%s spec=%s block=%s "
            "renderer_workers=%s"
            % (env.get("BAT", ""), env.get("MAXLEN", ""), env.get("MAX_SEQS", ""),
               env.get("GPU_UTIL", ""), env.get("SPEC_TOKENS", ""),
               env.get("BLOCK", ""), env.get("RENDERER_NUM_WORKERS", "")),
            "[start] features= vllm_1214_patch=%s ec_patch=%s "
            "mm_encoder_parallel=%s mm_mode=%s ec_cache=%s ec_compute=%s"
            % (env.get("VLLM_1214_PATCH", ""), env.get("EC_PATCH", ""),
               env.get("MM_ENCODER_PARALLEL", ""), env.get("MM_ENCODER_TP_MODE", ""),
               env.get("ENCODER_CACHE_TOKENS", ""),
               env.get("ENCODER_COMPUTE_TOKENS", "")),
            "[start] src=%s" % env.get("SRC_DIR", ""),
            "[start] %s" % kv_line,
            "",
        ])
        with open(log_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(header)

        if replacing:
            docker_rm_force(env.get("NAME", "dsv41"), runner=runner)

        _emit(out, "[start] starting server (8-NPU graph capture, "
                   "measured ~9-11 min to READY)")
        _emit(out, "[start] log=%s" % log_path)
        _emit(out, "[start] tail: tail -f %s" % log_path)
        if plan.container_spec is None:
            return 0
        argv = render_docker_run(plan.container_spec)
        pid_value = 0
        if runner is None:
            with open(log_path, "a", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    argv, stdout=log_fh, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True)
            pid_value = proc.pid
        else:
            started = docker_run(plan.container_spec, runner=runner)
            if started.returncode != 0:
                _emit_err(err, "[start] FATAL: docker run failed (rc=%d)"
                          % started.returncode)
                return started.returncode
            pid_value = int(getattr(started, "returncode", 0) or 0)
        pid_file = os.path.join(log_dir, "server.pid")
        with open(pid_file, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("%d\n" % pid_value)

        if _get(env, "WAIT", "0") == "1":
            return _wait_for_ready(launch_plan, runner, sleep_fn, out, err)
        return 0
    except ServerError as exc:
        _emit_err(err, str(exc))
        return exc.exit_code
    except KvOffloadError as exc:
        _emit_err(err, str(exc))
        return exc.exit_code


def _real_runner(argv):
    # type: (List[str]) -> object
    return run_command(list(argv))


def main(argv, env=None, repo_root=None):
    # type: (Sequence[str], Optional[Mapping[str, str]], Optional[str]) -> int
    """CLI entry point: ``python3 -m launcher server [extra vllm args...]``."""
    caller_env = dict(os.environ) if env is None else dict(env)
    root = repo_root
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dry = _get(caller_env, "DRY_RUN", "0") == "1"
    probe_runner = None if dry else _real_runner
    try:
        plan = build_server_plan(root, caller_env, list(argv),
                                 runner=probe_runner, dry_run=dry)
    except ServerError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    except KvOffloadError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    return execute_server_plan(plan, dry_run=dry, runner=None if not dry else probe_runner)


__all__ = [
    "ServerError",
    "ServerPlan",
    "build_server_plan",
    "execute_server_plan",
    "main",
    "prepare_a2_tree",
    "series_fingerprint",
    "series_list",
    "tree_state_fingerprint",
]
