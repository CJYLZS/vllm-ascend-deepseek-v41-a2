"""Unified patched-tree preparation for A2 and A3 (Phase C).

Migrates ``scripts/prepare-a3-tree.sh`` and unifies it with the A2 tree
logic in ``launcher/server.py``:

* :func:`parse_series_file` splits a series file into vllm-ascend vs
  vllm patch entries.  The real ``series.conf`` (A2, 20 entries) and
  ``series.a3.conf`` (A3, 22 entries) list only ``patches/`` files for
  vllm-ascend; vllm-side patches are repo-root files
  (``vllm.patch``, optional ``vllm-fast-greedy-argmax.patch`` and the
  ttft patch) added by the plan builders, exactly as the shell did.
  Entries may optionally be prefixed ``vllm-ascend/…``, ``vllm/…``,
  ``vllm-ascend:…`` or ``vllm:…`` to target the other tree.
* :func:`build_a3_prepare_plan` is pure (base.conf + series parsing).
* :func:`execute_a3_prepare` mirrors the shell step-for-step: shallow
  SRC_DIR guard, image-id warning, series fingerprint + cache hit,
  rm old trees, docker-tar extraction, ``git apply`` in series order,
  vllm patches, ``.patches-applied`` marker, optional A3 kernel build.
  Under ``DRY_RUN`` it prints the planned commands and makes zero
  runner calls and zero filesystem mutations.
* :func:`prepare_tree` dispatches ``"a3"`` to the above and ``"a2"``
  cleanly to ``server.build_server_plan(PREPARE_ONLY=1)`` +
  ``server.execute_server_plan`` (which delegates to
  ``server.prepare_a2_tree``), so both targets share one entry point.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .core.base_config import load_base_config
from .core.docker_spec import format_shell_command
from .core.runtime import run_command

_TAR_EXCLUDES = (
    "--exclude=vllm-ascend/csrc/build",
    "--exclude=vllm-ascend/csrc/build_cache",
    "--exclude=vllm-ascend/csrc/build_out",
    "--exclude=vllm-ascend/csrc/output",
    "--exclude=vllm/rust/target",
)

_SHALLOW_DIRS = ("/", "/tmp", "/var", "/home", "/root", "/opt", "/data", "/mnt")

_A3_KERNELS = "mhc_a3,moe_w4a8_a3,ep20,ep8_a3,hop8_a3,qb8,w8a8_nz,rope_scatter"
_KERNEL_LINE = (
    "[a3-tree] Building all 8 A3 Decode AscendC kernels "
    "(mhc_a3, moe_w4a8_a3, ep20, ep8_a3, hop8_a3, qb8, w8a8_nz, "
    "rope_scatter) -> %s"
)

USAGE_TEXT = """Unified patched-tree preparation.
Usage:
  python3 -m launcher prepare [a2|a3] [--force] [--dry-run] [--build-kernels]
  python3 -m launcher prepare --target=a3 ...
Target defaults to a3 (env TARGET / SOC_ID / SERIES_FILE can select a2).
Env knobs mirror the shell scripts: IMAGE, SRC_DIR, SERIES_FILE,
VLLM_TTFT_CPU_OPT_PATCH, FORCE, DRY_RUN, BUILD_KERNELS, A3_KERNELS_DIR."""


class PrepareError(ValueError):
    """Prepare validation/runtime failure carrying the shell exit code."""

    def __init__(self, message, exit_code=2):
        # type: (str, int) -> None
        super(PrepareError, self).__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class PreparePlan(object):
    """Resolved tree-preparation plan (pure data)."""

    target: str
    image: str
    src_dir: str
    series_file: str
    vllm_ascend_patches: Tuple[str, ...] = ()
    vllm_patches: Tuple[str, ...] = ()
    build_kernels: bool = False
    kernels_dir: str = ""
    force: bool = False
    dry_run: bool = False
    repo_root: str = ""


def _get(env, key, default):
    # type: (Mapping[str, str], str, str) -> str
    value = env.get(key, "")
    return value if value else default


def _read_lines(path):
    # type: (str) -> List[str]
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read().splitlines()


def parse_series_file(series_path):
    # type: (str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]
    """Parse a series file into ``(vllm_ascend_patches, vllm_patches)``.

    Comment stripping matches the shell ``sed 's/#.*//'`` rule (inline
    ``#`` starts a comment, trailing whitespace incl. CRLF trimmed,
    blank lines dropped).  Unprefixed entries are vllm-ascend patches
    under ``patches/``; ``vllm/`` / ``vllm:`` prefixed entries (unused
    by the real series files) land in the vllm tuple.
    """
    if not os.path.isfile(series_path):
        raise PrepareError(
            "FATAL: series file does not exist: %s" % series_path, exit_code=1)
    va = []  # type: List[str]
    vllm = []  # type: List[str]
    for raw_line in _read_lines(series_path):
        entry = raw_line.split("#", 1)[0].rstrip()
        entry = entry.strip()
        if not entry:
            continue
        if entry.startswith("vllm-ascend/"):
            va.append(entry[len("vllm-ascend/"):])
        elif entry.startswith("vllm/"):
            vllm.append(entry[len("vllm/"):])
        elif entry.startswith("vllm-ascend:"):
            va.append(entry[len("vllm-ascend:"):])
        elif entry.startswith("vllm:"):
            vllm.append(entry[len("vllm:"):])
        else:
            va.append(entry)
    return (tuple(va), tuple(vllm))


def _md5_hex(data):
    # type: (bytes) -> str
    return hashlib.md5(data).hexdigest()


def _file_md5_line(path, display):
    # type: (str, str) -> Optional[str]
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as fh:
        return "%s  %s\n" % (_md5_hex(fh.read()), display)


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


def _validate_01(env, key, default):
    # type: (Mapping[str, str], str, str) -> str
    value = _get(env, key, default)
    if value not in ("0", "1"):
        raise PrepareError(
            "FATAL: %s=%s (expected 0/1)" % (key, value), exit_code=2)
    return value


def build_a3_prepare_plan(repo_root, env):
    # type: (str, Mapping[str, str]) -> PreparePlan
    """Build the A3 prepare plan (mirrors prepare-a3-tree.sh defaults)."""
    base_cfg = load_base_config(repo_root)
    image = _get(env, "IMAGE", base_cfg.base_image)
    if not image:
        raise PrepareError(
            "FATAL: IMAGE must be set (IMAGE=<image>) or BASE_IMAGE in base.conf",
            exit_code=2)
    tree_dir = base_cfg.base_tree_dir or "tree-v0350"
    src_dir = _get(env, "SRC_DIR", os.path.join(repo_root, tree_dir + "-a3"))
    series_file = _get(env, "SERIES_FILE", os.path.join(repo_root, "series.a3.conf"))
    ttft = _validate_01(env, "VLLM_TTFT_CPU_OPT_PATCH", "1")
    force_raw = _validate_01(env, "FORCE", "0")
    va_patches, series_vllm = parse_series_file(series_file)

    vllm_patches = list(series_vllm)  # type: List[str]
    for name in ("vllm.patch", "vllm-fast-greedy-argmax.patch"):
        if name == "vllm.patch" or os.path.isfile(os.path.join(repo_root, name)):
            if name not in vllm_patches:
                vllm_patches.append(name)
    if ttft == "1" and "vllm-ttft-cpu-opt.patch" not in vllm_patches:
        vllm_patches.append("vllm-ttft-cpu-opt.patch")

    kernels_dir = _get(env, "A3_KERNELS_DIR",
                       os.path.join(src_dir, "a3_decode_kernels"))
    return PreparePlan(
        target="a3",
        image=image,
        src_dir=src_dir,
        series_file=series_file,
        vllm_ascend_patches=va_patches,
        vllm_patches=tuple(vllm_patches),
        build_kernels=_get(env, "BUILD_KERNELS", "0") == "1",
        kernels_dir=kernels_dir,
        force=force_raw == "1",
        dry_run=_get(env, "DRY_RUN", "0") == "1",
        repo_root=repo_root,
    )


def build_a2_prepare_plan(repo_root, env):
    # type: (str, Mapping[str, str]) -> PreparePlan
    """Describe the A2 prepare plan (execution delegates to server.py).

    The A2 patch list is ``series.conf`` plus the optional 1001 append
    (``MM_ENCODER_PARALLEL=1``), mirroring ``server.series_list``; the
    vllm side is ``vllm.patch`` plus the ttft patch when enabled.
    """
    base_cfg = load_base_config(repo_root)
    image = _get(env, "IMAGE", base_cfg.base_image)
    src_dir = _get(env, "SRC_DIR", base_cfg.base_tree or os.path.join(repo_root, "tree"))
    series_file = _get(env, "SERIES_FILE", os.path.join(repo_root, "series.conf"))
    va_patches, series_vllm = parse_series_file(series_file)
    va_list = list(va_patches)
    if _get(env, "MM_ENCODER_PARALLEL", "1") == "1":
        va_list.append("1001-mm-encoder-data-parallel.patch")
    vllm_list = list(series_vllm)
    if "vllm.patch" not in vllm_list:
        vllm_list.append("vllm.patch")
    if _get(env, "VLLM_TTFT_CPU_OPT_PATCH", "1") == "1":
        vllm_list.append("vllm-ttft-cpu-opt.patch")
    return PreparePlan(
        target="a2",
        image=image,
        src_dir=src_dir,
        series_file=series_file,
        vllm_ascend_patches=tuple(va_list),
        vllm_patches=tuple(vllm_list),
        build_kernels=False,
        kernels_dir="",
        force=_get(env, "FORCE", "0") == "1",
        dry_run=_get(env, "DRY_RUN", "0") == "1",
        repo_root=repo_root,
    )


def _a3_fingerprint(plan, image, runner):
    # type: (PreparePlan, str, object) -> str
    repo_root = plan.repo_root
    chunks = ["target=a3\n", "image=%s\n" % image]
    ttft = "1" if "vllm-ttft-cpu-opt.patch" in plan.vllm_patches else "0"
    chunks.append("ttft_cpu_opt=%s\n" % ttft)
    # The shell fingerprint lists every series entry, then hashes each
    # patches/ file; repo vllm patches are hashed individually below.
    for name in plan.vllm_ascend_patches:
        chunks.append("%s\n" % name)
    for name in plan.vllm_ascend_patches:
        line = _file_md5_line(os.path.join(repo_root, "patches", name),
                              "patches/%s" % name)
        chunks.append(line if line is not None else "MISSING %s\n" % name)
    vllm_line = _file_md5_line(os.path.join(repo_root, "vllm.patch"), "vllm.patch")
    if vllm_line is not None:
        chunks.append(vllm_line)
    greedy_line = _file_md5_line(
        os.path.join(repo_root, "vllm-fast-greedy-argmax.patch"),
        "vllm-fast-greedy-argmax.patch")
    if greedy_line is not None:
        chunks.append(greedy_line)
    if ttft == "1":
        ttft_line = _file_md5_line(
            os.path.join(repo_root, "vllm-ttft-cpu-opt.patch"),
            "vllm-ttft-cpu-opt.patch")
        if ttft_line is not None:
            chunks.append(ttft_line)
    return _md5_hex("".join(chunks).encode("utf-8"))


def _tar_argv(image):
    # type: (str) -> List[str]
    return (["docker", "run", "--rm", "--entrypoint", "tar", image,
             "-C", "/vllm-workspace", "-cf", "-"]
            + list(_TAR_EXCLUDES) + ["vllm-ascend", "vllm"])


def _kernel_build_argv(plan):
    # type: (PreparePlan) -> List[str]
    return [
        "docker", "run", "--rm", "--net=host",
        "-v", "%s:/vllm-workspace/vllm-ascend:ro"
        % os.path.join(plan.src_dir, "vllm-ascend"),
        "-v", "%s:/workspace/kernels_src:ro"
        % os.path.join(plan.repo_root, "kernels/a2_decode"),
        "-v", "%s:/workspace/kernels_out:rw" % plan.kernels_dir,
        "-e", "A2_ONLY=%s" % _A3_KERNELS,
        plan.image, "bash", "/workspace/kernels_src/build.sh",
        "/workspace/kernels_out",
    ]


def _apply_patch(runner, git_ok, repo_dir, patch_file, label):
    # type: (object, bool, str, str, str) -> None
    if git_ok:
        result = _run(runner, ["git", "-C", repo_dir, "apply", patch_file])
        if result.returncode != 0:
            raise PrepareError(
                "FATAL: git apply failed %s" % label, exit_code=1)
    elif runner is None:
        # patch(1) fallback: feed CRLF-normalized patch bytes (git apply
        # itself tolerates CRLF; the fallback strips CR before LF).
        with open(patch_file, "rb") as fh:
            data = fh.read().replace(b"\r\n", b"\n")
        proc = subprocess.run(
            ["patch", "-p1", "-d", repo_dir], input=data,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise PrepareError("FATAL: patch failed %s" % label, exit_code=1)
    else:
        result = _run(runner, ["patch", "-p1", "-d", repo_dir])
        if result.returncode != 0:
            raise PrepareError("FATAL: patch failed %s" % label, exit_code=1)


def _resolve_patch_file(repo_root, name):
    # type: (str, str) -> Optional[str]
    for candidate in (os.path.join(repo_root, name),
                      os.path.join(repo_root, "patches", name)):
        if os.path.isfile(candidate):
            return candidate
    return None


def _check_src_dir(src_dir):
    # type: (str) -> None
    normalized = src_dir.replace("\\", "/").rstrip("/")
    if normalized in _SHALLOW_DIRS or normalized.startswith("/mnt/"):
        raise PrepareError(
            "FATAL: refusing to rebuild a tree under %s; "
            "specify a more specific subdirectory" % src_dir, exit_code=2)
    if not os.path.isabs(src_dir):
        raise PrepareError(
            "FATAL: SRC_DIR=%s must be an absolute path" % src_dir, exit_code=2)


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


def execute_a3_prepare(plan, runner=None, path_exists=None, out=None,
                       err=None, command_exists=None):
    # type: (PreparePlan, object, Optional[Callable[[str], bool]], object, object, Optional[Callable[[str], bool]]) -> int
    """Execute an A3 PreparePlan (shell exit codes; see module docstring)."""
    try:
        _check_src_dir(plan.src_dir)
        exists = path_exists if path_exists is not None else os.path.isfile
        if not exists(plan.series_file):
            raise PrepareError(
                "FATAL: series file does not exist: %s" % plan.series_file,
                exit_code=1)
        repo_root = plan.repo_root
        src_dir = plan.src_dir

        if plan.dry_run:
            _emit(out, "[a3-tree] DRY_RUN=1: planned actions (no changes):")
            _emit(out, "[a3-tree]   check fingerprint cache in %s "
                       "(FORCE=%s)" % (src_dir, "1" if plan.force else "0"))
            _emit(out, "DRY_RUN: " + format_shell_command(_tar_argv(plan.image))
                  + " | tar -xf - -C %s" % src_dir)
            for name in plan.vllm_ascend_patches:
                _emit(out, "[a3-tree]   would git apply patches/%s -> %s/vllm-ascend"
                      % (name, src_dir))
            for name in plan.vllm_patches:
                _emit(out, "[a3-tree]   would git apply %s -> %s/vllm"
                      % (name, src_dir))
            _emit(out, "[a3-tree]   would write %s/.patches-applied"
                  % src_dir)
            if plan.build_kernels:
                _emit(out, _KERNEL_LINE % plan.kernels_dir)
                _emit(out, "DRY_RUN: " + format_shell_command(
                    _kernel_build_argv(plan)))
            return 0

        # Image-id mismatch warning (mirrors the shell probe).
        base_cfg = load_base_config(repo_root)
        if base_cfg.base_image_id and plan.image == base_cfg.base_image:
            try:
                probe = _run(runner, ["docker", "image", "inspect", plan.image,
                                      "--format", "{{.Id}}"])
                actual = probe.stdout.strip()
            except Exception:
                actual = ""
            if actual and actual != base_cfg.base_image_id:
                _emit_err(err, "[a3-tree] WARNING: actual Id of %s differs "
                               "from base.conf (%s != %s)"
                          % (plan.image, actual, base_cfg.base_image_id))

        image_id = _image_identity(plan.image, runner)
        want_fp = _a3_fingerprint(plan, image_id, runner)
        fp_file = os.path.join(src_dir, ".patches-applied")
        have_fp = ""
        if os.path.isfile(fp_file):
            lines = _read_lines(fp_file)
            have_fp = lines[0] if lines else ""
        dir_exists = os.path.isdir
        if path_exists is not None:
            dir_exists = lambda p: bool(path_exists(p))
        if (not plan.force and have_fp and have_fp == want_fp
                and dir_exists(os.path.join(src_dir, "vllm-ascend"))
                and dir_exists(os.path.join(src_dir, "vllm"))):
            _emit(out, "[a3-tree] fingerprint cache hit (%s), skipping "
                       "rebuild: %s" % (want_fp[:12], src_dir))
            _emit(out, "[a3-tree]   force a rebuild with: FORCE=1 "
                       "SRC_DIR=%s bash scripts/prepare-a3-tree.sh" % src_dir)
            return 0

        _emit(out, "[a3-tree] building A3 source tree -> %s (image: %s)"
              % (src_dir, plan.image))
        for sub in ("vllm-ascend", "vllm"):
            target = os.path.join(src_dir, sub)
            prefix = src_dir.rstrip(os.sep) + os.sep
            if not (target + os.sep).startswith(prefix):
                raise PrepareError(
                    "FATAL: refusing to delete %s (outside SRC_DIR)" % target,
                    exit_code=2)
            if os.path.exists(target):
                _emit(out, "[a3-tree]   clearing old %s" % sub)
                if os.path.isdir(target) and not os.path.islink(target):
                    shutil.rmtree(target)
                else:
                    os.remove(target)
        os.makedirs(os.path.join(src_dir, "vllm-ascend"), exist_ok=True)
        os.makedirs(os.path.join(src_dir, "vllm"), exist_ok=True)

        tar_argv = _tar_argv(plan.image)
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
            _ = tar_out
            if docker_proc.returncode != 0 or tar_proc.returncode != 0:
                raise PrepareError(
                    "FATAL: extracting stock tree from %s failed (%s%s)"
                    % (plan.image, docker_err.decode("utf-8", "replace"),
                       tar_err.decode("utf-8", "replace")), exit_code=1)
        else:
            extracted = _run(runner, tar_argv)
            if extracted.returncode != 0:
                raise PrepareError(
                    "FATAL: extracting stock tree from %s failed" % plan.image,
                    exit_code=1)
            untarred = _run(runner, ["tar", "-xf", "-", "-C", src_dir])
            if untarred.returncode != 0:
                raise PrepareError(
                    "FATAL: untarring stock tree into %s failed" % src_dir,
                    exit_code=1)

        git_ok = command_exists("git") if command_exists is not None else (
            shutil.which("git") is not None)
        va_tree = os.path.join(src_dir, "vllm-ascend")
        va_count = 0
        for name in plan.vllm_ascend_patches:
            patch_path = _resolve_patch_file(repo_root, name)
            if patch_path is None:
                raise PrepareError(
                    "FATAL: patch does not exist: %s"
                    % os.path.join(repo_root, "patches", name), exit_code=1)
            _apply_patch(runner, git_ok, va_tree, patch_path, name)
            _emit(out, "[a3-tree]   applied %s" % name)
            va_count += 1

        vllm_tree = os.path.join(src_dir, "vllm")
        vllm_count = 0
        for name in plan.vllm_patches:
            patch_path = _resolve_patch_file(repo_root, name)
            if patch_path is None:
                raise PrepareError(
                    "FATAL: missing patch %s" % os.path.join(repo_root, name),
                    exit_code=1)
            _apply_patch(runner, git_ok, vllm_tree, patch_path, name)
            _emit(out, "[a3-tree]   applied %s" % name)
            vllm_count += 1

        with open(fp_file, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("%s\ntarget=a3\n%s\n" % (want_fp, image_id))
        _emit(out, "[a3-tree] done: vllm-ascend=%d patches, vllm=%d patches "
                   "(fingerprint %s)"
              % (va_count, vllm_count, want_fp[:12]))
        _emit(out, "[a3-tree] mount on container start:")
        _emit(out, "  -v %s:/vllm-workspace/vllm-ascend:ro \\"
              % os.path.join(src_dir, "vllm-ascend"))
        _emit(out, "  -v %s:/vllm-workspace/vllm:ro"
              % os.path.join(src_dir, "vllm"))
        _emit(out, "[a3-tree] see docs/a3-pd-1p1d-ep16.md / "
                   "docs/a3-pd-1p2d-ep8.md")

        if plan.build_kernels:
            _emit(out, _KERNEL_LINE % plan.kernels_dir)
            if plan.kernels_dir:
                os.makedirs(plan.kernels_dir, exist_ok=True)
            built = _run(runner, _kernel_build_argv(plan))
            if built.returncode != 0:
                return built.returncode
        return 0
    except PrepareError as exc:
        _emit_err(err, str(exc))
        return exc.exit_code


def prepare_tree(target, repo_root, env, runner=None, dry_run=False,
                 out=None, err=None, command_exists=None, path_exists=None):
    # type: (str, str, Mapping[str, str], object, bool, object, object, Optional[Callable[[str], bool]], Optional[Callable[[str], bool]]) -> int
    """Unified prepare entry point for both targets (see module docstring)."""
    normalized = (target or "").strip().lower()
    eff = dict(env)
    if dry_run:
        eff["DRY_RUN"] = "1"
    dry = dry_run or _get(eff, "DRY_RUN", "0") == "1"
    try:
        if normalized == "a3":
            plan = build_a3_prepare_plan(repo_root, eff)
            if dry_run:
                plan = PreparePlan(
                    target=plan.target, image=plan.image, src_dir=plan.src_dir,
                    series_file=plan.series_file,
                    vllm_ascend_patches=plan.vllm_ascend_patches,
                    vllm_patches=plan.vllm_patches,
                    build_kernels=plan.build_kernels,
                    kernels_dir=plan.kernels_dir, force=plan.force,
                    dry_run=True, repo_root=plan.repo_root)
            return execute_a3_prepare(
                plan, runner=runner, path_exists=path_exists, out=out, err=err,
                command_exists=command_exists)
        if normalized == "a2":
            from . import server as server_mod
            a2_env = dict(eff)
            a2_env["PREPARE_ONLY"] = "1"
            if _get(a2_env, "FORCE", "0") == "1":
                a2_env["SKIP_PREPARE"] = "0"
            server_plan = server_mod.build_server_plan(
                repo_root, a2_env, (),
                runner=None if dry else runner,
                path_exists=path_exists, command_exists=command_exists,
                dry_run=dry)
            if dry:
                _emit(out, "[prepare] a2 DRY_RUN=1: would run the "
                           "PREPARE_ONLY server plan (tree prepare/check only)")
            return server_mod.execute_server_plan(
                server_plan, dry_run=dry, runner=runner, out=out, err=err,
                command_exists=command_exists, path_exists=path_exists)
        _emit_err(err, "FATAL: unknown prepare target %r (expected a2|a3)"
                  % target)
        return 2
    except PrepareError as exc:
        _emit_err(err, str(exc))
        return exc.exit_code
    except Exception as exc:  # server-side validation errors carry codes
        code = getattr(exc, "exit_code", None)
        if isinstance(code, int):
            _emit_err(err, str(exc))
            return code
        raise


def _detect_target(argv, env):
    # type: (List[str], Mapping[str, str]) -> Tuple[str, List[str], Dict[str, str]]
    """Parse CLI tokens; returns (target, leftover_flags, env_overrides)."""
    target = ""
    overrides = {}  # type: Dict[str, str]
    rest = []  # type: List[str]
    tokens = list(argv)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("a2", "a3") and not target:
            target = tok
            i += 1
            continue
        if tok == "--target" and i + 1 < len(tokens):
            target = tokens[i + 1]
            i += 2
            continue
        if tok.startswith("--target="):
            target = tok[len("--target="):]
            i += 1
            continue
        if tok == "--force":
            overrides["FORCE"] = "1"
            i += 1
            continue
        if tok in ("--dry-run", "--dry_run"):
            overrides["DRY_RUN"] = "1"
            i += 1
            continue
        if tok == "--build-kernels":
            overrides["BUILD_KERNELS"] = "1"
            i += 1
            continue
        if tok in ("-h", "--help"):
            rest.append(tok)
            i += 1
            continue
        rest.append(tok)
        i += 1
    if rest and rest[0] in ("-h", "--help"):
        return ("help", [], overrides)
    if rest:
        raise PrepareError(
            "FATAL: unknown prepare argument(s): %s" % " ".join(rest),
            exit_code=2)
    if not target:
        target = _get(env, "TARGET", "")
    if not target:
        soc_id = _get(env, "SOC_ID", "")
        if soc_id:
            try:
                from .core.soc import lookup_soc_profile
                target = lookup_soc_profile(soc_id).arch_family
            except Exception:
                target = ""
    if not target:
        series = _get(env, "SERIES_FILE", "")
        if "a3" in os.path.basename(series):
            target = "a3"
        elif series:
            target = "a2"
        else:
            target = "a3"
    target = target.lower()
    if target not in ("a2", "a3"):
        # arch_family values from soc profiles map onto targets.
        if target in ("910b", "a2"):
            target = "a2"
        elif target in ("910c", "a3"):
            target = "a3"
        else:
            raise PrepareError(
                "FATAL: unknown prepare target %r (expected a2|a3)" % target,
                exit_code=2)
    return (target, [], overrides)


def main(argv, env=None, repo_root=None):
    # type: (Sequence[str], Optional[Mapping[str, str]], Optional[str]) -> int
    """CLI entry point: ``python3 -m launcher prepare [a2|a3] [flags...]``."""
    caller_env = dict(os.environ) if env is None else dict(env)
    root = repo_root
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        target, _rest, overrides = _detect_target(list(argv), caller_env)
        if target == "help":
            print(USAGE_TEXT)
            return 0
    except PrepareError as exc:
        print(str(exc), file=sys.stderr)
        print(USAGE_TEXT, file=sys.stderr)
        return exc.exit_code
    eff = dict(caller_env)
    eff.update(overrides)
    dry = _get(eff, "DRY_RUN", "0") == "1"
    return prepare_tree(target, root, eff, runner=None, dry_run=dry)


__all__ = [
    "PrepareError",
    "PreparePlan",
    "USAGE_TEXT",
    "build_a2_prepare_plan",
    "build_a3_prepare_plan",
    "execute_a3_prepare",
    "main",
    "parse_series_file",
    "prepare_tree",
]
