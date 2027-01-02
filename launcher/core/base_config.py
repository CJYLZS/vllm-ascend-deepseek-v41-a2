"""Python port of base.sh: base.conf allowlist parsing + image probes.

Pure stdlib, Python 3.7+.  The conf parser is line-by-line and never
executes shell (matching base.sh): single/double-quoted values preserve
inline ``#`` verbatim, unquoted values strip trailing ``<ws>#...``
comments, unknown keys are silently ignored, and a missing ``base.conf``
yields empty fields instead of raising.  Docker probes go through
``core.runtime.run_command`` with an injectable runner.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .runtime import run_command

# Allowlist: base.conf key -> BaseConfig field (same keys as base.sh).
ALLOWLIST = {
    "BASE_IMAGE": "base_image",
    "BASE_IMAGE_ID": "base_image_id",
    "BASE_UPSTREAM_COMMIT": "base_upstream_commit",
    "BASE_VLLM_COMMIT": "base_vllm_commit",
    "BASE_CANN": "base_cann",
    "BASE_PYTHON_VER": "base_python_ver",
    "BASE_TRITON_ASCEND": "base_triton_ascend",
    "BASE_TREE_DIR": "base_tree_dir",
    "BASE_PGO_SO_REL": "base_pgo_so_rel",
    "BASE_PGO_DEST_HINT": "base_pgo_dest_hint",
    "BASE_PGO_ARTIFACT_PYVER": "base_pgo_artifact_pyver",
    "BASE_MRV1_SUPPORTED": "base_mrv1_supported",
    "BASE_O_PROJ_2D_GATE": "base_o_proj_2d_gate",
}

_DEFAULT_PY_VER = "3.12.13"
_UNQUOTED_COMMENT_RE = re.compile(r"[ \t]#")

_PGO_PROBE_SCRIPT = (
    "import os, sysconfig\n"
    'd = sysconfig.get_config_var("LIBDIR")\n'
    'n = sysconfig.get_config_var("INSTSONAME") or '
    '("libpython%s.so.1.0" % sysconfig.get_config_var("VERSION"))\n'
    'print(os.path.join(d, n) if d and n else "")'
)

_JEMALLOC_PROBE_SCRIPT = (
    "for f in /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 "
    "/usr/lib/aarch64-linux-gnu/libjemalloc.so "
    "/usr/lib64/libjemalloc.so.2 "
    "/usr/local/Ascend/cann-*/aarch64-linux/lib64/libjemalloc.so; do "
    '[ -f "$f" ] && { printf "%s" "$f"; break; }; done'
)


@dataclass(frozen=True)
class BaseConfig(object):
    """Parsed base.conf identity plus derived paths ("" when absent)."""

    base_image: str = ""
    base_image_id: str = ""
    base_upstream_commit: str = ""
    base_vllm_commit: str = ""
    base_cann: str = ""
    base_python_ver: str = ""
    base_triton_ascend: str = ""
    base_tree_dir: str = ""
    base_pgo_so_rel: str = ""
    base_pgo_dest_hint: str = ""
    base_pgo_artifact_pyver: str = ""
    base_mrv1_supported: str = ""
    base_o_proj_2d_gate: str = ""
    repo_root: str = ""
    base_tree: str = ""
    base_pgo_so: str = ""
    base_py_ver_eff: str = _DEFAULT_PY_VER


def parse_base_conf_text(text):
    # type: (str) -> Dict[str, str]
    """Parse base.conf content into {field: value} (allowlisted keys only)."""
    values = {}  # type: Dict[str, str]
    for line in text.splitlines():
        if line == "" or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key_part, value_part = line.split("=", 1)
        key = "".join(key_part.split())
        value = value_part.lstrip()
        if value.startswith("'") or value.startswith('"'):
            quote = value[0]
            rest = value[1:]
            end = rest.find(quote)
            value = rest if end < 0 else rest[:end]
        else:
            match = _UNQUOTED_COMMENT_RE.search(value)
            if match is not None:
                value = value[: match.start()]
            value = value.rstrip()
        field = ALLOWLIST.get(key)
        if field is not None:
            values[field] = value
    return values


def load_base_config(repo_root, conf_path=None):
    # type: (str, Optional[str]) -> BaseConfig
    """Load ``<repo_root>/base.conf`` (or conf_path); missing file = empty."""
    path = conf_path if conf_path is not None else os.path.join(repo_root, "base.conf")
    values = {}  # type: Dict[str, str]
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            values = parse_base_conf_text(fh.read())

    def _field(name):
        # type: (str) -> str
        return values.get(name, "")

    tree_dir = _field("base_tree_dir")
    pgo_rel = _field("base_pgo_so_rel")
    return BaseConfig(
        base_image=_field("base_image"),
        base_image_id=_field("base_image_id"),
        base_upstream_commit=_field("base_upstream_commit"),
        base_vllm_commit=_field("base_vllm_commit"),
        base_cann=_field("base_cann"),
        base_python_ver=_field("base_python_ver"),
        base_triton_ascend=_field("base_triton_ascend"),
        base_tree_dir=tree_dir,
        base_pgo_so_rel=pgo_rel,
        base_pgo_dest_hint=_field("base_pgo_dest_hint"),
        base_pgo_artifact_pyver=_field("base_pgo_artifact_pyver"),
        base_mrv1_supported=_field("base_mrv1_supported"),
        base_o_proj_2d_gate=_field("base_o_proj_2d_gate"),
        repo_root=repo_root,
        base_tree=os.path.join(repo_root, tree_dir) if tree_dir else "",
        base_pgo_so=os.path.join(repo_root, pgo_rel) if pgo_rel else "",
        base_py_ver_eff=_field("base_python_ver") or _DEFAULT_PY_VER,
    )


def tree_dir_name(cfg):
    # type: (BaseConfig) -> str
    """Relative tree dir name (shell ``base_tree_dir``: default ``tree``)."""
    return cfg.base_tree_dir or "tree"


def _last_line(text):
    # type: (str) -> str
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def probe_pgo_dest(image, cfg, override_pgo_dest="", runner=None, dry_run=False):
    # type: (str, BaseConfig, str, object, bool) -> Tuple[str, Optional[str]]
    """Resolve the in-image libpython destination for the PGO .so mount.

    Priority: explicit override -> one-shot docker probe (``/*.so*`` wins)
    -> ``cfg.base_pgo_dest_hint`` -> version-derived path.  Fallbacks carry
    an explicit warning message (suppressed under ``dry_run``, mirroring
    base.sh's DRY_RUN echo suppression).
    """
    if override_pgo_dest:
        return (override_pgo_dest, None)
    dest = ""
    if image:
        try:
            result = run_command(
                ["docker", "run", "--rm", "--entrypoint", "python3", image,
                 "-c", _PGO_PROBE_SCRIPT],
                runner=runner,
            )
            candidate = _last_line(result.stdout)
            if candidate.startswith("/") and ".so" in candidate:
                dest = candidate
        except Exception:
            dest = ""
    if dest:
        return (dest, None)
    hint = cfg.base_pgo_dest_hint
    if hint:
        warning = None
        if not dry_run:
            warning = (
                "[base] WARNING: could not probe libpython destination in %s; "
                "falling back to base.conf hint %s. The PGO mount may land in a "
                "nonexistent directory (silent no-op). Confirm with PGO_DEST=... "
                "override." % (image, hint)
            )
        return (hint, warning)
    ver = cfg.base_py_ver_eff or _DEFAULT_PY_VER
    minor = ver.rsplit(".", 1)[0] if "." in ver else ver
    derived = "/usr/local/python%s/lib/libpython%s.so.1.0" % (ver, minor)
    warning = None
    if not dry_run:
        warning = (
            "[base] WARNING: could not probe libpython destination in %s; "
            "derived %s from base.conf python version. The PGO mount may land "
            "in a nonexistent directory (silent no-op). Confirm with "
            "PGO_DEST=... override." % (image, derived)
        )
    return (derived, warning)


def probe_jemalloc(image, env, runner=None, dry_run=False):
    # type: (str, Dict[str, str], object, bool) -> Tuple[str, Optional[str]]
    """Resolve the in-image jemalloc path (``""`` = do not set LD_PRELOAD).

    A ``JEMALLOC`` key present in env wins verbatim (empty = explicitly
    disabled, mirroring base.sh's ``${JEMALLOC+x}`` test); otherwise the
    image is probed via a one-shot docker run.
    """
    if "JEMALLOC" in env:
        return (env.get("JEMALLOC", ""), None)
    found = ""
    if image:
        try:
            result = run_command(
                ["docker", "run", "--rm", "--entrypoint", "bash", image,
                 "-c", _JEMALLOC_PROBE_SCRIPT],
                runner=runner,
            )
            candidate = _last_line(result.stdout)
            if candidate.startswith("/"):
                found = candidate
        except Exception:
            found = ""
    if found:
        return (found, None)
    warning = None
    if not dry_run:
        warning = (
            "[base] NOTE: jemalloc not found in %s; not setting LD_PRELOAD "
            "(falling back to glibc malloc)." % (image,)
        )
    return ("", warning)


__all__ = [
    "ALLOWLIST",
    "BaseConfig",
    "load_base_config",
    "parse_base_conf_text",
    "probe_jemalloc",
    "probe_pgo_dest",
    "tree_dir_name",
]
