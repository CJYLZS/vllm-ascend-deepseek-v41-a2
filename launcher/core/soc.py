"""Model-agnostic Ascend SoC profiles and npu-smi parsing (pure stdlib, Python 3.7+).

This module is the single source of truth for hardware variants.  Everything
here is a pure function over strings / frozen dataclasses: no subprocess, no
filesystem access.  The only impure path is the lazy fallback in
:func:`detect_soc` when the caller supplies neither an override nor captured
``npu-smi`` output, which delegates to ``launcher.core.runtime``.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# Driver files every Ascend container needs (host_path, container_path).
# Mirrors build_driver_mounts() in start-pd-a3.sh / RUN_ARGS in
# start-server.sh, minus the model/runtime mounts which are per-deployment.
_DRIVER_MOUNTS = (
    ("/usr/local/dcmi", "/usr/local/dcmi"),
    ("/usr/local/Ascend/driver/tools/hccn_tool", "/usr/local/Ascend/driver/tools/hccn_tool"),
    ("/usr/local/bin/npu-smi", "/usr/local/bin/npu-smi"),
    ("/usr/local/Ascend/driver/lib64", "/usr/local/Ascend/driver/lib64"),
    ("/usr/local/Ascend/driver/version.info", "/usr/local/Ascend/driver/version.info"),
    ("/etc/ascend_install.info", "/etc/ascend_install.info"),
    ("/etc/hccn.conf", "/etc/hccn.conf"),
)

# HCCL defaults shared by all validated Ascend families.  AIV expansion is
# required on both A2 and A3 (and conflicts with HCCL_DETERMINISTIC=true).
_HCCL_ENV = (("HCCL_OP_EXPANSION_MODE", "AIV"),)


@dataclass(frozen=True)
class SocProfile(object):
    """One Ascend SoC variant usable on a single host."""

    soc_id: str
    arch_family: str  # "a2" | "a3" | "a5"
    npu_name: str  # e.g. "9362", "910B3", "910B4"
    dies_per_node: int
    hbm_gb_per_die: int
    supports_mc2: bool = False
    supports_pcp: bool = True
    default_driver_mounts: Tuple[Tuple[str, str], ...] = ()
    default_hccl_env: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class NpuSmiInfo(object):
    """Parsed result of ``npu-smi info``."""

    die_count: int
    hbm_capacity_mb: Tuple[int, ...]  # per-die capacity, in die order
    hbm_used_mb: Tuple[int, ...]  # per-die used HBM, in die order
    chip_names: Tuple[str, ...]  # distinct chip tokens, first-seen order
    max_hbm_used_mb: int


@dataclass(frozen=True)
class BoardInfo(object):
    """Parsed result of ``npu-smi info -t board`` (empty string = absent)."""

    npu_name: str = ""
    chip_name: str = ""
    chip_version: str = ""
    board_id: str = ""


# supports_mc2 records whether the fused-MC2 path is part of the validated
# profile for the family (A2 explicitly rejects enable_fused_mc2=2; A3
# Prefill uses MegaMoe/MC2).  supports_pcp: prefill context parallelism.
SOC_REGISTRY = {
    "910b2_64g": SocProfile(
        soc_id="910b2_64g",
        arch_family="a2",
        npu_name="910B2",
        dies_per_node=8,
        hbm_gb_per_die=64,
        supports_mc2=False,
        supports_pcp=True,
        default_driver_mounts=_DRIVER_MOUNTS,
        default_hccl_env=_HCCL_ENV,
    ),
    "910b3_64g": SocProfile(
        soc_id="910b3_64g",
        arch_family="a2",
        npu_name="910B3",
        dies_per_node=8,
        hbm_gb_per_die=64,
        supports_mc2=False,
        supports_pcp=True,
        default_driver_mounts=_DRIVER_MOUNTS,
        default_hccl_env=_HCCL_ENV,
    ),
    "910b4_32g": SocProfile(
        soc_id="910b4_32g",
        arch_family="a2",
        npu_name="910B4",
        dies_per_node=8,
        hbm_gb_per_die=32,
        supports_mc2=False,
        supports_pcp=True,
        default_driver_mounts=_DRIVER_MOUNTS,
        default_hccl_env=_HCCL_ENV,
    ),
    "910b4_64g": SocProfile(
        soc_id="910b4_64g",
        arch_family="a2",
        npu_name="910B4",
        dies_per_node=8,
        hbm_gb_per_die=64,
        supports_mc2=False,
        supports_pcp=True,
        default_driver_mounts=_DRIVER_MOUNTS,
        default_hccl_env=_HCCL_ENV,
    ),
    "910c_9362_16die_64g": SocProfile(
        soc_id="910c_9362_16die_64g",
        arch_family="a3",
        npu_name="9362",
        dies_per_node=16,
        hbm_gb_per_die=64,
        supports_mc2=True,
        supports_pcp=True,
        default_driver_mounts=_DRIVER_MOUNTS,
        default_hccl_env=_HCCL_ENV,
    ),
    "910c_9392_16die_64g": SocProfile(
        soc_id="910c_9392_16die_64g",
        arch_family="a3",
        npu_name="9392",
        dies_per_node=16,
        hbm_gb_per_die=64,
        supports_mc2=True,
        supports_pcp=True,
        default_driver_mounts=_DRIVER_MOUNTS,
        default_hccl_env=_HCCL_ENV,
    ),
}

# Friendly aliases accepted by lookup_soc_profile() / detect_soc().
# Bare "910b4" resolves to the 32G variant (use the full soc_id for 64G);
# bare families resolve to their canonical validated variant.
SOC_ALIASES = {
    "a2": "910b3_64g",
    "910b2": "910b2_64g",
    "910b3": "910b3_64g",
    "910b4": "910b4_32g",
    "a3": "910c_9362_16die_64g",
    "910c": "910c_9362_16die_64g",
    "9362": "910c_9362_16die_64g",
    "9392": "910c_9392_16die_64g",
}

_HBM_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_CHIP_TOKEN_RE = re.compile(r"^(Ascend910|910B\d+[A-Za-z0-9]*|910C|9362|9392)$")
_FIRST_COL_RE = re.compile(r"^\|\s*\d+\s+(\S+)")

_BOARD_KEYS = (
    ("npu name", "npu_name"),
    ("chip name", "chip_name"),
    ("chip version", "chip_version"),
    ("board id", "board_id"),
)


def lookup_soc_profile(soc_id):
    # type: (str) -> SocProfile
    """Resolve a soc_id or alias (case-insensitive) to a SocProfile.

    Raises ValueError listing the known ids/aliases on unknown input.
    """
    if soc_id is None:
        raise ValueError("soc_id must not be None")
    key = soc_id.strip().lower().replace("-", "_").replace(" ", "_")
    if key in SOC_REGISTRY:
        return SOC_REGISTRY[key]
    if key in SOC_ALIASES:
        return SOC_REGISTRY[SOC_ALIASES[key]]
    known = ", ".join(sorted(SOC_REGISTRY.keys()))
    aliases = ", ".join(sorted(SOC_ALIASES.keys()))
    raise ValueError(
        "unknown soc_id %r (known soc_ids: %s; aliases: %s)" % (soc_id, known, aliases)
    )


def parse_npu_smi_info(text):
    # type: (str) -> NpuSmiInfo
    """Parse ``npu-smi info`` output (A2 910B* and A3 Ascend910 layouts).

    Per-die HBM usage lines look like ``60494/ 65536`` (used/capacity MB);
    ``0 / 0`` hugepage/power placeholders are ignored.  Chip tokens are taken
    from the first column of per-NPU rows (``Ascend910``, ``910B3``, ...).
    """
    capacities = []
    used_list = []
    chip_names = []
    for line in text.splitlines():
        col = _FIRST_COL_RE.match(line)
        if col is not None:
            token = col.group(1).strip()
            if _CHIP_TOKEN_RE.match(token) and token not in chip_names:
                chip_names.append(token)
        for match in _HBM_RE.finditer(line):
            used = int(match.group(1))
            capacity = int(match.group(2))
            if capacity <= 0:
                continue
            used_list.append(used)
            capacities.append(capacity)
    max_used = max(used_list) if used_list else 0
    return NpuSmiInfo(
        die_count=len(capacities),
        hbm_capacity_mb=tuple(capacities),
        hbm_used_mb=tuple(used_list),
        chip_names=tuple(chip_names),
        max_hbm_used_mb=max_used,
    )


def _board_value(line, lowered, phrase):
    idx = lowered.find(phrase)
    if idx < 0:
        return ""
    rest = line[idx + len(phrase):]
    rest = rest.strip()
    # Strip one leading separator run (":", "=", "|", whitespace).
    pos = 0
    while pos < len(rest) and rest[pos] in ":=| \t":
        pos += 1
    rest = rest[pos:]
    # Value ends at the next table separator or colon.
    end = len(rest)
    for sep in ("|", ":"):
        cut = rest.find(sep)
        if 0 <= cut < end:
            end = cut
    value = rest[:end].strip()
    if value:
        value = value.split()[0].strip()
    return value


def parse_npu_smi_board(text):
    # type: (str) -> BoardInfo
    """Parse ``npu-smi info -t board`` output into a BoardInfo.

    Supports both ``Key : Value`` lines and table rows (``| Key | Value |``).
    Missing keys stay empty strings.
    """
    found = {"npu_name": "", "chip_name": "", "chip_version": "", "board_id": ""}
    for line in text.splitlines():
        lowered = line.lower()
        for phrase, field in _BOARD_KEYS:
            if found[field]:
                continue
            value = _board_value(line, lowered, phrase)
            if value:
                found[field] = value
    return BoardInfo(
        npu_name=found["npu_name"],
        chip_name=found["chip_name"],
        chip_version=found["chip_version"],
        board_id=found["board_id"],
    )


def _most_common_gb(capacities):
    # type: (Tuple[int, ...]) -> int
    counts = Counter(capacities)
    best_mb = counts.most_common(1)[0][0]
    return int(round(best_mb / 1024.0))


def _match_soc(info, board):
    # type: (Optional[NpuSmiInfo], Optional[BoardInfo]) -> SocProfile
    candidates = list(SOC_REGISTRY.values())
    narrowed_by_board = False

    if board is not None and board.npu_name:
        wanted = board.npu_name.strip().upper()
        narrowed = [p for p in candidates if p.npu_name.upper() == wanted]
        if narrowed:
            candidates = narrowed
            narrowed_by_board = True

    if info is not None and info.chip_names and not narrowed_by_board:
        names_upper = set(n.upper() for n in info.chip_names)
        narrowed = [p for p in candidates if p.npu_name.upper() in names_upper]
        if narrowed:
            candidates = narrowed
        elif names_upper == set(["ASCEND910"]):
            a3_only = [p for p in candidates if p.arch_family == "a3"]
            if a3_only:
                candidates = a3_only

    if info is not None and info.die_count > 0:
        narrowed = [p for p in candidates if p.dies_per_node == info.die_count]
        if narrowed:
            candidates = narrowed

    if info is not None and info.hbm_capacity_mb:
        cap_gb = _most_common_gb(info.hbm_capacity_mb)
        narrowed = [p for p in candidates if p.hbm_gb_per_die == cap_gb]
        if narrowed:
            candidates = narrowed

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(
            "could not detect SoC: no registry profile matches parsed npu-smi "
            "output (die_count=%r, capacities=%r, chips=%r, board=%r)"
            % (
                info.die_count if info else None,
                info.hbm_capacity_mb if info else None,
                info.chip_names if info else None,
                board,
            )
        )
    ids = ", ".join(sorted(p.soc_id for p in candidates))
    raise ValueError(
        "ambiguous SoC detection: candidates [%s] match the supplied npu-smi "
        "output; pass override_soc_id or board text to disambiguate" % ids
    )


def detect_soc(override_soc_id=None, smi_info_text=None, board_text=None):
    # type: (Optional[str], Optional[str], Optional[str]) -> SocProfile
    """Resolve the host SoC profile.

    Precedence: explicit ``override_soc_id`` (id or alias) wins.  Otherwise
    the supplied ``npu-smi`` texts are parsed and matched against the
    registry.  When no texts are supplied, ``npu-smi`` is queried via
    ``launcher.core.runtime`` (lazy import keeps this module pure for
    callers/tests that always pass texts).
    """
    if override_soc_id:
        return lookup_soc_profile(override_soc_id)
    if smi_info_text is None and board_text is None:
        from . import runtime as _runtime

        smi_info_text = _runtime.query_npu_smi_info()
        board_text = _runtime.query_npu_smi_board()
    info = parse_npu_smi_info(smi_info_text) if smi_info_text else None
    board = parse_npu_smi_board(board_text) if board_text else None
    if info is None and board is None:
        raise ValueError(
            "could not detect SoC: no override_soc_id and no parsable "
            "npu-smi output was supplied"
        )
    return _match_soc(info, board)


__all__ = [
    "BoardInfo",
    "NpuSmiInfo",
    "SOC_ALIASES",
    "SOC_REGISTRY",
    "SocProfile",
    "detect_soc",
    "lookup_soc_profile",
    "parse_npu_smi_board",
    "parse_npu_smi_info",
]
