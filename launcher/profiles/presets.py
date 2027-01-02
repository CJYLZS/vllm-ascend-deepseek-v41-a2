"""Declarative per-topology default presets (pure data, Python 3.7+).

Keyed by ``(arch_family_or_soc_id, topology_name, role)``.  Values are the
shell-script defaults from ``start-pd-a3.sh`` (A3) and ``pd/cluster.env``
/ ``start-server.sh`` (A2); caller env vars always override presets at
adapter-build time.  Numeric knobs are stored as strings because they are
rendered verbatim into vLLM CLI flags / container env.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from ..core.soc import SocProfile


@dataclass(frozen=True)
class TopologyPreset(object):
    dp: int
    tp: int
    pcp: int = 1
    ep: bool = True
    gpu_util: str = ""
    max_num_batched_tokens: str = ""
    max_num_seqs: str = ""
    long_prefill_threshold: str = ""
    extra: Tuple[Tuple[str, str], ...] = ()


# A3 defaults mirror start-pd-a3.sh exactly:
#   P16 (dp2/2x):  GPU 0.90, BAT 16384, seqs 16, no long-prefill threshold
#   P8  (single):  GPU 0.91, BAT 8192,  lpt 4096, seqs 16
#   D   (all):     GPU 0.95, BAT 512,   seqs 64
# A2 defaults mirror pd/cluster.env.example + start-server.sh defaults
# (BAT 4096, MAX_SEQS 32; P: TP2xPCP4 BAT16384 lpt8192 GPU0.88;
#  D blocks override 60000, standalone GPU0.94 blocks 68000).
PRESETS = {
    ("a3", "dp2_tp8_ep16", "prefill"): TopologyPreset(
        dp=4, tp=1, pcp=4, ep=True,
        gpu_util="0.90", max_num_batched_tokens="16384", max_num_seqs="16",
    ),
    ("a3", "dp2_tp8_ep16", "decode"): TopologyPreset(
        dp=2, tp=8, pcp=1, ep=True,
        gpu_util="0.95", max_num_batched_tokens="512", max_num_seqs="64",
    ),
    ("a3", "2x_tp8_ep8", "prefill"): TopologyPreset(
        dp=4, tp=1, pcp=4, ep=True,
        gpu_util="0.90", max_num_batched_tokens="16384", max_num_seqs="16",
    ),
    ("a3", "2x_tp8_ep8", "decode"): TopologyPreset(
        dp=1, tp=8, pcp=1, ep=True,
        gpu_util="0.95", max_num_batched_tokens="512", max_num_seqs="64",
    ),
    ("a3", "single_node_1p1d", "prefill"): TopologyPreset(
        dp=1, tp=4, pcp=2, ep=True,
        gpu_util="0.91", max_num_batched_tokens="8192", max_num_seqs="16",
        long_prefill_threshold="4096",
    ),
    ("a3", "single_node_1p1d", "decode"): TopologyPreset(
        dp=1, tp=8, pcp=1, ep=True,
        gpu_util="0.95", max_num_batched_tokens="512", max_num_seqs="64",
    ),
    ("a2", "nPmD", "prefill"): TopologyPreset(
        dp=1, tp=2, pcp=4, ep=True,
        gpu_util="0.88", max_num_batched_tokens="16384", max_num_seqs="16",
        long_prefill_threshold="8192",
    ),
    ("a2", "nPmD", "decode"): TopologyPreset(
        dp=1, tp=8, pcp=1, ep=True,
        gpu_util="0.92", max_num_batched_tokens="4096", max_num_seqs="32",
        extra=(("NUM_GPU_BLOCKS_OVERRIDE", "60000"),),
    ),
    ("a2", "standalone", "standalone"): TopologyPreset(
        dp=1, tp=8, pcp=1, ep=True,
        gpu_util="0.94", max_num_batched_tokens="4096", max_num_seqs="32",
        extra=(("NUM_GPU_BLOCKS_OVERRIDE", "68000"),),
    ),
}  # type: Dict[Tuple[str, str, str], TopologyPreset]


def resolve_preset(soc, topology_name, role):
    # type: (SocProfile, str, str) -> TopologyPreset
    """Resolve a preset: exact ``soc_id`` first, then ``arch_family``.

    Raises ValueError listing the known arch-level keys on a miss.
    """
    exact_key = (soc.soc_id, topology_name, role)
    if exact_key in PRESETS:
        return PRESETS[exact_key]
    family_key = (soc.arch_family, topology_name, role)
    if family_key in PRESETS:
        return PRESETS[family_key]
    known = ", ".join(
        sorted(
            "%s/%s/%s" % key
            for key in PRESETS.keys()
            if len(key[0]) <= 2  # arch-family level keys only
        )
    )
    raise ValueError(
        "no preset for soc_id=%r arch_family=%r topology=%r role=%r (known: %s)"
        % (soc.soc_id, soc.arch_family, topology_name, role, known)
    )


__all__ = ["PRESETS", "TopologyPreset", "resolve_preset"]
