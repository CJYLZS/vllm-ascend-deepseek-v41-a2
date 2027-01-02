"""Model/profile layer: adapters + presets (pure stdlib, Python 3.7+).

Keeps ``launcher/core/`` model-agnostic: per-model logic lives here behind
:class:`ModelAdapter`, with declarative topology defaults in ``presets``.
"""
from __future__ import annotations

from .base import BaseStack, ModelAdapter
from .deepseek_v41 import (
    PROXY_SCRIPT_PATH,
    DeepSeekV41Adapter,
    build_decode_script,
    build_opp_path,
    build_prefill_script,
    kv_transfer_config,
)
from .presets import PRESETS, TopologyPreset, resolve_preset

__all__ = [
    "PRESETS",
    "PROXY_SCRIPT_PATH",
    "BaseStack",
    "DeepSeekV41Adapter",
    "ModelAdapter",
    "TopologyPreset",
    "build_decode_script",
    "build_opp_path",
    "build_prefill_script",
    "kv_transfer_config",
    "resolve_preset",
]
