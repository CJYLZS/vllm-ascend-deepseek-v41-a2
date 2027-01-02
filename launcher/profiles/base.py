"""Model-adapter abstraction layer (pure stdlib, Python 3.7+).

``launcher/core/`` stays 100% model-agnostic; everything model-specific
(image/source-tree resolution, vLLM flags, extra env/mounts, validation)
lives behind :class:`ModelAdapter` in this package.  A plain ABC with
concrete default methods is used instead of ``typing.Protocol`` (3.8+), so
partial adapters remain instantiable in tests and downstream repos.
"""
from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

from ..core.docker_spec import VolumeMount
from ..core.soc import SocProfile
from ..core.topology import InstanceSpec


@dataclass(frozen=True)
class BaseStack(object):
    """Resolved base image / source-tree location for one deployment."""

    image: str
    src_dir: str
    series_file: str
    extra: Tuple[Tuple[str, str], ...] = ()


class ModelAdapter(ABC):
    """Base class for per-model launch logic.  All methods have defaults."""

    model_id = ""

    def resolve_base_stack(self, soc, env):
        # type: (SocProfile, Mapping[str, str]) -> BaseStack
        return BaseStack(
            image=env.get("IMAGE", ""),
            src_dir=env.get("SRC_DIR", ""),
            series_file=env.get("SERIES_FILE", ""),
        )

    def build_vllm_args(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> List[str]
        return []

    def build_extra_env(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> Dict[str, str]
        return {}

    def build_extra_mounts(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> List[VolumeMount]
        return []

    def validate(self, instance, soc, env):
        # type: (InstanceSpec, SocProfile, Mapping[str, str]) -> None
        return None


__all__ = ["BaseStack", "ModelAdapter"]
