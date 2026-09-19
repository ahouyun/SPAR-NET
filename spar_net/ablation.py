"""Named component configurations used in the SPAR-Net ablation study."""

from __future__ import annotations

from dataclasses import dataclass

from .config import MODEL_NAME


@dataclass(frozen=True)
class AblationVariant:
    name: str
    semantic_region: bool
    cross_slice_propagation: bool
    class_competition: bool


ABLATION_VARIANTS = (
    AblationVariant(MODEL_NAME, True, True, True),
    AblationVariant("w/o semantic region", False, True, True),
    AblationVariant("w/o cross-slice propagation", True, False, True),
    AblationVariant("w/o class competition", True, True, False),
)


def get_ablation(name: str) -> AblationVariant:
    for variant in ABLATION_VARIANTS:
        if variant.name == name:
            return variant
    available = ", ".join(variant.name for variant in ABLATION_VARIANTS)
    raise KeyError(f"unknown ablation {name!r}; available: {available}")
