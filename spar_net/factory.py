"""Canonical construction entry for SPAR-Net."""

from __future__ import annotations

from torch import nn

from .ablation import get_ablation
from .config import MODEL_NAME, SPARConfig
from .model import InnovationSegmentationModel


def build_spar_net(
    backbone: nn.Module,
    num_classes: int,
    config: SPARConfig | None = None,
    ablation: str = MODEL_NAME,
) -> InnovationSegmentationModel:
    """Wrap a segmentation backbone with the three SPAR-Net modules."""

    config = config or SPARConfig()
    variant = get_ablation(ablation)
    return InnovationSegmentationModel(
        backbone=backbone,
        num_classes=num_classes,
        semantic_region=variant.semantic_region,
        cross_slice_propagation=variant.cross_slice_propagation,
        class_competition=variant.class_competition,
        semantic_anchors=config.semantic_anchors,
        semantic_scale=config.semantic_scale,
        hard_confidence=config.hard_confidence,
        soft_confidence=config.soft_confidence,
        max_propagation_distance=config.max_propagation_distance,
        competition_margin=config.competition_margin,
        ignore_index=config.ignore_index,
        allow_unanchored_inference=config.allow_unanchored_inference,
        allow_neighbor_only_inference=config.allow_neighbor_only_inference,
    )
