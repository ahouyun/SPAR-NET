"""Public configuration for SPAR-Net."""

from __future__ import annotations

from dataclasses import dataclass

MODEL_NAME = "SPAR-Net"


@dataclass(frozen=True)
class SPARConfig:
    """Configuration shared by the model wrapper and training objective."""

    ignore_index: int = 255
    hard_confidence: float = 0.90
    soft_confidence: float = 0.60
    max_propagation_distance: int = 3
    semantic_scale: float = 1.0
    semantic_anchors: int = 1
    competition_margin: float = 0.10
    allow_unanchored_inference: bool = False
    allow_neighbor_only_inference: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.soft_confidence < self.hard_confidence < 1.0:
            raise ValueError("expected 0 < soft_confidence < hard_confidence < 1")
        if self.max_propagation_distance < 0:
            raise ValueError("max_propagation_distance must be non-negative")
        if self.semantic_anchors < 1:
            raise ValueError("semantic_anchors must be at least one")
        if self.semantic_scale <= 0:
            raise ValueError("semantic_scale must be positive")
        if not 0.0 <= self.competition_margin <= 1.0:
            raise ValueError("competition_margin must be in [0, 1]")
