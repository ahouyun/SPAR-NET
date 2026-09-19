"""SPAR-Net: scribble-anchored uncertainty-aware propagation."""

from .ablation import ABLATION_VARIANTS, AblationVariant
from .config import MODEL_NAME, SPARConfig
from .factory import build_spar_net
from .model import (
    InnovationSegmentationModel,
    bound_regularizer_to_base_loss,
    innovation_loss,
)
from .modules import (
    AnisotropicSemanticRegion,
    InnovationModules,
    MultiClassBoundaryNegotiation,
    UncertaintyAwareSlicePropagation,
)

__all__ = [
    "ABLATION_VARIANTS",
    "MODEL_NAME",
    "AblationVariant",
    "AnisotropicSemanticRegion",
    "InnovationModules",
    "InnovationSegmentationModel",
    "MultiClassBoundaryNegotiation",
    "SPARConfig",
    "UncertaintyAwareSlicePropagation",
    "bound_regularizer_to_base_loss",
    "build_spar_net",
    "innovation_loss",
]
