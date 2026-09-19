"""Backbone-neutral SPAR-Net wrapper and training losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .modules import InnovationModules


def _call_backbone(
    backbone: nn.Module, images: Tensor, task: str | None, return_features: bool
) -> Any:
    """Call common segmentation-backbone signatures."""

    attempts = []
    if task is not None:
        attempts.extend(
            [
                lambda: backbone(images, task, return_features=return_features),
                lambda: backbone(images, task),
            ]
        )
    attempts.extend(
        [
            lambda: backbone(images, return_features=return_features),
            lambda: backbone(images),
        ]
    )
    last_error: Exception | None = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _extract_prediction(raw: Any) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
    if isinstance(raw, dict):
        payload = dict(raw)
        prediction = payload.get("logits", payload.get("pred_masks"))
        features = payload.get("features", payload.get("feature_map"))
    elif isinstance(raw, (tuple, list)):
        prediction = raw[0]
        features = raw[1] if len(raw) > 1 else None
        payload = {}
    else:
        prediction = raw
        features = None
        payload = {}
    if not isinstance(prediction, Tensor) or prediction.ndim not in (4, 5):
        raise ValueError(
            "Backbone must return [B,K,H,W] or [B,K,D,H,W] logits or probabilities"
        )
    if prediction.min().detach() >= 0 and prediction.max().detach() <= 1.0:
        probs = prediction / prediction.sum(dim=1, keepdim=True).clamp_min(1e-8)
        logits = torch.log(probs.clamp_min(1e-8))
    else:
        logits = prediction
        probs = torch.softmax(logits, dim=1)
    return logits, features, payload


class HierarchicalSegmentationHead(nn.Module):
    """Independent foreground and conditional zone residual heads."""

    def __init__(self, num_classes: int, hidden_channels: int = 32) -> None:
        super().__init__()
        if num_classes < 3:
            raise ValueError(
                "num_classes must contain background and at least two zones"
            )
        if hidden_channels < 8 or hidden_channels % 8:
            raise ValueError("hidden_channels must be a positive multiple of 8")
        self.num_classes = int(num_classes)
        self.hidden_channels = int(hidden_channels)
        self.foreground_features_2d = nn.LazyConv2d(hidden_channels, 3, padding=1)
        self.foreground_norm_2d = nn.GroupNorm(8, hidden_channels)
        self.foreground_projection_2d = nn.Conv2d(hidden_channels, 2, 1)
        self.zone_features_2d = nn.LazyConv2d(hidden_channels, 3, padding=1)
        self.zone_norm_2d = nn.GroupNorm(8, hidden_channels)
        self.zone_projection_2d = nn.Conv2d(hidden_channels, num_classes - 1, 1)
        self._zero_init(self.foreground_projection_2d)
        self._zero_init(self.zone_projection_2d)
        self.foreground_features_3d: nn.Conv3d | None = None
        self.foreground_norm_3d: nn.GroupNorm | None = None
        self.foreground_projection_3d: nn.Conv3d | None = None
        self.zone_features_3d: nn.Conv3d | None = None
        self.zone_norm_3d: nn.GroupNorm | None = None
        self.zone_projection_3d: nn.Conv3d | None = None

    @staticmethod
    def _zero_init(layer: nn.Module) -> None:
        with torch.no_grad():
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def _residuals(self, features: Tensor) -> tuple[Tensor, Tensor]:
        if features.ndim == 4:
            foreground = self.foreground_projection_2d(
                F.gelu(self.foreground_norm_2d(self.foreground_features_2d(features)))
            )
            zone = self.zone_projection_2d(
                F.gelu(self.zone_norm_2d(self.zone_features_2d(features)))
            )
            return foreground, zone
        if features.ndim != 5:
            raise ValueError("features must be [B,C,H,W] or [B,C,D,H,W]")
        if self.foreground_features_3d is None:
            channels = features.shape[1]
            self.foreground_features_3d = nn.Conv3d(
                channels, self.hidden_channels, 3, padding=1
            ).to(features)
            self.foreground_norm_3d = nn.GroupNorm(8, self.hidden_channels).to(features)
            self.foreground_projection_3d = nn.Conv3d(self.hidden_channels, 2, 1).to(
                features
            )
            self.zone_features_3d = nn.Conv3d(
                channels, self.hidden_channels, 3, padding=1
            ).to(features)
            self.zone_norm_3d = nn.GroupNorm(8, self.hidden_channels).to(features)
            self.zone_projection_3d = nn.Conv3d(
                self.hidden_channels, self.num_classes - 1, 1
            ).to(features)
            self._zero_init(self.foreground_projection_3d)
            self._zero_init(self.zone_projection_3d)
        assert self.foreground_norm_3d is not None
        assert self.foreground_projection_3d is not None
        assert self.zone_features_3d is not None
        assert self.zone_norm_3d is not None
        assert self.zone_projection_3d is not None
        foreground = self.foreground_projection_3d(
            F.gelu(self.foreground_norm_3d(self.foreground_features_3d(features)))
        )
        zone = self.zone_projection_3d(
            F.gelu(self.zone_norm_3d(self.zone_features_3d(features)))
        )
        return foreground, zone

    def forward(self, base_logits: Tensor, features: Tensor) -> dict[str, Tensor]:
        if base_logits.shape[1] != self.num_classes:
            raise ValueError("base logits class count does not match hierarchical head")
        if features.shape[2:] != base_logits.shape[2:]:
            mode = "bilinear" if features.ndim == 4 else "trilinear"
            features = F.interpolate(
                features, size=base_logits.shape[2:], mode=mode, align_corners=False
            )
        foreground_residual, zone_residual = self._residuals(features)
        base_zone_logits = base_logits[:, 1:]
        base_foreground_logits = torch.stack(
            (base_logits[:, 0], torch.logsumexp(base_zone_logits, dim=1)), dim=1
        )
        foreground_logits = base_foreground_logits + foreground_residual
        zone_logits = base_zone_logits + zone_residual
        foreground_probs = torch.softmax(foreground_logits, dim=1)
        zone_probs = torch.softmax(zone_logits, dim=1)
        joint_probs = torch.cat(
            (foreground_probs[:, :1], foreground_probs[:, 1:] * zone_probs), dim=1
        )
        foreground_prediction = foreground_probs.argmax(dim=1)
        zone_prediction = zone_probs.argmax(dim=1) + 1
        prediction = torch.where(
            foreground_prediction.eq(1),
            zone_prediction,
            torch.zeros_like(zone_prediction),
        )
        return {
            "foreground_logits": foreground_logits,
            "foreground_probs": foreground_probs,
            "zone_logits": zone_logits,
            "zone_probs": zone_probs,
            "hierarchical_logits": torch.log(joint_probs.clamp_min(1e-8)),
            "hierarchical_probs": joint_probs,
            "hierarchical_prediction": prediction,
        }


def hierarchical_segmentation(logits: Tensor) -> dict[str, Tensor]:
    """Backward-compatible flat-logit factorization for loss-only callers."""

    if logits.ndim not in (4, 5) or logits.shape[1] < 3:
        raise ValueError(
            "hierarchical segmentation expects [B,K,*spatial] logits with K >= 3"
        )
    zone_logits = logits[:, 1:]
    foreground_logits = torch.stack(
        (logits[:, 0], torch.logsumexp(zone_logits, dim=1)), dim=1
    )
    foreground_probs = torch.softmax(foreground_logits, dim=1)
    zone_probs = torch.softmax(zone_logits, dim=1)
    joint_probs = torch.cat(
        (foreground_probs[:, :1], foreground_probs[:, 1:] * zone_probs), dim=1
    )
    joint_logits = torch.log(joint_probs.clamp_min(1e-8))
    foreground_prediction = foreground_probs.argmax(dim=1)
    zone_prediction = zone_probs.argmax(dim=1) + 1
    prediction = torch.where(
        foreground_prediction.eq(1), zone_prediction, torch.zeros_like(zone_prediction)
    )
    return {
        "foreground_logits": foreground_logits,
        "foreground_probs": foreground_probs,
        "zone_logits": zone_logits,
        "zone_probs": zone_probs,
        "hierarchical_logits": joint_logits,
        "hierarchical_probs": joint_probs,
        "hierarchical_prediction": prediction,
    }


def hierarchy_supervision_loss(
    outputs: dict[str, Tensor],
    scribbles: Tensor,
    ignore_index: int = 255,
) -> dict[str, Tensor]:
    """Supervise foreground and conditional zone heads on annotated pixels."""

    logits = outputs["logits"]
    labels = (
        scribbles[:, 0]
        if scribbles.ndim == 4 and scribbles.shape[1] == 1
        else scribbles
    )
    labels = labels.long()
    if labels.shape[1:] != logits.shape[2:]:
        labels = F.interpolate(
            labels[:, None].float(), size=logits.shape[2:], mode="nearest"
        )[:, 0].long()
    known = labels.ne(ignore_index)
    safe_labels = labels.masked_fill(~known, 0)
    hierarchy = {
        key: outputs[key]
        for key in ("foreground_logits", "zone_logits")
        if key in outputs
    }
    if len(hierarchy) != 2:
        hierarchy = hierarchical_segmentation(logits)
    foreground_target = safe_labels.gt(0).long()
    foreground_map = (
        F.cross_entropy(
            hierarchy["foreground_logits"], foreground_target, reduction="none"
        )
        * known
    )
    foreground = foreground_map.sum() / known.sum().clamp_min(1)
    zone_known = known & safe_labels.gt(0)
    zone_target = (safe_labels - 1).clamp_min(0)
    zone_map = (
        F.cross_entropy(hierarchy["zone_logits"], zone_target, reduction="none")
        * zone_known
    )
    zone = zone_map.sum() / zone_known.sum().clamp_min(1)
    return {
        "loss_foreground": foreground,
        "loss_zone": zone,
        "loss_hierarchy": foreground + zone,
        "foreground_known_fraction": (known & safe_labels.eq(0)).float().mean(),
        "zone_known_fraction": zone_known.float().mean(),
    }


class InnovationSegmentationModel(nn.Module):
    """Wrap an arbitrary segmentation backbone with the three innovations."""

    def __init__(
        self, backbone: nn.Module, num_classes: int, **innovation_kwargs: Any
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.hierarchical_head = HierarchicalSegmentationHead(num_classes)
        self.innovations = InnovationModules(
            num_classes=num_classes, **innovation_kwargs
        )

    def forward(
        self,
        images: Tensor,
        scribbles: Tensor,
        neighbor_probs: Tensor | None = None,
        augmented_probs: Tensor | None = None,
        slice_distance: int | Tensor = 1,
        neighbor_foreground_anchor: Tensor | None = None,
        task: str | None = None,
    ) -> dict[str, Tensor]:
        raw = _call_backbone(self.backbone, images, task=task, return_features=True)
        logits, features, payload = _extract_prediction(raw)
        if features is None:
            # This fallback keeps the adapter usable with old 2D models.  A
            # decoder feature map should be supplied for the real experiments.
            features = images
        if features.shape[2:] != logits.shape[2:]:
            mode = "bilinear" if logits.ndim == 4 else "trilinear"
            features = F.interpolate(
                features, size=logits.shape[2:], mode=mode, align_corners=False
            )
        innovation = self.innovations(
            features=features,
            scribbles=scribbles,
            current_probs=torch.softmax(logits, dim=1),
            neighbor_probs=neighbor_probs,
            augmented_probs=augmented_probs,
            slice_distance=slice_distance,
            neighbor_foreground_anchor=neighbor_foreground_anchor,
        )
        # Exported logits include the learned innovation path, rather than
        # exposing it only through an auxiliary training loss.
        logits = logits + innovation.get(
            "innovation_residual", torch.zeros_like(logits)
        )
        logits = logits + innovation.get(
            "innovation_guidance", torch.zeros_like(logits)
        )
        hierarchy = self.hierarchical_head(logits, features)
        return {
            **payload,
            "logits": hierarchy["hierarchical_logits"],
            "pred_masks": hierarchy["hierarchical_probs"],
            "features": features,
            **hierarchy,
            **innovation,
        }


def innovation_loss(
    outputs: dict[str, Tensor],
    scribbles: Tensor,
    ignore_index: int = 255,
    soft_weight: float = 1.0,
    boundary_weight: float = 0.25,
    semantic_weight: float = 0.0,
    hierarchy_weight: float = 1.0,
    class_weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute supervised, propagated-soft and competitive-boundary losses.

    ``class_weights`` only affects the annotated-pixel cross-entropy term.  The
    propagated and boundary terms remain distributional consistency losses, so
    callers can correct sparse scribble class imbalance without changing the
    meaning of the pseudo-target path.
    """

    labels = (
        scribbles[:, 0]
        if scribbles.ndim == 4 and scribbles.shape[1] == 1
        else scribbles
    )
    labels = labels.long()
    logits = outputs["logits"]
    if labels.shape[1:] != logits.shape[2:]:
        labels = F.interpolate(
            labels[:, None].float(), size=logits.shape[2:], mode="nearest"
        )[:, 0].long()
    known = labels != ignore_index
    safe_labels = labels.masked_fill(~known, 0)
    if class_weights is not None:
        class_weights = class_weights.to(device=logits.device, dtype=logits.dtype)
        if class_weights.ndim != 1 or class_weights.numel() != logits.shape[1]:
            raise ValueError("class_weights must have one positive value per class")
        if not torch.isfinite(class_weights).all() or (class_weights <= 0).any():
            raise ValueError("class_weights must contain finite positive values")
    supervised_map = (
        F.cross_entropy(logits, safe_labels, weight=class_weights, reduction="none")
        * known
    )
    supervised = supervised_map.sum() / known.sum().clamp_min(1)

    hierarchy_values = hierarchy_supervision_loss(outputs, scribbles, ignore_index)
    foreground = hierarchy_values["loss_foreground"]
    zone = hierarchy_values["loss_zone"]
    hierarchy_loss = hierarchy_values["loss_hierarchy"]

    log_probs = F.log_softmax(logits, dim=1)
    soft_targets = outputs["soft_targets"].detach()
    soft_map = F.kl_div(log_probs, soft_targets, reduction="none").sum(dim=1)
    # The foreground-anchored path is the only formal propagation teacher:
    # confidence/consistency must have accepted the neighbour and its target
    # must be a foreground class. This prevents the dominant background from
    # becoming a self-training signal while retaining same-class foreground
    # propagation. Keep the legacy fallback for old callers without the
    # explicit mask.
    propagation_mask = outputs.get("foreground_propagation_mask")
    if propagation_mask is None:
        legacy_correction = outputs.get("class_correction_mask")
        if legacy_correction is not None:
            propagation_mask = legacy_correction.bool()
        else:
            propagation_mask = outputs.get("propagation_hard_mask")
            if propagation_mask is None:
                propagation_mask = torch.zeros_like(known)
            else:
                propagation_mask = propagation_mask.bool()
            propagation_soft_mask = outputs.get("propagation_soft_mask")
            if propagation_soft_mask is not None:
                propagation_mask = propagation_mask | propagation_soft_mask.bool()
    # Only accepted neighbouring-slice targets belong in the propagation KL.
    # The uncertainty flag also marks valid soft propagation and negotiated
    # boundaries, so using it as a hard exclusion silently removed most of the
    # useful innovation gradient.  Keep the accepted foreground gate hard, but
    # weight every accepted pixel by its detached propagation confidence.
    propagation_uncertainty = outputs.get("propagation_uncertainty")
    if propagation_uncertainty is None:
        propagation_confidence = torch.ones_like(soft_map)
    else:
        if propagation_uncertainty.shape != soft_map.shape:
            raise ValueError(
                "propagation_uncertainty must match the spatial logits shape"
            )
        propagation_confidence = (1.0 - propagation_uncertainty.detach()).clamp(
            0.0, 1.0
        )
    soft_mask = (~known) & propagation_mask.bool()
    soft_weights = propagation_confidence * soft_mask.to(dtype=soft_map.dtype)
    soft = (soft_map * soft_weights).sum() / soft_weights.sum().clamp_min(1)

    boundary_teacher = outputs.get("foreground_propagation_mask")
    if boundary_teacher is None:
        boundary_teacher = outputs["boundary_mask"]
    boundary_mask = outputs["boundary_mask"] & boundary_teacher.bool() & (~known)
    boundary_map = F.kl_div(log_probs, soft_targets, reduction="none").sum(dim=1)
    boundary_weights = propagation_confidence * boundary_mask.to(
        dtype=boundary_map.dtype
    )
    boundary = (
        boundary_map * boundary_weights
    ).sum() / boundary_weights.sum().clamp_min(1)

    semantic_mask = outputs.get("semantic_region_mask")
    semantic_target = outputs.get("semantic_region_target", soft_targets).detach()
    if semantic_mask is None:
        semantic_mask = torch.zeros_like(known, dtype=torch.bool)
    if semantic_mask.shape != soft_map.shape:
        raise ValueError("semantic_region_mask must match the spatial logits shape")
    if semantic_target.shape != soft_targets.shape:
        raise ValueError("semantic_region_target must match the probability shape")
    semantic_confidence = outputs.get("semantic_region_confidence")
    if semantic_confidence is None:
        semantic_confidence = torch.ones_like(soft_map)
    if semantic_confidence.shape != soft_map.shape:
        raise ValueError(
            "semantic_region_confidence must match the spatial logits shape"
        )
    semantic_map = F.kl_div(log_probs, semantic_target, reduction="none").sum(dim=1)
    semantic_weights = (
        semantic_confidence.detach().clamp(0.0, 1.0)
        * semantic_mask.bool().to(dtype=semantic_map.dtype)
        * (~known).to(dtype=semantic_map.dtype)
    )
    semantic = (
        semantic_map * semantic_weights
    ).sum() / semantic_weights.sum().clamp_min(1)
    total = (
        supervised
        + float(hierarchy_weight) * hierarchy_loss
        + soft_weight * soft
        + boundary_weight * boundary
        + float(semantic_weight) * semantic
    )
    return {
        "loss": total,
        "loss_supervised": supervised,
        "loss_foreground": foreground,
        "loss_zone": zone,
        "loss_hierarchy": hierarchy_loss,
        "foreground_known_fraction": hierarchy_values["foreground_known_fraction"],
        "zone_known_fraction": hierarchy_values["zone_known_fraction"],
        "hierarchy_weight": supervised.new_tensor(float(hierarchy_weight)),
        "loss_soft_propagation": soft,
        "loss_boundary_competition": boundary,
        "loss_semantic_region": semantic,
        "semantic_weighted_fraction": semantic_weights.mean(),
        "semantic_weight": semantic.new_tensor(float(semantic_weight)),
        "known_fraction": known.float().mean(),
        "uncertain_fraction": outputs["uncertain_mask"].float().mean(),
        "propagation_confidence_mean": propagation_confidence.mean(),
        "propagation_weighted_fraction": soft_weights.mean(),
    }


def bound_regularizer_to_base_loss(
    base_loss: Tensor,
    regularizer: Tensor,
    maximum_ratio: float | None,
    reference_floor: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Limit self-training pressure relative to annotated-pixel supervision.

    Sparse scribbles can make the supervised loss numerically small long
    before the model is reliable away from anchors.  The propagated targets
    are model-derived, so they must not dominate that evidence.  The scaling
    coefficient is detached: it constrains magnitude without introducing a
    gradient path through the base loss.
    """

    if maximum_ratio is None:
        return regularizer, regularizer.new_tensor(1.0)
    if maximum_ratio < 0:
        raise ValueError("maximum_ratio must be non-negative or None")
    if reference_floor is not None and reference_floor < 0:
        raise ValueError("reference_floor must be non-negative or None")
    effective_base = base_loss.detach().clamp_min(0)
    if reference_floor is not None:
        effective_base = effective_base.clamp_min(float(reference_floor))
    ceiling = effective_base * float(maximum_ratio)
    scale = (ceiling / regularizer.detach().abs().clamp_min(1e-12)).clamp(max=1.0)
    return regularizer * scale, scale
