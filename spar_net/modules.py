"""Differentiable building blocks for SPAR-Net.

The modules are intentionally independent of a particular segmentation
backbone. A backbone only needs to provide a feature map and class
probabilities, which keeps the method independent of a particular encoder.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _as_label_map(scribbles: Tensor) -> Tensor:
    if scribbles.ndim >= 4 and scribbles.shape[1] == 1:
        scribbles = scribbles[:, 0]
    if scribbles.ndim not in (3, 4):
        raise ValueError(
            f"scribbles must be [B,H,W] or [B,D,H,W] (optionally with a channel), got {tuple(scribbles.shape)}"
        )
    return scribbles.long()


def _resize_labels(labels: Tensor, size: tuple[int, ...]) -> Tensor:
    if labels.shape[1:] == size:
        return labels
    return F.interpolate(labels[:, None].float(), size=size, mode="nearest")[
        :, 0
    ].long()


def _batch_mask(mask: Tensor, reference: Tensor) -> Tensor:
    """Broadcast a per-sample mask over every spatial dimension."""

    return mask.reshape(mask.shape[0], *([1] * (reference.ndim - 1)))


def _spatial_batch_mask(mask: Tensor, reference: Tensor) -> Tensor:
    """Broadcast a per-sample mask over spatial dimensions only."""

    return mask.reshape(mask.shape[0], *([1] * (reference.ndim - 2)))


def _class_spatial_mask(mask: Tensor, reference: Tensor) -> Tensor:
    """Broadcast a [B,K] mask over all spatial dimensions."""

    return mask.reshape(mask.shape[0], mask.shape[1], *([1] * (reference.ndim - 2)))


class AnisotropicSemanticRegion(nn.Module):
    """Build class regions from scribble-anchored anisotropic feature models.

    Each class may use several deterministic anchors.  Feature points are
    split into chunks so the module remains dependency-free and deterministic;
    the closest anchor controls the class score.  Pixels with no valid anchor
    or with a weak class margin remain uncertain instead of receiving a hard
    label.
    """

    def __init__(
        self,
        num_classes: int,
        max_anchors: int = 1,
        scale: float = 1.0,
        ignore_index: int = 255,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(
                "num_classes must include background and at least one foreground class"
            )
        self.num_classes = num_classes
        self.max_anchors = max(1, int(max_anchors))
        self.scale = float(scale)
        self.ignore_index = int(ignore_index)
        self.eps = float(eps)

    def forward(self, features: Tensor, scribbles: Tensor) -> dict[str, Tensor]:
        if features.ndim not in (4, 5):
            raise ValueError(
                f"features must be [B,C,H,W] or [B,C,D,H,W], got {tuple(features.shape)}"
            )
        spatial = tuple(features.shape[2:])
        labels = _resize_labels(_as_label_map(scribbles), spatial)
        bsz, channels = features.shape[:2]
        scores = features.new_full((bsz, self.num_classes, *spatial), -1e4)
        valid = torch.zeros(
            (bsz, self.num_classes), dtype=torch.bool, device=features.device
        )

        flat_features = features.movedim(1, -1).reshape(bsz, -1, channels)
        flat_labels = labels.reshape(bsz, -1)

        for batch_idx in range(bsz):
            for class_idx in range(self.num_classes):
                points = flat_features[batch_idx][flat_labels[batch_idx] == class_idx]
                if self.ignore_index != class_idx:
                    points = points[
                        flat_labels[batch_idx][flat_labels[batch_idx] == class_idx]
                        != self.ignore_index
                    ]
                if points.shape[0] == 0:
                    continue
                valid[batch_idx, class_idx] = True
                chunks = torch.chunk(
                    points, min(self.max_anchors, points.shape[0]), dim=0
                )
                class_distances = []
                for chunk in chunks:
                    center = chunk.mean(dim=0)
                    variance = chunk.var(dim=0, unbiased=False).clamp_min(self.eps)
                    normalised = (flat_features[batch_idx] - center) / torch.sqrt(
                        variance
                    )
                    class_distances.append(normalised.square().mean(dim=-1))
                distance = torch.stack(class_distances, dim=0).amin(dim=0)
                scores[batch_idx, class_idx] = (
                    -0.5 * distance / max(self.scale, self.eps)
                ).view(spatial)

        valid_any = valid.any(dim=1)
        safe_scores = scores.masked_fill(~_class_spatial_mask(valid, scores), -1e4)
        region_probs = torch.softmax(safe_scores, dim=1)
        region_probs = torch.where(
            _batch_mask(valid_any, region_probs),
            region_probs,
            torch.zeros_like(region_probs),
        )
        # Normalized probabilities alone make a single sparse anchor look
        # certain everywhere. Keep an absolute feature-to-anchor affinity for
        # conservative partial-anchor training targets.
        anchor_affinity = torch.exp(safe_scores.clamp(min=-8.0, max=0.0))
        anchor_affinity = anchor_affinity * _class_spatial_mask(
            valid, anchor_affinity
        ).to(anchor_affinity.dtype)
        confidence = region_probs.max(dim=1).values
        uncertainty = 1.0 - confidence
        return {
            "region_probs": region_probs,
            "region_scores": safe_scores,
            "anchor_affinity": anchor_affinity,
            "region_uncertainty": uncertainty,
            "anchor_valid": valid,
        }


def _shift_2d(values: Tensor, dy: int, dx: int) -> tuple[Tensor, Tensor]:
    """Return a zero-padded spatial shift and its valid-support mask."""

    if values.ndim != 4:
        raise ValueError("_shift_2d expects [B,C,H,W]")
    height, width = values.shape[-2:]
    pad_left, pad_right = max(dx, 0), max(-dx, 0)
    pad_top, pad_bottom = max(dy, 0), max(-dy, 0)
    padded = F.pad(values, (pad_left, pad_right, pad_top, pad_bottom))
    y0, x0 = max(-dy, 0), max(-dx, 0)
    shifted = padded[..., y0 : y0 + height, x0 : x0 + width]
    valid = values.new_ones((values.shape[0], 1, height, width))
    padded_valid = F.pad(valid, (pad_left, pad_right, pad_top, pad_bottom))
    valid = padded_valid[..., y0 : y0 + height, x0 : x0 + width]
    return shifted, valid


class GatedCRFSpatialPrior(nn.Module):
    """Build a fixed scribble-only spatial teacher for sparse foreground labels.

    This optional training-side spatial prior follows the Gated-CRF idea:
    neighbouring labels diffuse
    through image/coordinate affinities, while scribble pixels remain clamped.
    A deterministic class-mixture (pi) quota limits the pseudo target to the
    highest-scoring unlabelled pixels.  No validation/test labels or learned
    parameters are used.
    """

    def __init__(
        self,
        num_classes: int,
        radius: int = 2,
        iterations: int = 4,
        image_sigma: float = 0.35,
        xy_sigma: float = 6.0,
        min_foreground_fraction: float = 0.05,
        max_foreground_fraction: float = 0.35,
        teacher_mix: float = 0.50,
        conservative_agreement: bool = False,
        agreement_confidence: float = 0.60,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(
                "num_classes must include background and foreground classes"
            )
        if radius < 1 or iterations < 1:
            raise ValueError("radius and iterations must be positive")
        if image_sigma <= 0 or xy_sigma <= 0:
            raise ValueError("image_sigma and xy_sigma must be positive")
        if not 0 < min_foreground_fraction <= max_foreground_fraction < 1:
            raise ValueError("invalid foreground fraction bounds")
        if not 0 < teacher_mix <= 1:
            raise ValueError("teacher_mix must be in (0, 1]")
        if not 0 < agreement_confidence <= 1:
            raise ValueError("agreement_confidence must be in (0, 1]")
        self.num_classes = int(num_classes)
        self.radius = int(radius)
        self.iterations = int(iterations)
        self.image_sigma = float(image_sigma)
        self.xy_sigma = float(xy_sigma)
        self.min_foreground_fraction = float(min_foreground_fraction)
        self.max_foreground_fraction = float(max_foreground_fraction)
        self.teacher_mix = float(teacher_mix)
        self.conservative_agreement = bool(conservative_agreement)
        self.agreement_confidence = float(agreement_confidence)

    def forward(
        self,
        images: Tensor,
        current_probs: Tensor,
        scribbles: Tensor,
        ignore_index: int = 255,
    ) -> dict[str, Tensor]:
        if images.ndim != 4 or current_probs.ndim != 4:
            raise ValueError("images and current_probs must be [B,C,H,W]")
        if current_probs.shape[1] != self.num_classes:
            raise ValueError("current_probs class count does not match the prior")
        labels = _as_label_map(scribbles)
        if labels.ndim == 4:
            raise ValueError(
                "GatedCRFSpatialPrior currently supports 2D [B,H,W] scribbles only"
            )
        if labels.shape[1:] != images.shape[-2:]:
            labels = _resize_labels(labels, tuple(images.shape[-2:]))
        if current_probs.shape[-2:] != images.shape[-2:]:
            raise ValueError("images and current_probs must have equal spatial size")

        # Work with per-sample standardized image channels.  The absolute MRI
        # intensity scale is not stable across scanners, but local contrast is.
        mean = images.flatten(2).mean(dim=-1, keepdim=True).unsqueeze(-1)
        std = images.flatten(2).std(dim=-1, keepdim=True).clamp_min(1e-4).unsqueeze(-1)
        image = (images - mean) / std
        height, width = image.shape[-2:]
        offsets: list[tuple[int, int]] = []
        affinities: list[tuple[Tensor, Tensor]] = []
        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                if (
                    dy == 0 and dx == 0
                ) or dy * dy + dx * dx > self.radius * self.radius:
                    continue
                shifted, valid = _shift_2d(image, dy, dx)
                difference = (
                    ((image - shifted) / self.image_sigma)
                    .square()
                    .mean(dim=1, keepdim=True)
                )
                affinity = (
                    -0.5 * (difference + (dy * dy + dx * dx) / (self.xy_sigma**2))
                ).exp() * valid
                offsets.append((dy, dx))
                affinities.append((affinity, valid))

        unknown = labels.eq(ignore_index)
        states = image.new_zeros((image.shape[0], self.num_classes - 1, height, width))
        active = torch.zeros(
            (image.shape[0], self.num_classes - 1),
            dtype=torch.bool,
            device=image.device,
        )
        for class_offset, class_id in enumerate(range(1, self.num_classes)):
            seed = labels.eq(class_id).unsqueeze(1).to(image.dtype)
            active[:, class_offset] = seed.flatten(1).any(dim=1)
            state = seed
            for _ in range(self.iterations):
                numerator = torch.zeros_like(state)
                denominator = torch.zeros_like(state)
                for (dy, dx), (affinity, valid) in zip(offsets, affinities):
                    shifted, shifted_valid = _shift_2d(state, dy, dx)
                    numerator = numerator + affinity * shifted
                    denominator = denominator + affinity * shifted_valid
                proposal = numerator / denominator.clamp_min(1e-6)
                state = torch.where(seed.bool(), torch.ones_like(proposal), proposal)
            states[:, class_offset] = state[:, 0]

        active_spatial = active.any(dim=1).view(-1, 1, 1)
        foreground_score, spatial_class = states.max(dim=1)
        spatial_class = spatial_class + 1
        # A class-specific pi estimate comes from the current prediction on the
        # unlabelled region; it only determines how many ranked pixels each
        # anchored class may claim, never their labels.
        unknown_count = unknown.flatten(1).sum(dim=1).clamp_min(1)
        predicted_foreground = (
            (current_probs[:, 1:] * unknown.unsqueeze(1)).flatten(2).mean(dim=-1)
        )
        pi = predicted_foreground / predicted_foreground.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-6)
        pi = torch.where(active, pi, torch.zeros_like(pi))
        pi = pi / pi.sum(dim=1, keepdim=True).clamp_min(1e-6)
        known_foreground = labels.ne(ignore_index) & labels.ne(0)
        known_fraction = known_foreground.flatten(1).float().mean(dim=1)
        predicted_fraction = (current_probs[:, 1:] * unknown.unsqueeze(1)).sum(
            dim=(1, 2, 3)
        ) / unknown_count
        target_fraction = torch.maximum(
            predicted_fraction.detach(), 8.0 * known_fraction
        )
        target_fraction = target_fraction.clamp(
            self.min_foreground_fraction, self.max_foreground_fraction
        )

        candidate = torch.zeros_like(unknown)
        for class_offset, class_id in enumerate(range(1, self.num_classes)):
            quota = (
                (target_fraction * pi[:, class_offset] * unknown_count.float())
                .floor()
                .long()
            )
            score = states[:, class_offset].masked_fill(~unknown, -1.0).flatten(1)
            order = score.argsort(dim=1, descending=True)
            rank = torch.zeros_like(order)
            rank.scatter_(
                1,
                order,
                torch.arange(order.shape[1], device=order.device).expand_as(order),
            )
            picked = (
                (rank < quota[:, None])
                & score.gt(0)
                & spatial_class.flatten(1).eq(class_id)
            )
            candidate = candidate | picked.view_as(candidate)

        candidate = candidate & unknown & active_spatial
        agreement = torch.ones_like(candidate)
        if self.conservative_agreement:
            current_class = current_probs.argmax(dim=1)
            current_confidence = current_probs.max(dim=1).values
            agreement = (
                current_class.eq(spatial_class)
                & current_class.ne(0)
                & current_confidence.ge(self.agreement_confidence)
            )
            candidate = candidate & agreement
        teacher = current_probs.detach().clone()
        for class_offset, class_id in enumerate(range(1, self.num_classes)):
            teacher[:, class_id] = torch.where(
                candidate & spatial_class.eq(class_id),
                self.teacher_mix * teacher[:, class_id] + (1.0 - self.teacher_mix),
                teacher[:, class_id],
            )
        teacher = teacher / teacher.sum(dim=1, keepdim=True).clamp_min(1e-6)
        # Only the selected target carries gradient pressure; all other pixels
        # are left to the original scribble loss and the existing innovations.
        weight = candidate.float() * foreground_score.detach().clamp(0, 1)
        return {
            "targets": teacher,
            "mask": candidate,
            "weight": weight,
            "active": active,
            "class_prior": pi,
            "target_foreground_fraction": target_fraction,
            "selected_fraction": candidate.float().mean(dim=(1, 2)),
            "agreement_fraction": agreement.float().mean(dim=(1, 2)),
        }


class GatedCRFSpatialWeight(nn.Module):
    """Return fixed Gated-CRF neighbourhood weights.

    The dependency-free operator preserves the RGB/XY kernel definition
    without importing implementation details from another repository.

    ``neighbor_messages`` returns ``sum_j K_ij q_j``.  ``forward`` then
    multiplies that message by the center probability ``q_i``, matching the
    released ``ModelWeightGatedCRF`` implementation.  The explicit reshape
    to ``(2r+1)^2`` is intentional: summing one spatial kernel axis would
    leave an extra dimension and silently produce an invalid pseudo-target.
    """

    def __init__(
        self,
        radius: int = 8,
        xy_sigma: float = 6.0,
        image_sigma: float = 0.1,
    ) -> None:
        super().__init__()
        if radius < 1:
            raise ValueError("radius must be positive")
        if xy_sigma <= 0 or image_sigma <= 0:
            raise ValueError("xy_sigma and image_sigma must be positive")
        self.radius = int(radius)
        self.xy_sigma = float(xy_sigma)
        self.image_sigma = float(image_sigma)

    @staticmethod
    def _mesh(
        batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        x = (
            torch.arange(width, device=device, dtype=dtype)
            .view(1, 1, 1, width)
            .expand(batch, -1, height, -1)
        )
        y = (
            torch.arange(height, device=device, dtype=dtype)
            .view(1, 1, height, 1)
            .expand(batch, -1, -1, width)
        )
        return torch.cat((x, y), dim=1)

    @staticmethod
    def _unfold(values: Tensor, radius: int) -> Tensor:
        diameter = 2 * radius + 1
        return F.unfold(values, diameter, padding=radius).view(
            values.shape[0],
            values.shape[1],
            diameter,
            diameter,
            values.shape[2],
            values.shape[3],
        )

    def _kernels(self, probabilities: Tensor, image: Tensor) -> Tensor:
        if probabilities.ndim != 4 or image.ndim != 4:
            raise ValueError("probabilities and image must be [B,C,H,W]")
        if probabilities.shape[0] != image.shape[0]:
            raise ValueError("probabilities and image batch sizes must match")
        if probabilities.shape[-2:] != image.shape[-2:]:
            image = F.interpolate(
                image,
                size=probabilities.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        batch, _, height, width = probabilities.shape
        image = image.to(device=probabilities.device, dtype=probabilities.dtype)
        mesh = self._mesh(
            batch, height, width, probabilities.device, probabilities.dtype
        )
        features = torch.cat((mesh / self.xy_sigma, image / self.image_sigma), dim=1)
        unfolded_features = self._unfold(features, self.radius)
        center = unfolded_features[:, :, self.radius, self.radius]
        difference = unfolded_features - center[:, :, None, None]
        kernels = (-0.5 * difference.square().sum(dim=1, keepdim=True)).exp()
        kernels[:, :, self.radius, self.radius] = 0
        return kernels

    def neighbor_messages(self, probabilities: Tensor, image: Tensor) -> Tensor:
        """Return the fixed-kernel neighbourhood message ``sum_j K_ij q_j``."""

        if probabilities.ndim != 4 or image.ndim != 4:
            raise ValueError("probabilities and image must be [B,C,H,W]")
        kernels = self._kernels(probabilities, image)
        unfolded_probs = self._unfold(probabilities, self.radius)
        diameter = 2 * self.radius + 1
        messages = (
            (kernels * unfolded_probs)
            .reshape(
                probabilities.shape[0],
                probabilities.shape[1],
                diameter * diameter,
                probabilities.shape[2],
                probabilities.shape[3],
            )
            .sum(dim=2)
        )
        return messages

    def forward(self, probabilities: Tensor, image: Tensor) -> Tensor:
        """Return the official Gated-CRF spatial weight per class and pixel."""

        return self.neighbor_messages(probabilities, image) * probabilities


class UncertaintyAwareSlicePropagation(nn.Module):
    """Propagate supervision only when confidence and slice consistency agree."""

    def __init__(
        self,
        hard_threshold: float = 0.90,
        soft_threshold: float = 0.60,
        max_distance: int = 3,
    ) -> None:
        super().__init__()
        if not 0 < soft_threshold < hard_threshold < 1:
            raise ValueError("Expected 0 < soft_threshold < hard_threshold < 1")
        self.hard_threshold = hard_threshold
        self.soft_threshold = soft_threshold
        self.max_distance = max(0, int(max_distance))

    def forward(
        self,
        current_probs: Tensor,
        neighbor_probs: Tensor | None = None,
        augmented_probs: Tensor | None = None,
        slice_distance: int | Tensor = 1,
    ) -> dict[str, Tensor]:
        if current_probs.ndim not in (4, 5):
            raise ValueError("current_probs must be [B,K,H,W] or [B,K,D,H,W]")
        if neighbor_probs is None or self.max_distance == 0:
            confidence = current_probs.max(dim=1).values
            return {
                "propagated_probs": current_probs,
                "confidence": confidence,
                "hard_mask": torch.zeros_like(confidence, dtype=torch.bool),
                "soft_mask": torch.zeros_like(confidence, dtype=torch.bool),
                "class_correction_mask": torch.zeros_like(confidence, dtype=torch.bool),
                "propagation_uncertainty": 1.0 - confidence,
                "allowed_distance": torch.zeros_like(confidence),
            }
        if neighbor_probs.shape != current_probs.shape:
            raise ValueError("neighbor_probs must have the same shape as current_probs")
        confidence = current_probs.max(dim=1).values
        neighbor_confidence = neighbor_probs.max(dim=1).values
        consistency = 1.0 - (current_probs - neighbor_probs).abs().mean(dim=1)
        # Same-class propagation is the normal path.  A second, deliberately
        # stricter path handles a low-confidence current slice whose class is
        # contradicted by a high-confidence neighbouring slice.  Without this
        # path propagation could only replace probabilities while preserving
        # argmax, so it could never repair an actual class error.
        class_agreement = current_probs.argmax(dim=1).eq(neighbor_probs.argmax(dim=1))
        disagreement = torch.zeros_like(confidence)
        if augmented_probs is not None:
            if augmented_probs.shape != current_probs.shape:
                raise ValueError(
                    "augmented_probs must have the same shape as current_probs"
                )
            disagreement = (current_probs - augmented_probs).abs().mean(dim=1)
        uncertainty = (1.0 - confidence).clamp(0, 1)
        uncertainty = (
            uncertainty + (1.0 - consistency).clamp(0, 1) + disagreement.clamp(0, 1)
        ) / 3.0

        distance = torch.as_tensor(
            slice_distance, device=current_probs.device, dtype=current_probs.dtype
        )
        while distance.ndim < confidence.ndim:
            distance = distance.unsqueeze(-1)
        allowed_distance = torch.floor(
            self.max_distance * (1.0 - uncertainty)
        ).clamp_min(0)
        distance_gate = distance <= allowed_distance
        reliable = (
            (confidence >= self.soft_threshold)
            & (consistency >= self.soft_threshold)
            & distance_gate
            & class_agreement
        )
        hard_mask = (
            reliable
            & (confidence >= self.hard_threshold)
            & (disagreement <= 1.0 - self.hard_threshold)
        )
        soft_mask = reliable & ~hard_mask

        # Class correction is only allowed when the current prediction is
        # genuinely uncertain and the neighbour is independently decisive.
        # The existing thresholds provide the fixed margin: no new sweep or
        # test-set-dependent parameter is introduced here.
        neighbor_margin = torch.topk(neighbor_probs, k=2, dim=1).values
        neighbor_margin = neighbor_margin[:, 0] - neighbor_margin[:, 1]
        class_correction = (
            ~class_agreement
            & (confidence < self.soft_threshold)
            & (neighbor_confidence >= self.hard_threshold)
            & (neighbor_margin >= self.hard_threshold - self.soft_threshold)
            & distance_gate
        )

        propagated = current_probs.clone()
        propagated = torch.where(soft_mask[:, None], neighbor_probs, propagated)
        propagated = torch.where(
            (hard_mask | class_correction)[:, None], neighbor_probs.detach(), propagated
        )
        # A decisive neighbour is a low-uncertainty propagation target even
        # when its class differs from the current low-confidence argmax.
        uncertainty = torch.where(
            class_correction,
            (1.0 - neighbor_confidence).clamp(0, 1),
            uncertainty,
        )
        return {
            "propagated_probs": propagated,
            "confidence": confidence,
            "hard_mask": hard_mask,
            "soft_mask": soft_mask,
            "class_correction_mask": class_correction,
            "propagation_uncertainty": uncertainty,
            "allowed_distance": allowed_distance,
            "class_agreement": class_agreement,
        }


class MultiClassBoundaryNegotiation(nn.Module):
    """Keep ambiguous top-two class boundaries soft instead of forcing labels."""

    def __init__(self, margin: float = 0.10) -> None:
        super().__init__()
        if margin < 0:
            raise ValueError("margin must be non-negative")
        self.margin = margin

    def forward(self, class_probs: Tensor) -> dict[str, Tensor]:
        if class_probs.ndim not in (4, 5) or class_probs.shape[1] < 2:
            raise ValueError("class_probs must be [B,K,H,W] or [B,K,D,H,W] with K >= 2")
        values, indices = torch.topk(class_probs, k=2, dim=1)
        margin = values[:, 0] - values[:, 1]
        boundary = margin < self.margin
        negotiated = class_probs.clone()
        top_two = values / values.sum(dim=1, keepdim=True).clamp_min(1e-8)
        negotiated.zero_()
        negotiated.scatter_(1, indices, top_two)
        negotiated = torch.where(boundary[:, None], negotiated, class_probs)
        return {
            "negotiated_probs": negotiated,
            "boundary_mask": boundary,
            "margin": margin,
            "hard_labels": class_probs.argmax(dim=1),
        }


class InnovationResidualHead(nn.Module):
    """Learn a small decoder residual for the complete SPAR-Net path.

    This head makes the combined representation part of the optimized and
    exported prediction path. It is zero
    initialised on its first materialised forward, so a warm-start checkpoint
    retains the exact baseline function while subsequent scribble supervision
    can learn a residual that is also available on unannotated slices.
    """

    def __init__(
        self, num_classes: int, scale: float = 0.5, hidden_channels: int = 32
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(
                "num_classes must include background and foreground classes"
            )
        if scale <= 0:
            raise ValueError("scale must be positive")
        if hidden_channels < 8 or hidden_channels % 8:
            raise ValueError("hidden_channels must be a positive multiple of 8")
        self.num_classes = int(num_classes)
        self.hidden_channels = int(hidden_channels)
        self.scale = float(scale)
        # The residual needs local spatial context to repair thin structures and
        # isolated boundary outliers.  The final projection is zero-initialised
        # so the warm-start function is exactly the original backbone.
        self.spatial_2d = nn.LazyConv2d(self.hidden_channels, kernel_size=3, padding=1)
        self.norm_2d = nn.GroupNorm(8, self.hidden_channels)
        self.projection_2d = nn.Conv2d(self.hidden_channels, num_classes, kernel_size=1)
        self._zero_initialise(self.projection_2d)
        # Do not register an uninitialised 3D Lazy parameter on the normal 2D
        # training path.  Gradient audits legitimately reject such parameters
        # before they receive a 3D forward.  A 3D projection is materialised
        # only when a standalone 3D caller actually supplies 5D features.
        self.spatial_3d: nn.Conv3d | None = None
        self.norm_3d: nn.GroupNorm | None = None
        self.projection_3d: nn.Conv3d | None = None

    @staticmethod
    def _zero_initialise(layer: nn.Module) -> None:
        with torch.no_grad():
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, features: Tensor, output_size: tuple[int, ...]) -> Tensor:
        if features.ndim == 4:
            residual = self.spatial_2d(features)
            residual = F.gelu(self.norm_2d(residual))
            residual = self.projection_2d(residual)
            residual = F.interpolate(
                residual, size=output_size, mode="bilinear", align_corners=False
            )
        elif features.ndim == 5:
            if self.spatial_3d is None:
                self.spatial_3d = nn.Conv3d(
                    features.shape[1], self.hidden_channels, kernel_size=3, padding=1
                ).to(device=features.device, dtype=features.dtype)
                self.norm_3d = nn.GroupNorm(8, self.hidden_channels).to(
                    device=features.device, dtype=features.dtype
                )
                self.projection_3d = nn.Conv3d(
                    self.hidden_channels, self.num_classes, kernel_size=1
                ).to(device=features.device, dtype=features.dtype)
                self._zero_initialise(self.projection_3d)
            assert self.norm_3d is not None and self.projection_3d is not None
            residual = self.spatial_3d(features)
            residual = F.gelu(self.norm_3d(residual))
            residual = self.projection_3d(residual)
            residual = F.interpolate(
                residual, size=output_size, mode="trilinear", align_corners=False
            )
        else:
            raise ValueError(
                f"features must be [B,C,H,W] or [B,C,D,H,W], got {tuple(features.shape)}"
            )
        return residual * self.scale


class InnovationModules(nn.Module):
    """Compose the three modules while preserving explicit ablation switches."""

    def __init__(
        self,
        num_classes: int,
        semantic_region: bool = True,
        cross_slice_propagation: bool = True,
        class_competition: bool = True,
        semantic_anchors: int = 1,
        semantic_scale: float = 1.0,
        hard_confidence: float = 0.90,
        soft_confidence: float = 0.60,
        max_propagation_distance: int = 3,
        competition_margin: float = 0.10,
        ignore_index: int = 255,
        allow_unanchored_inference: bool = False,
        allow_neighbor_only_inference: bool = False,
    ) -> None:
        super().__init__()
        self.use_semantic_region = semantic_region
        self.use_cross_slice_propagation = cross_slice_propagation
        self.use_class_competition = class_competition
        self.allow_unanchored_inference = bool(allow_unanchored_inference)
        self.allow_neighbor_only_inference = bool(allow_neighbor_only_inference)
        self.semantic = AnisotropicSemanticRegion(
            num_classes=num_classes,
            max_anchors=semantic_anchors,
            scale=semantic_scale,
            ignore_index=ignore_index,
        )
        self.propagation = UncertaintyAwareSlicePropagation(
            hard_threshold=hard_confidence,
            soft_threshold=soft_confidence,
            max_distance=max_propagation_distance,
        )
        self.competition = MultiClassBoundaryNegotiation(margin=competition_margin)
        # Keep the residual exclusively on the complete model path.  This
        # preserves the meaning of explicit component removals and prevents a
        # no-innovation control from silently gaining a new prediction head.
        self.use_output_refinement = bool(
            semantic_region and cross_slice_propagation and class_competition
        )
        self.output_refinement = (
            InnovationResidualHead(num_classes=num_classes)
            if self.use_output_refinement
            else nn.Identity()
        )

    def forward(
        self,
        features: Tensor,
        scribbles: Tensor,
        current_probs: Tensor,
        neighbor_probs: Tensor | None = None,
        augmented_probs: Tensor | None = None,
        slice_distance: int | Tensor = 1,
        neighbor_foreground_anchor: Tensor | None = None,
    ) -> dict[str, Tensor]:
        output_residual = (
            self.output_refinement(features, tuple(current_probs.shape[2:]))
            if self.use_output_refinement
            else torch.zeros_like(current_probs)
        )
        # A 3-D training caller may expose a real foreground scribble on the
        # preceding plane. Keep its one-hot teacher separate from the model
        # confidence gates so sparse anchors cannot be silently discarded.
        anchor_teacher_mask = torch.zeros_like(current_probs[:, 0], dtype=torch.bool)
        anchor_teacher_probs = torch.zeros_like(current_probs)
        if self.use_semantic_region:
            region = self.semantic(features, scribbles)
            anchor_valid = region["anchor_valid"]
            # Background scribbles are overwhelmingly dominant in the
            # prostate protocol. They are supervised by the base loss, but
            # must not activate the semantic pseudo-target or turn the
            # semantic regularizer into a background prior. The innovation
            # path is therefore anchored by foreground classes only.
            foreground_anchor_valid = anchor_valid.clone()
            foreground_anchor_valid[:, 0] = False
            anchor_complete = foreground_anchor_valid[:, 1:].all(dim=1)
            anchor_any = foreground_anchor_valid[:, 1:].any(dim=1)
            # Complete anchors remain the only default evaluation path. During
            # training, however, a sparse slice with one foreground anchor is
            # valid evidence and must not silently bypass this module.
            region_active = anchor_complete
            if self.training:
                semantic_active = anchor_any
            elif self.allow_unanchored_inference:
                semantic_active = torch.ones_like(region_active)
            else:
                semantic_active = region_active

            # Product-of-experts guidance. Only anchored classes receive a
            # centered feature-affinity correction; unanchored classes retain
            # their backbone log-probability. Centering is important for a
            # single-class scribble: it creates a spatial affinity target
            # without turning that class into an all-image hard label.
            scores = region["region_scores"].detach()
            valid_spatial = _class_spatial_mask(foreground_anchor_valid, scores)
            valid_count = valid_spatial.flatten(2).sum(dim=2, keepdim=True).clamp_min(1)
            score_mean = (
                scores.masked_fill(~valid_spatial, 0.0)
                .flatten(2)
                .sum(dim=2, keepdim=True)
                / valid_count
            )
            centered_scores = (scores.flatten(2) - score_mean).view_as(scores)
            centered_scores = centered_scores.masked_fill(~valid_spatial, 0.0).clamp(
                -4.0, 4.0
            )
            semantic_logits = (
                torch.log(current_probs.clamp_min(1e-6)) + 0.25 * centered_scores
            )
            semantic_candidate = torch.softmax(semantic_logits, dim=1)
            class_probs = torch.where(
                _batch_mask(semantic_active, current_probs),
                semantic_candidate,
                current_probs,
            )
            semantic_target = class_probs
            semantic_confidence = (
                region["anchor_affinity"][:, 1:].detach().max(dim=1).values
            )
            labels = _resize_labels(_as_label_map(scribbles), current_probs.shape[2:])
            semantic_region_mask = (
                _spatial_batch_mask(semantic_active, current_probs)
                & labels.eq(self.semantic.ignore_index)
                & semantic_confidence.ge(0.45)
            )
        else:
            region = {
                "region_probs": current_probs,
                "region_uncertainty": 1.0 - current_probs.max(dim=1).values,
                "anchor_valid": torch.ones(
                    current_probs.shape[:2],
                    dtype=torch.bool,
                    device=current_probs.device,
                ),
            }
            class_probs = current_probs
            # The ablation switches are independent: removing semantic
            # reweighting must not also disable propagation and competition.
            semantic_active = torch.ones(
                current_probs.shape[0], dtype=torch.bool, device=current_probs.device
            )
            semantic_target = current_probs
            semantic_confidence = torch.zeros_like(current_probs[:, 0])
            semantic_region_mask = torch.zeros_like(
                current_probs[:, 0], dtype=torch.bool
            )

        # In evaluation, a blank/partial scribble slice has no semantic
        # anchor.  The opt-in neighbour-only path can still use a trusted
        # adjacent prediction, but only at pixels whose neighbour confidence
        # clears the existing propagation threshold.  With no neighbour (the
        # first slice) the gate is identically false and the backbone output
        # is preserved exactly.
        if (
            self.allow_neighbor_only_inference
            and not self.training
            and not semantic_active.all()
            and neighbor_probs is not None
        ):
            neighbor_trusted = (
                neighbor_probs.max(dim=1).values >= self.propagation.soft_threshold
            )
        else:
            neighbor_trusted = torch.zeros_like(current_probs[:, 0], dtype=torch.bool)
        if self.training:
            # A training slice may be blank while its adjacent slice carries a
            # real foreground scribble anchor. Keep the propagation module
            # available in that case; the explicit foreground mask below
            # still prevents background self-training.
            downstream_gate = torch.ones_like(current_probs[:, 0], dtype=torch.bool)
        else:
            downstream_gate = (
                _spatial_batch_mask(semantic_active, current_probs) | neighbor_trusted
            )

        if self.use_cross_slice_propagation:
            # For direct 3-D training there is no external neighbour stream.
            # Use adjacent planes from the same volume as detached teachers so
            # propagation and boundary negotiation are active during training,
            # while keeping inference free of neighbour-only shortcuts.
            if neighbor_probs is None and self.training and current_probs.ndim == 5:
                # A standalone 3-D caller must provide a foreground anchor
                # gate.  Use the current class probabilities as the teacher
                # when that gate exists so the propagated distribution keeps
                # the background class; the old semantic-region roll is kept
                # only for legacy callers that do not expose an anchor.
                detached = (
                    class_probs.detach()
                    if neighbor_foreground_anchor is not None
                    else (
                        region["region_probs"].detach()
                        if self.use_semantic_region
                        else class_probs.detach()
                    )
                )
                neighbor_probs = detached.roll(shifts=1, dims=2).clone()
                augmented_probs = detached.roll(shifts=-1, dims=2).clone()
                neighbor_probs[:, :, 0] = detached[:, :, 0]
                augmented_probs[:, :, -1] = detached[:, :, -1]
                # At an explicitly supplied foreground anchor, the source
                # plane's scribble class is a valid high-confidence teacher.
                # Inject only the preceding plane and only foreground labels;
                # unknown/background voxels remain model-derived.
                if neighbor_foreground_anchor is not None:
                    labels = _resize_labels(
                        _as_label_map(scribbles), current_probs.shape[2:]
                    )
                    source_labels = labels.roll(shifts=1, dims=1).clone()
                    source_labels[:, 0] = self.semantic.ignore_index
                    source_foreground = source_labels.ne(
                        self.semantic.ignore_index
                    ) & source_labels.ne(0)
                    source_one_hot = (
                        F.one_hot(
                            source_labels.clamp_min(0).clamp_max(
                                current_probs.shape[1] - 1
                            ),
                            num_classes=current_probs.shape[1],
                        )
                        .movedim(-1, 1)
                        .to(dtype=neighbor_probs.dtype)
                    )
                    anchor_teacher_mask = source_foreground
                    anchor_teacher_probs = source_one_hot
                    neighbor_probs = torch.where(
                        source_foreground[:, None], source_one_hot, neighbor_probs
                    )
            propagation = self.propagation(
                class_probs, neighbor_probs, augmented_probs, slice_distance
            )
            # The exact foreground scribble anchor is an accepted training
            # teacher even when the current prediction disagrees or is too
            # uncertain for the ordinary propagation gate. This remains
            # spatially anchored and never includes background pixels.
            anchor_teacher_mask = anchor_teacher_mask & downstream_gate
            propagation["class_correction_mask"] = (
                propagation["class_correction_mask"] | anchor_teacher_mask
            )
            propagation["propagated_probs"] = torch.where(
                anchor_teacher_mask[:, None],
                anchor_teacher_probs.detach(),
                propagation["propagated_probs"],
            )
            class_probs = torch.where(
                downstream_gate[:, None],
                propagation["propagated_probs"],
                class_probs,
            )
            propagation["hard_mask"] = propagation["hard_mask"] & downstream_gate
            propagation["soft_mask"] = propagation["soft_mask"] & downstream_gate
            propagation["class_correction_mask"] = (
                propagation["class_correction_mask"] & downstream_gate
            )
            propagation["propagation_uncertainty"] = torch.where(
                downstream_gate,
                propagation["propagation_uncertainty"],
                torch.zeros_like(propagation["propagation_uncertainty"]),
            )
        else:
            confidence = class_probs.max(dim=1).values
            propagation = {
                "propagated_probs": class_probs,
                "confidence": confidence,
                "hard_mask": torch.zeros_like(confidence, dtype=torch.bool),
                "soft_mask": torch.zeros_like(confidence, dtype=torch.bool),
                "class_correction_mask": torch.zeros_like(confidence, dtype=torch.bool),
                "propagation_uncertainty": 1.0 - confidence,
                "allowed_distance": torch.zeros_like(confidence),
            }

        # In the neighbour-only evaluation path, boundary negotiation is
        # downstream of an accepted propagation target.  Mere neighbour
        # presence or confidence is insufficient: if consistency rejects the
        # propagation pixel, keep the raw current probability unchanged.
        anchor_gate = None
        anchor_correction = torch.zeros_like(current_probs[:, 0], dtype=torch.bool)
        neighbor_teacher_confidence = torch.zeros_like(current_probs[:, 0])
        if neighbor_foreground_anchor is not None:
            anchor_gate = torch.as_tensor(
                neighbor_foreground_anchor,
                device=current_probs.device,
                dtype=torch.bool,
            )
            if anchor_gate.ndim == 1:
                anchor_gate = _spatial_batch_mask(anchor_gate, current_probs)
            elif anchor_gate.shape != current_probs.shape[:1] + current_probs.shape[2:]:
                raise ValueError(
                    "neighbor_foreground_anchor must be [B], or [B,*spatial] matching current_probs"
                )
            if neighbor_probs is not None:
                # A known foreground scribble is allowed to correct a
                # high-confidence background prediction at the adjacent
                # target voxel. This is still spatially anchored and bounded
                # to the registered one-neighbour distance.
                distance = torch.as_tensor(
                    slice_distance,
                    device=current_probs.device,
                    dtype=current_probs.dtype,
                )
                while distance.ndim < current_probs.ndim - 1:
                    distance = distance.unsqueeze(-1)
                neighbor_teacher_confidence = neighbor_probs.max(dim=1).values
                anchor_correction = (
                    anchor_gate
                    & neighbor_probs.argmax(dim=1).ne(0)
                    & neighbor_probs.max(dim=1).values.ge(
                        self.propagation.hard_threshold
                    )
                    & (distance <= self.propagation.max_distance)
                    & ~propagation.get(
                        "class_agreement", torch.ones_like(anchor_gate)
                    ).bool()
                )
                propagation["class_correction_mask"] = (
                    propagation["class_correction_mask"] | anchor_correction
                )
                propagation["propagated_probs"] = torch.where(
                    anchor_correction[:, None],
                    neighbor_probs.detach(),
                    propagation["propagated_probs"],
                )
            neighbor_teacher_confidence = torch.where(
                anchor_teacher_mask,
                torch.ones_like(neighbor_teacher_confidence),
                neighbor_teacher_confidence,
            )

        accepted_neighbor = (
            propagation["hard_mask"]
            | propagation["soft_mask"]
            | propagation["class_correction_mask"]
        )
        # A neighbouring slice is useful as a training teacher only when it
        # was accepted by the confidence/consistency gates and its target is
        # a foreground class. Background occupies most pixels in the
        # prostate protocol; allowing those pixels into self-training turns
        # the regularizer into a background prior and suppresses foreground.
        foreground_propagation = accepted_neighbor & propagation[
            "propagated_probs"
        ].argmax(dim=1).ne(0)
        if neighbor_foreground_anchor is not None:
            anchor = torch.as_tensor(
                neighbor_foreground_anchor,
                device=current_probs.device,
                dtype=torch.bool,
            )
            if anchor.ndim == 1:
                if anchor.shape[0] != current_probs.shape[0]:
                    raise ValueError(
                        "neighbor_foreground_anchor batch dimension is invalid"
                    )
                anchor = _spatial_batch_mask(anchor, current_probs)
            elif anchor.shape != current_probs.shape[:1] + current_probs.shape[2:]:
                raise ValueError(
                    "neighbor_foreground_anchor must be [B], or [B,*spatial] matching current_probs"
                )
            foreground_propagation = foreground_propagation & anchor
        # Boundary negotiation is downstream of accepted foreground
        # propagation only. Semantic anchors have a separate soft loss and
        # must not globally rewrite class boundaries.
        competition_gate = foreground_propagation

        if self.use_class_competition:
            competition = self.competition(class_probs)
            class_probs = torch.where(
                competition_gate[:, None],
                competition["negotiated_probs"],
                class_probs,
            )
            # A foreground anchor that corrects the current class is itself a
            # real multi-class boundary event, even when the propagated
            # one-hot teacher has a large top-two margin. Keep it in the
            # boundary loss so negotiation receives a gradient on sparse
            # scribble data instead of silently reporting zero activation.
            teacher_disagreement = competition_gate & propagation[
                "propagated_probs"
            ].argmax(dim=1).ne(current_probs.argmax(dim=1))
            competition["boundary_mask"] = (
                competition["boundary_mask"] | teacher_disagreement
            ) & competition_gate
        else:
            competition = {
                "negotiated_probs": class_probs,
                "boundary_mask": torch.zeros_like(class_probs[:, 0], dtype=torch.bool),
                "margin": torch.ones_like(class_probs[:, 0]),
                "hard_labels": class_probs.argmax(dim=1),
            }

        region_uncertainty = torch.where(
            _spatial_batch_mask(
                region_active if self.use_semantic_region else semantic_active,
                current_probs,
            ),
            region["region_uncertainty"],
            torch.zeros_like(region["region_uncertainty"]),
        )
        uncertain = (
            (region_uncertainty > 0.5)
            | propagation["propagation_uncertainty"].gt(0.5)
            | competition["boundary_mask"]
        )
        # Accepted semantic/propagation targets are allowed to guide the
        # training output directly.  The mask is zero on unanchored inference
        # slices; the learned residual head above remains the only global
        # inference correction and is not a pseudo-label path.
        guidance_mask = semantic_region_mask | foreground_propagation
        guidance_delta = (
            torch.log(class_probs.clamp_min(1e-6))
            - torch.log(current_probs.clamp_min(1e-6))
        ).detach()
        guidance_delta = (
            guidance_delta * guidance_mask[:, None].to(guidance_delta.dtype) * 0.5
        )
        return {
            "soft_targets": class_probs,
            "innovation_residual": output_residual,
            "innovation_guidance": guidance_delta,
            "innovation_guidance_mask": guidance_mask,
            "uncertain_mask": uncertain,
            "region_probs": region["region_probs"],
            "semantic_region_target": semantic_target,
            "semantic_region_mask": semantic_region_mask,
            "semantic_region_confidence": semantic_confidence,
            "region_uncertainty": region_uncertainty,
            "semantic_active": semantic_active,
            "neighbor_inference_active": accepted_neighbor,
            "propagation_hard_mask": propagation["hard_mask"],
            "propagation_soft_mask": propagation["soft_mask"],
            "class_correction_mask": propagation["class_correction_mask"],
            "foreground_propagation_mask": foreground_propagation,
            "neighbor_foreground_anchor_mask": (
                anchor_gate
                if anchor_gate is not None
                else torch.zeros_like(current_probs[:, 0], dtype=torch.bool)
            ),
            "anchor_teacher_mask": anchor_teacher_mask,
            "anchor_correction_mask": anchor_correction,
            "neighbor_teacher_confidence": neighbor_teacher_confidence,
            "propagation_uncertainty": propagation["propagation_uncertainty"],
            "boundary_mask": competition["boundary_mask"],
            "boundary_margin": competition["margin"],
            "hard_labels": competition["hard_labels"],
        }
