"""Optional adapters for third-party segmentation backbones."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FrequencyResidualRefinement(nn.Module):
    """Zero-initialised spectral residual head for decoder-level refinement.

    The module is deliberately small and is not a copy of FreqConvMamba's
    whole architecture.  It tests the transferable hypothesis suggested by
    that baseline: a learnable frequency-domain residual may improve boundary
    localisation while the official Weak-Mamba backbone preserves its Dice
    behaviour.  The scalar gate starts at zero, so the initial function is
    exactly the released Weak-Mamba model.
    """

    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.spectral_mix = nn.Sequential(
            nn.Conv2d(2 * channels, 2 * channels, kernel_size=1, groups=2),
            nn.GELU(),
            nn.Conv2d(2 * channels, 2 * channels, kernel_size=1, groups=2),
        )
        self.spatial_fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, num_classes, kernel_size=1),
        )
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, features: Tensor, output_size: tuple[int, int]) -> Tensor:
        spectrum = torch.fft.rfft2(features, norm="ortho")
        packed = torch.cat([spectrum.real, spectrum.imag], dim=1)
        mixed = self.spectral_mix(packed)
        real, imaginary = mixed.chunk(2, dim=1)
        restored = torch.fft.irfft2(
            torch.complex(real, imaginary), s=features.shape[-2:], norm="ortho"
        )
        residual = self.spatial_fuse(restored)
        residual = F.interpolate(
            residual, size=output_size, mode="bilinear", align_corners=False
        )
        return self.gate * residual


class WeakMambaFeatureBackbone(nn.Module):
    """Expose ``VSSM.norm_up`` as a spatial feature map without editing the repo.

    ``MambaUnet`` returns only logits.  Its ``norm_up`` layer is the final
    decoder representation before the x4 upsampler and classifier, so the
    hook gives the innovation modules a real decoder feature map.
    """

    def __init__(
        self,
        model: nn.Module,
        num_classes: int | None = None,
        decoder_channels: int = 96,
        frequency_refinement: bool = False,
    ) -> None:
        super().__init__()
        if not hasattr(model, "mamba_unet") or not hasattr(model.mamba_unet, "norm_up"):
            raise TypeError(
                "Expected the official Weak-Mamba-UNet MambaUnet implementation"
            )
        self.model = model
        self._decoder_features: Tensor | None = None
        self._hook = model.mamba_unet.norm_up.register_forward_hook(
            self._capture_features
        )
        self.frequency_refinement = (
            FrequencyResidualRefinement(decoder_channels, num_classes)
            if frequency_refinement
            else None
        )

    def _capture_features(
        self, _module: nn.Module, _inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        if not isinstance(output, Tensor) or output.ndim != 4:
            raise RuntimeError("Weak-Mamba norm_up did not return [B,H,W,C] features")
        self._decoder_features = output.permute(0, 3, 1, 2).contiguous()

    def forward(
        self, images: Tensor, return_features: bool = False
    ) -> dict[str, Tensor]:
        self._decoder_features = None
        logits = self.model(images)
        if self._decoder_features is None:
            raise RuntimeError("Weak-Mamba decoder feature hook was not invoked")
        if self.frequency_refinement is not None:
            logits = logits + self.frequency_refinement(
                self._decoder_features, logits.shape[-2:]
            )
        return {"logits": logits, "features": self._decoder_features}
