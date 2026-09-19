"""Minimal SPAR-Net optimization step with a replaceable backbone."""

from __future__ import annotations

import torch
from torch import nn

from spar_net import build_spar_net, innovation_loss


class ToyBackbone(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Conv2d(1, 16, 3, padding=1)
        self.classifier = nn.Conv2d(16, num_classes, 1)

    def forward(self, images: torch.Tensor, return_features: bool = False):
        features = torch.relu(self.features(images))
        logits = self.classifier(features)
        if return_features:
            return {"logits": logits, "features": features}
        return logits


def main() -> None:
    torch.manual_seed(7)
    model = build_spar_net(ToyBackbone(), num_classes=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    images = torch.randn(2, 1, 64, 64)
    scribbles = torch.full((2, 64, 64), 255, dtype=torch.long)
    scribbles[:, 16:20, 16:20] = 1
    scribbles[:, 30:34, 30:34] = 2
    scribbles[:, 44:48, 44:48] = 3
    neighbor_probs = torch.softmax(torch.randn(2, 4, 64, 64), dim=1)

    outputs = model(images, scribbles, neighbor_probs=neighbor_probs)
    losses = innovation_loss(
        outputs,
        scribbles,
        semantic_weight=0.05,
        boundary_weight=0.25,
    )
    optimizer.zero_grad(set_to_none=True)
    losses["loss"].backward()
    optimizer.step()
    print(f"loss={float(losses['loss'].detach()):.6f}")


if __name__ == "__main__":
    main()
