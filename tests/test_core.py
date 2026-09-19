from __future__ import annotations

import unittest

import torch
from torch import nn

from spar_net import SPARConfig, build_spar_net, innovation_loss
from spar_net.ablation import ABLATION_VARIANTS, get_ablation
from spar_net.model import bound_regularizer_to_base_loss


class ToyBackbone(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, num_classes, 1)

    def forward(self, images: torch.Tensor, return_features: bool = False):
        features = torch.relu(self.features(images))
        logits = self.head(features)
        return {"logits": logits, "features": features} if return_features else logits


class ToyBackbone3D(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Conv3d(1, 8, 3, padding=1)
        self.head = nn.Conv3d(8, num_classes, 1)

    def forward(self, images: torch.Tensor, return_features: bool = False):
        features = torch.relu(self.features(images))
        logits = self.head(features)
        return {"logits": logits, "features": features} if return_features else logits


class SPARNetTests(unittest.TestCase):
    def test_config_rejects_inverted_thresholds(self):
        with self.assertRaises(ValueError):
            SPARConfig(soft_confidence=0.95, hard_confidence=0.90)

    def test_public_ablation_names_resolve(self):
        self.assertEqual(len(ABLATION_VARIANTS), 4)
        for variant in ABLATION_VARIANTS:
            self.assertEqual(get_ablation(variant.name), variant)

    def test_forward_loss_and_gradient(self):
        torch.manual_seed(3)
        model = build_spar_net(ToyBackbone(), num_classes=4)
        images = torch.randn(2, 1, 16, 16)
        scribbles = torch.full((2, 16, 16), 255, dtype=torch.long)
        scribbles[:, 2:4, 2:4] = 1
        scribbles[:, 7:9, 7:9] = 2
        scribbles[:, 12:14, 12:14] = 3
        neighbor = torch.softmax(torch.randn(2, 4, 16, 16), dim=1)

        outputs = model(images, scribbles, neighbor_probs=neighbor)
        self.assertEqual(tuple(outputs["logits"].shape), (2, 4, 16, 16))
        self.assertTrue(
            torch.allclose(
                outputs["pred_masks"].sum(1), torch.ones(2, 16, 16), atol=1e-5
            )
        )
        losses = innovation_loss(outputs, scribbles, semantic_weight=0.05)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        gradient = model.backbone.head.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_regularizer_bound(self):
        base = torch.tensor(2.0)
        regularizer = torch.tensor(10.0)
        bounded, scale = bound_regularizer_to_base_loss(base, regularizer, 0.1)
        self.assertAlmostEqual(float(bounded), 0.2, places=6)
        self.assertAlmostEqual(float(scale), 0.02, places=6)

    def test_volume_forward(self):
        torch.manual_seed(5)
        model = build_spar_net(ToyBackbone3D(), num_classes=4)
        images = torch.randn(1, 1, 4, 8, 8)
        scribbles = torch.full((1, 4, 8, 8), 255, dtype=torch.long)
        scribbles[:, :, 1:3, 1:3] = 1
        scribbles[:, :, 3:5, 3:5] = 2
        scribbles[:, :, 5:7, 5:7] = 3
        outputs = model(images, scribbles)
        self.assertEqual(tuple(outputs["logits"].shape), (1, 4, 4, 8, 8))
        self.assertTrue(torch.isfinite(outputs["logits"]).all())


if __name__ == "__main__":
    unittest.main()
