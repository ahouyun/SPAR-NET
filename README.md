# SPAR-Net

Official code release for **SPAR-Net: Scribble-Anchored Uncertainty-Aware
Propagation for Medical Image Segmentation**.

SPAR-Net turns sparse scribble annotations into structured supervision through
three complementary components:

- Scribble-Anchored Anisotropic Semantic Region models class-specific feature
  variation within a slice.
- Uncertainty-Aware Cross-Slice Propagation transfers only reliable foreground
  evidence from adjacent slices.
- Multi-Class Boundary Negotiation preserves competing foreground hypotheses at
  ambiguous interfaces.

![SPAR-Net training schematic with two illustrated short-axis slices from one cardiac volume](results/figures/framework.png)

The [GitHub appendix](docs/appendix.md) contains the revised Fig. 1 caption
and explains how the cross-slice propagation gates use neighboring slices.

## Repository layout

```text
spar_net/        Core modules, model wrapper, adapters, metrics, and utilities
examples/        Minimal backbone integration and optimization step
tests/           Lightweight unit tests
results/         Manuscript result snapshots and the framework figure
docs/            Data, reproduction, third-party, and release-scope notes
```

Raw datasets, checkpoints, full prediction arrays, third-party repositories,
and machine-specific experiment orchestration are intentionally excluded.

## Installation

Use Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
```

Optional metric and profiling dependencies are available through:

```bash
python -m pip install ".[evaluation,profiling]"
```

## Quick checks

From the repository root:

```bash
python -m unittest discover -s tests -p "test_*.py"
python -m compileall -q spar_net examples tests
python -m spar_net describe
python examples/train_step.py
```

## Backbone integration

A backbone should return class logits and, preferably, its decoder feature map.
The public wrapper accepts a dictionary with `logits` and `features`:

```python
from spar_net import build_spar_net, innovation_loss

model = build_spar_net(backbone, num_classes=4)
outputs = model(images, scribbles, neighbor_probs=neighbor_probs)
losses = innovation_loss(
    outputs,
    scribbles,
    semantic_weight=0.05,
    boundary_weight=0.25,
)
losses["loss"].backward()
```

`scribbles` uses integer class IDs and `255` for unlabeled pixels. The model
supports 2-D tensors and 3-D volumes. `neighbor_probs` is optional; without a
trusted adjacent prediction, cross-slice propagation remains inactive.

The compatibility adapter in `spar_net/adapters.py` exposes decoder features
from the public Weak-Mamba-UNet implementation without copying its source.
SPAR-Net itself remains backbone-neutral.

## Results

`results/metrics.json` records the manuscript snapshot for ACDC and MSCMRseg.
`results/ablation.json` records the component ablation. These files preserve
reported provenance and do not replace evaluation on a newly prepared runtime.

## Release status

No license is included yet. Add one after all authors confirm the intended
terms. See `docs/repository_scope.md` for the exact public boundary.
