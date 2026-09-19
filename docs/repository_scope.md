# Release Scope

This repository is code-first and contains the stable SPAR-Net method,
lightweight tests, manuscript result snapshots, and reproduction notes.

## Included

```text
README.md
requirements.txt
pyproject.toml
spar_net/
examples/train_step.py
tests/test_core.py
results/metrics.json
results/ablation.json
results/figures/framework.png
docs/
```

## Excluded

```text
raw datasets and generated preprocessing caches
third-party repositories and pretrained weights
checkpoints and full prediction arrays
private paths, credentials, SSH configuration, and GPU queues
historical Rxx launchers, rejected candidates, and temporary audits
paper source, submission packages, and build caches
```

Public filenames use stable semantic names. Local dates, revision markers, and
machine-specific experiment namespaces are not part of the release.

No license is included until all authors confirm the intended terms.
