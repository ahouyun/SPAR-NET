# Reproducibility Protocol

The manuscript protocol uses ACDC fold 1 with 80 training and 20 held-out
cases, and MSCMRseg with 25 training, 5 validation, and 15 test subjects.
Validation data select checkpoints. Test annotations are read only during the
final evaluation.

The released defaults are:

```text
ignore index: 255
hard confidence: 0.90
soft confidence: 0.60
maximum propagation distance: 3
semantic scale: 1.0
semantic anchors: 1
competition margin: 0.10
boundary loss weight: 0.25
semantic loss weight: 0.05
```

For a new run, record the dataset archive hashes, generated split hashes,
scribble encoding, Python and PyTorch versions, device, random seed, complete
command line, checkpoint hash, and prediction hash. Report Dice separately from
HD/HD95, and keep the physical spacing convention with each distance result.

The public package contains the method and objective. Dataset acquisition,
third-party backbone preparation, and infrastructure-specific launch queues are
outside the release boundary.
