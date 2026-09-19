# Data

The release does not redistribute medical images, dense masks, scribble
annotations, or derived preprocessing caches.

The manuscript evaluates SPAR-Net on ACDC and MSCMRseg. Obtain each dataset
from its official distributor and comply with its terms. Keep raw data outside
the repository. Record the source archive hash and the generated split files
for every reproduction.

The model expects:

- an image tensor shaped `[B, C, H, W]` or `[B, C, D, H, W]`;
- a scribble tensor containing class IDs and `255` at unlabeled pixels;
- an optional adjacent-slice probability tensor with the same class and spatial
  dimensions as the current prediction;
- physical voxel spacing when distance metrics are reported in millimeters.

Dataset loading and preprocessing are intentionally separated from the core
package because the official archives and scribble encodings have independent
redistribution constraints.
