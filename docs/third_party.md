# Third-Party Components

SPAR-Net accepts an arbitrary segmentation backbone that exposes logits and a
decoder feature map. Third-party model source and pretrained weights are not
vendored in this repository.

`WeakMambaFeatureBackbone` is an optional compatibility adapter for the public
Weak-Mamba-UNet implementation. It reads the final decoder representation via
the model's `mamba_unet.norm_up` hook and returns a standard `{logits, features}`
dictionary. Users must obtain that repository and its weights under the
upstream terms.

The Gated-CRF spatial-weight helper is implemented locally as a small,
dependency-free operator. It does not include code copied from another
repository.
