# Appendix: corrected framework figure

![SPAR-Net training schematic with two illustrated short-axis slices from one cardiac volume](../results/figures/framework.png)

**Revised Fig. 1.** The overview now uses a schematic of a short-axis cardiac
slice pair. The current slice and its neighbor belong to the same 3D cardiac
volume, from the same subject and cardiac phase. ACDC and MSCMRseg are evaluated
separately. The earlier overview showed brain MR images in the input panels
and gave the two slices different dataset labels. This schematic replaces
those panels. It illustrates the training procedure.

## Cross-slice propagation

The marked points show the same in-plane location in the two slices. The
ordinary gate can use the neighboring prediction when the two predictions
agree on the class and pass the confidence and consistency checks. The
corrective gate handles class disagreement when the current prediction is
uncertain and the neighbor has high confidence and a sufficient top-two class
margin. Slice distance also limits propagation. See the
[propagation gates](../spar_net/modules.py#L520-L575) and the
[within-volume neighbor selection](../spar_net/modules.py#L883-L905).

Same-location comparison assumes local anatomical correspondence. At the
base or apex, a structure can change shape or disappear between slices,
especially with large through-plane spacing. The gates screen prediction
evidence, and anatomical correspondence remains an assumption of the method.
To measure acceptance by slice level, report the fraction of unlabeled
target pixels accepted for foreground propagation on basal, mid-ventricular,
and apical slices. Use the final foreground-propagation mask after gating
and report the case count for each group.
