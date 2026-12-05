# Appendix

## Figure 1 slice labels

The two input panels in [Fig. 1](../results/figures/framework.png) should be read as follows.

| Panel | Label |
| --- | --- |
| Current-slice branch | Current slice `x_t` |
| Adjacent-slice branch | Neighboring slice `x_n` from the same cardiac volume |

The thumbnails illustrate the workflow. In the experiments, both inputs are
short-axis cardiac MR slices from the same subject and cardiac phase. The
cross-slice propagation gate uses the neighboring prediction within that
volume. We evaluate ACDC and MSCMRseg separately.

In the final manuscript, we will replace Fig. 1 with a corrected version that
shows the current and neighboring slices within the same cardiac volume.
