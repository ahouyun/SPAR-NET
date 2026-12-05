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

## Table 4 sweep

Table 4 summarizes 26 runs from an early sweep, with 13 settings per dataset.
Each run used 10,000 steps, batch size 2, and seed 42. The table describes
that setup. The models in Tables 1 and 2 followed the continuation schedules
below.

## Validation results and distance metrics

The ACDC Dice values of 0.91 in Table 1 and 0.92 in Table 3 come from different
checkpoints evaluated on the same eight validation subjects (16 volumes). A
recalculation using physical voxel spacing reproduced 6.08 mm HD and 1.95 mm
HD95 for the full model in Table 3. HD is the full Hausdorff distance, and
HD95 is its 95th-percentile counterpart. We computed both per volume and
foreground class, then averaged over classes and volumes.

| Dataset | Ablation | Dice without the module | Dice with the module | Distance without the module | Distance with the module |
| --- | --- | ---: | ---: | ---: | ---: |
| ACDC | Semantic anchoring | 0.92 | 0.92 | 6.45 mm HD | 6.08 mm HD |
| ACDC | Boundary negotiation | 0.92 | 0.92 | 1.99 mm HD95 | 1.95 mm HD95 |
| MSCMRseg | Semantic anchoring | 0.84 | 0.89 | 4.90 mm HD95 | 3.91 mm HD95 |
| MSCMRseg | Cross-slice propagation | 0.84 | 0.89 | 4.93 mm HD95 | 3.91 mm HD95 |
| MSCMRseg | Boundary negotiation | 0.89 | 0.89 | 3.88 mm HD95 | 3.91 mm HD95 |

## Training and checkpoint selection

SPAR-Net uses the Mamba branch of Weak-Mamba-UNet for evaluation. The
continuation runs used seed 2022. The table summarizes the settings for the
SPAR-Net rows in Tables 1 and 2.

| Setting | ACDC | MSCMRseg |
| --- | --- | --- |
| Initialization | Weak-Mamba-UNet checkpoint at step 50,800 | Weak-Mamba-UNet checkpoint at step 30,000 |
| Continuation | 9,200 updates, batch size 2 | 30,000 updates, batch size 8 |
| Base objective | Weak-Mamba-UNet's three-model cross-entropy and ensemble pseudo-Dice | Cross-entropy and partial Dice with fixed Gated-CRF, largest-component integrity, adjacent-slice low-frequency consistency, and class-balanced foreground anchor terms |
| Validation cohort | Eight subjects reserved from the ACDC fold-1 training partition | Five development validation subjects |
| Main checkpoint ranking criteria | Lower mean validation HD, then higher mean validation Dice | Higher validation LV Dice, then higher mean validation Dice |

## Baseline results by split

The SPAR-Net entries in Tables 1 and 2 report validation results. The table
below reports the separate comparison on the same 15 held-out MSCMRseg
subjects. Mean Dice is averaged over the three foreground classes and the
test subjects.

| Model | Held-out MSCMRseg mean foreground Dice |
| --- | ---: |
| SPAR-Net | 0.8637 |
| Weak-Mamba-UNet | 0.7792 |

The fully supervised U-Net result of 0.85 on ACDC comes from the published
ZScribbleSeg comparison in its Table 4, which used a different ACDC split.
The ACDC scribble adaptations of BCSI and FreqConvMamba completed the
scheduled 10,000 and 60,000 training steps, respectively.
