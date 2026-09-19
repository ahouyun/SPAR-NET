"""Case-level segmentation metrics shared by validation and final evaluation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def binary_metric_pair(
    prediction: np.ndarray,
    target: np.ndarray,
    spacing: tuple[float, ...],
) -> tuple[float, float]:
    """Return Dice and HD95 for one binary class in one case.

    Empty-mask behavior is explicit so validation cannot silently drop a failed
    class: both empty is a perfect match, while exactly one empty is Dice 0 and
    infinite HD95.
    """

    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {pred.shape} != {truth.shape}"
        )
    if not pred.any() and not truth.any():
        return 1.0, 0.0
    if not pred.any() or not truth.any():
        return 0.0, float("inf")
    from medpy import metric

    dice = float(metric.binary.dc(pred, truth))
    hd95 = float(
        metric.binary.hd95(pred, truth, voxelspacing=tuple(float(v) for v in spacing))
    )
    return dice, hd95


def case_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    class_ids: Iterable[int],
    spacing: tuple[float, ...],
) -> dict[str, float]:
    """Compute per-class and macro metrics for one complete case."""

    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {prediction.shape} != {target.shape}"
        )
    row: dict[str, float] = {}
    dice_values: list[float] = []
    hd95_values: list[float] = []
    for class_id in class_ids:
        dice, hd95 = binary_metric_pair(
            prediction == class_id, target == class_id, spacing
        )
        row[f"dice_{class_id}"] = dice
        row[f"hd95_{class_id}"] = hd95
        dice_values.append(dice)
        hd95_values.append(hd95)
    if not dice_values:
        raise ValueError("class_ids must not be empty")
    row["dice_avg"] = float(np.mean(dice_values))
    row["hd95_avg"] = float(np.mean(hd95_values))
    return row


def summarize_case_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Average already case-level rows without dropping non-finite failures."""

    if not rows:
        raise ValueError("cannot summarize an empty case list")
    summary: dict[str, float] = {}
    for key in rows[0]:
        values = np.asarray([float(row[key]) for row in rows], dtype=float)
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary
