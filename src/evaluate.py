from __future__ import annotations

import numpy as np


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    """Compute Dice similarity coefficient for binary masks."""
    pred = prediction.astype(bool)
    true = target.astype(bool)

    intersection = np.logical_and(pred, true).sum()
    return (2.0 * intersection) / (pred.sum() + true.sum() + 1e-8)


def iou_score(prediction: np.ndarray, target: np.ndarray) -> float:
    """Compute IoU for binary masks."""
    pred = prediction.astype(bool)
    true = target.astype(bool)

    intersection = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    return intersection / (union + 1e-8)
