"""Threshold calibration utilities for a binary tumor probability map.

The single foreground class has one scalar threshold. Callers must supply
probabilities from an inner-training validation split, never the outer OOF fold.
"""
import numpy as np


def select_tumor_threshold(probability_volumes, reference_volumes,
                           thresholds=None):
    if len(probability_volumes) != len(reference_volumes) or not probability_volumes:
        raise ValueError("Need equally sized, non-empty probability and reference lists")
    thresholds = np.asarray(thresholds if thresholds is not None else
                            np.arange(.1, .901, .01), dtype=float)
    best_threshold, best_score = None, -1.0
    for threshold in thresholds:
        scores = []
        for prob, ref in zip(probability_volumes, reference_volumes):
            prob, ref = np.asarray(prob), np.asarray(ref).astype(bool)
            if prob.shape != ref.shape:
                raise ValueError(f"Shape mismatch: probability={prob.shape}, reference={ref.shape}")
            pred = prob >= threshold
            denom = pred.sum() + ref.sum()
            scores.append(1.0 if denom == 0 else 2.0 * np.logical_and(pred, ref).sum() / denom)
        score = float(np.mean(scores))
        if score > best_score:
            best_threshold, best_score = float(threshold), score
    return {"tumor_threshold": best_threshold, "inner_validation_mean_dice": best_score,
            "n_calibration_patients": len(probability_volumes),
            "calibration_role": "inner_validation_only"}


def mean_probability_ensemble(probability_volumes_by_seed):
    """Average aligned seed probabilities; does not threshold or alter geometry."""
    if len(probability_volumes_by_seed) < 2:
        raise ValueError("An ensemble requires at least two seed predictions")
    arrays = [np.asarray(p, dtype=np.float32) for p in probability_volumes_by_seed]
    if any(a.shape != arrays[0].shape for a in arrays[1:]):
        raise ValueError("Seed predictions must have identical patient volume shapes")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Non-finite probability values found")
    return np.mean(np.stack(arrays), axis=0, dtype=np.float32)
