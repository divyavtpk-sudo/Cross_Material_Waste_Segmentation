"""Unit tests for closed-set segmentation and open-set evaluation metrics."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import OpenSetMetrics, SegmentationMetrics


def test_segmentation_metrics_exact_and_ignore() -> None:
    metrics = SegmentationMetrics(num_classes=3, ignore_index=255)
    targets = np.array(
        [
            [0, 0, 1, 1],
            [2, 2, 255, 255],
        ],
        dtype=np.int64,
    )
    preds = np.array(
        [
            [0, 0, 1, 2],
            [2, 2, 0, 1],
        ],
        dtype=np.int64,
    )
    metrics.update(preds, targets)
    res = metrics.compute()

    # Class 0: TP=2, FP=0, FN=0 -> IoU=1.0
    # Class 1: TP=1, FP=0, FN=1 -> IoU=0.5
    # Class 2: TP=2, FP=1, FN=0 -> IoU=2/3
    assert res["per_class_iou"][0] == pytest.approx(1.0)
    assert res["per_class_iou"][1] == pytest.approx(0.5)
    assert res["per_class_iou"][2] == pytest.approx(2.0 / 3.0)
    assert res["miou"] == pytest.approx((1.0 + 0.5 + 2.0 / 3.0) / 3.0)
    assert res["pixel_accuracy"] == pytest.approx(5.0 / 6.0)


def test_open_set_metrics_separation_and_ece() -> None:
    # Perfect separation between known (0) and unknown (1)
    is_unknown = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95], dtype=np.float64)

    auroc = OpenSetMetrics.compute_auroc(scores, is_unknown)
    aupr = OpenSetMetrics.compute_aupr(scores, is_unknown)
    fpr95, thresh = OpenSetMetrics.compute_fpr_at_tpr(scores, is_unknown, target_tpr=0.95)

    assert auroc == pytest.approx(1.0)
    assert aupr == pytest.approx(1.0)
    assert fpr95 == pytest.approx(0.0)
    assert thresh == pytest.approx(0.8)

    # Calibration error: 2 samples confident at 0.9, 1 right and 1 wrong -> ECE = |0.5 - 0.9| = 0.4
    probs = np.array([[0.9, 0.1], [0.9, 0.1]], dtype=np.float64)
    targets = np.array([0, 1], dtype=np.int64)
    ece = OpenSetMetrics.compute_ece(probs, targets, n_bins=10)
    assert ece == pytest.approx(0.4)


def test_ignore_255_excluded_and_background_5_known() -> None:
    # Known classes 0..5 (including 5=Background), Unknown=254, Ignore=255
    # Give 255 pixels adversarial scores; metrics must ignore them completely.
    targets = np.array([0, 5, 5, 254, 254, 255, 255], dtype=np.int64)
    scores = np.array([0.1, 0.15, 0.2, 0.9, 0.95, 0.0, 1.0], dtype=np.float64)
    probs = np.zeros((7, 6), dtype=np.float64)
    probs[0, 0] = 0.95
    probs[1, 5] = 0.95
    probs[2, 5] = 0.95
    probs[3:, 0] = 1.0 / 6.0

    res = OpenSetMetrics.evaluate_open_set(
        probs=probs,
        unknown_scores=scores,
        targets=targets,
        num_classes=6,
        unknown_index=254,
        ignore_index=255,
        n_bins=5,
    )
    assert res["auroc"] == pytest.approx(1.0)
    assert res["aupr"] == pytest.approx(1.0)
    assert res["fpr_at_95tpr"] == pytest.approx(0.0)

    # Compare against array without 255 rows -> must match identically
    res_no_ign = OpenSetMetrics.evaluate_open_set(
        probs=probs[:5],
        unknown_scores=scores[:5],
        targets=targets[:5],
        num_classes=6,
        unknown_index=254,
        ignore_index=255,
        n_bins=5,
    )
    assert res["auroc"] == pytest.approx(res_no_ign["auroc"])
    assert res["ece"] == pytest.approx(res_no_ign["ece"])


def test_unknown_iou_and_false_rejection_rate() -> None:
    # 4 known pixels (classes 0..5), 2 unknown pixels (254), 1 ignore pixel (255)
    targets = np.array([0, 1, 2, 5, 254, 254, 255], dtype=np.int64)
    # Threshold 0.5: 1 known pixel (idx 3) falsely rejected (FP=1), both unknowns caught (TP=2)
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.99], dtype=np.float64)
    probs = np.ones((7, 6), dtype=np.float64) / 6.0

    res = OpenSetMetrics.evaluate_open_set(
        probs=probs,
        unknown_scores=scores,
        targets=targets,
        num_classes=6,
        unknown_index=254,
        ignore_index=255,
        unknown_threshold=0.5,
    )
    # TP=2, FP=1, FN=0 -> unknown_iou = 2/3; 1 of 4 knowns falsely rejected -> FRR = 0.25
    assert res["unknown_iou"] == pytest.approx(2.0 / 3.0)
    assert res["false_rejection_rate"] == pytest.approx(0.25)
    assert res["unknown_recall"] == pytest.approx(1.0)
    assert res["unknown_precision"] == pytest.approx(2.0 / 3.0)
