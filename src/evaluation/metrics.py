"""Closed-set segmentation, calibration, and open-set evaluation metrics (pure NumPy)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


class SegmentationMetrics:
    """Confusion-matrix accumulator for semantic segmentation metrics."""

    def __init__(self, num_classes: int = 7, ignore_index: int = 255) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.confusion_matrix.fill(0)

    def update(self, preds: Any, targets: Any) -> None:
        p = _to_numpy(preds).reshape(-1)
        t = _to_numpy(targets).reshape(-1)
        valid = (t != self.ignore_index) & (t >= 0) & (t < self.num_classes) & (p >= 0) & (p < self.num_classes)
        if not np.any(valid):
            return
        hist = np.bincount(
            self.num_classes * t[valid].astype(np.int64) + p[valid].astype(np.int64),
            minlength=self.num_classes ** 2,
        )
        self.confusion_matrix += hist.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, Any]:
        cm = self.confusion_matrix.astype(np.float64)
        tp = np.diag(cm)
        gt_sum = cm.sum(axis=1)
        pred_sum = cm.sum(axis=0)
        union = gt_sum + pred_sum - tp

        valid_classes = gt_sum > 0
        per_class_iou = np.where(union > 0, tp / np.maximum(union, 1e-12), np.nan)
        per_class_dice = np.where(
            (gt_sum + pred_sum) > 0,
            (2.0 * tp) / np.maximum(gt_sum + pred_sum, 1e-12),
            np.nan,
        )

        miou = float(np.nanmean(per_class_iou[valid_classes])) if np.any(valid_classes) else 0.0
        mean_dice = float(np.nanmean(per_class_dice[valid_classes])) if np.any(valid_classes) else 0.0

        total_pixels = cm.sum()
        pixel_acc = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0
        freq = gt_sum / total_pixels if total_pixels > 0 else np.zeros_like(gt_sum)
        fw_iou = float(np.nansum(freq * np.nan_to_num(per_class_iou, nan=0.0)))

        return {
            "miou": miou,
            "mean_dice": mean_dice,
            "pixel_accuracy": pixel_acc,
            "fw_iou": fw_iou,
            "per_class_iou": [None if np.isnan(x) else float(x) for x in per_class_iou],
            "per_class_dice": [None if np.isnan(x) else float(x) for x in per_class_dice],
            "confusion_matrix": self.confusion_matrix.tolist(),
        }


class OpenSetMetrics:
    """Static utilities for open-set rejection (AUROC, AUPR, FPR@TPR) and calibration (ECE)."""

    @staticmethod
    def _roc_curve(scores: np.ndarray, is_unknown: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        order = np.argsort(-scores, kind="mergesort")
        s_sorted = scores[order]
        y_sorted = is_unknown[order].astype(np.float64)

        distinct = np.where(np.diff(s_sorted))[0]
        threshold_idxs = np.r_[distinct, y_sorted.size - 1]

        tps = np.cumsum(y_sorted)[threshold_idxs]
        fps = (1 + threshold_idxs) - tps

        tps = np.r_[0.0, tps]
        fps = np.r_[0.0, fps]
        thresholds = np.r_[np.inf, s_sorted[threshold_idxs]]

        tpr = tps / max(tps[-1], 1.0)
        fpr = fps / max(fps[-1], 1.0)
        return fpr, tpr, thresholds

    @classmethod
    def compute_auroc(cls, scores: Any, is_unknown: Any) -> float:
        s = _to_numpy(scores).reshape(-1).astype(np.float64)
        y = _to_numpy(is_unknown).reshape(-1).astype(bool)
        if np.sum(y) == 0 or np.sum(~y) == 0:
            return float("nan")
        fpr, tpr, _ = cls._roc_curve(s, y)
        return _trapezoid(tpr, fpr)

    @classmethod
    def compute_aupr(cls, scores: Any, is_unknown: Any) -> float:
        s = _to_numpy(scores).reshape(-1).astype(np.float64)
        y = _to_numpy(is_unknown).reshape(-1).astype(bool)
        n_pos = int(np.sum(y))
        if n_pos == 0 or np.sum(~y) == 0:
            return float("nan")

        order = np.argsort(-s, kind="mergesort")
        s_sorted = s[order]
        y_sorted = y[order].astype(np.float64)
        distinct = np.where(np.diff(s_sorted))[0]
        threshold_idxs = np.r_[distinct, y_sorted.size - 1]

        tps = np.cumsum(y_sorted)[threshold_idxs]
        fps = (1 + threshold_idxs) - tps
        precision = tps / np.maximum(tps + fps, 1e-12)
        recall = tps / n_pos

        precision = np.r_[1.0, precision]
        recall = np.r_[0.0, recall]
        return float(np.sum(np.diff(recall) * precision[1:]))

    @classmethod
    def compute_fpr_at_tpr(
        cls,
        scores: Any,
        is_unknown: Any,
        target_tpr: float = 0.95,
    ) -> tuple[float, float]:
        s = _to_numpy(scores).reshape(-1).astype(np.float64)
        y = _to_numpy(is_unknown).reshape(-1).astype(bool)
        if np.sum(y) == 0 or np.sum(~y) == 0:
            return float("nan"), float("nan")

        fpr, tpr, thresholds = cls._roc_curve(s, y)
        idx = np.searchsorted(tpr, target_tpr, side="left")
        idx = min(int(idx), len(fpr) - 1)
        return float(fpr[idx]), float(thresholds[idx])

    @staticmethod
    def compute_ece(
        probs: Any,
        targets: Any,
        n_bins: int = 15,
        ignore_index: int = 255,
    ) -> float:
        """Expected Calibration Error on class probability maps (B, C, H, W) or (N, C)."""
        p = _to_numpy(probs)
        t = _to_numpy(targets)
        if p.ndim == 4:
            p = np.transpose(p, (0, 2, 3, 1)).reshape(-1, p.shape[1])
            t = t.reshape(-1)
        elif p.ndim == 3:
            p = np.transpose(p, (1, 2, 0)).reshape(-1, p.shape[0])
            t = t.reshape(-1)
        else:
            p = p.reshape(-1, p.shape[-1])
            t = t.reshape(-1)

        num_classes = p.shape[1]
        valid = (t != ignore_index) & (t >= 0) & (t < num_classes)
        if not np.any(valid):
            return 0.0

        p_valid = p[valid]
        t_valid = t[valid]
        confidences = p_valid.max(axis=1)
        predictions = p_valid.argmax(axis=1)
        accuracies = (predictions == t_valid).astype(np.float64)

        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n_total = float(len(t_valid))
        for i in range(n_bins):
            if i == 0:
                in_bin = (confidences >= bin_edges[i]) & (confidences <= bin_edges[i + 1])
            else:
                in_bin = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
            count = int(np.sum(in_bin))
            if count > 0:
                acc_bin = float(np.mean(accuracies[in_bin]))
                conf_bin = float(np.mean(confidences[in_bin]))
                ece += (count / n_total) * abs(acc_bin - conf_bin)
        return float(ece)

    @classmethod
    def compute_threshold_metrics(
        cls,
        unknown_scores: Any,
        targets: Any,
        threshold: float,
        num_classes: int = 6,
        unknown_index: int = 254,
        ignore_index: int = 255,
    ) -> dict[str, float]:
        """Compute unknown-region IoU, precision/recall, and known-pixel false rejection rate."""
        t = _to_numpy(targets).reshape(-1)
        s = _to_numpy(unknown_scores).reshape(-1)
        valid_os = (t != ignore_index) & (((t >= 0) & (t < num_classes)) | (t == unknown_index))
        if not np.any(valid_os):
            return {
                "unknown_iou": float("nan"),
                "unknown_precision": float("nan"),
                "unknown_recall": float("nan"),
                "false_rejection_rate": 0.0,
            }

        t_os = t[valid_os]
        pred_unknown = s[valid_os] > float(threshold)
        gt_unknown = t_os == unknown_index
        gt_known = ~gt_unknown

        tp = float(np.sum(pred_unknown & gt_unknown))
        fp = float(np.sum(pred_unknown & gt_known))
        fn = float(np.sum((~pred_unknown) & gt_unknown))
        n_known = float(np.sum(gt_known))

        frr = (fp / n_known) if n_known > 0 else 0.0
        if np.any(gt_unknown):
            union = tp + fp + fn
            unk_iou = (tp / union) if union > 0 else 0.0
            unk_prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            unk_rec = tp / float(np.sum(gt_unknown))
        else:
            unk_iou = float("nan")
            unk_prec = float("nan")
            unk_rec = float("nan")

        return {
            "unknown_iou": float(unk_iou),
            "unknown_precision": float(unk_prec),
            "unknown_recall": float(unk_rec),
            "false_rejection_rate": float(frr),
        }

    @classmethod
    def evaluate_open_set(
        cls,
        probs: Any,
        unknown_scores: Any,
        targets: Any,
        num_classes: int = 6,
        unknown_index: int = 254,
        ignore_index: int = 255,
        n_bins: int = 15,
        target_tpr: float = 0.95,
        unknown_threshold: float | None = None,
    ) -> dict[str, float]:
        t = _to_numpy(targets).reshape(-1)
        s = _to_numpy(unknown_scores).reshape(-1)
        # Strictly exclude ignore_index (255) and any out-of-taxonomy values from unknown evaluation
        valid_os = (t != ignore_index) & (((t >= 0) & (t < num_classes)) | (t == unknown_index))
        is_unknown = t[valid_os] == unknown_index
        scores_os = s[valid_os]

        auroc = cls.compute_auroc(scores_os, is_unknown)
        aupr = cls.compute_aupr(scores_os, is_unknown)
        fpr95, thresh = cls.compute_fpr_at_tpr(scores_os, is_unknown, target_tpr=target_tpr)
        ece = cls.compute_ece(probs, targets, n_bins=n_bins, ignore_index=ignore_index)

        eval_thresh = (
            float(unknown_threshold)
            if unknown_threshold is not None
            else (float(thresh) if not np.isnan(thresh) else 0.55)
        )
        thresh_stats = cls.compute_threshold_metrics(
            unknown_scores=unknown_scores,
            targets=targets,
            threshold=eval_thresh,
            num_classes=num_classes,
            unknown_index=unknown_index,
            ignore_index=ignore_index,
        )
        return {
            "auroc": auroc,
            "aupr": aupr,
            "fpr_at_95tpr": fpr95,
            "threshold_at_95tpr": thresh,
            "eval_threshold": eval_thresh,
            "ece": ece,
            **thresh_stats,
        }
