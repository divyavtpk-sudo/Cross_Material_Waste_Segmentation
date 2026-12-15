"""Evaluate trained segmentation checkpoints on closed-set and open-set metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import WasteSegmentationDataset
from src.data.taxonomy_mapping import TaxonomyMapper
from src.database.db_manager import DatabaseManager
from src.evaluation.metrics import OpenSetMetrics, SegmentationMetrics
from src.models.open_set_model import build_model
from src.training.train import resolve_device


def _plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm_cm = cm / row_sums

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Ground Truth",
        xlabel="Predicted",
        title="Normalized Pixel Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    split: str = "test",
    domains: Optional[list[str]] = None,
    calibration_path: Optional[Path] = None,
    device_str: str = "auto",
    save_outputs: bool = True,
) -> dict:
    device = resolve_device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    exp_cfg = ckpt.get("exp_config", {})
    exp_name = ckpt.get("exp_name", "default")

    model = build_model(cfg, exp_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    if calibration_path and calibration_path.exists():
        with calibration_path.open("r", encoding="utf-8") as f:
            cal = json.load(f)
        model.energy_temperature = float(cal.get("temperature", model.energy_temperature))
        model.unknown_threshold = float(cal.get("unknown_threshold", model.unknown_threshold))

    model.eval()

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]
    mapper = TaxonomyMapper(paths_cfg["taxonomy_file"])

    ds = WasteSegmentationDataset(
        processed_dir=paths_cfg["processed_dir"],
        split=split,
        domains=domains,
        image_size=tuple(data_cfg["image_size"]),
        augment=False,
        held_out_classes=exp_cfg.get("held_out_classes", []),
        unknown_as_ignore=False,
        eval_masks_dir=exp_cfg.get("eval_masks_dir"),
        taxonomy_path=paths_cfg["taxonomy_file"],
    )
    if len(ds) == 0:
        raise RuntimeError(f"Evaluation dataset for split='{split}' domains={domains} is empty.")

    loader = DataLoader(ds, batch_size=int(eval_cfg.get("batch_size", 8)), shuffle=False)
    seg_metrics = SegmentationMetrics(
        num_classes=int(model_cfg["num_classes"]),
        ignore_index=int(data_cfg["ignore_index"]),
    )

    all_probs = []
    all_scores = []
    all_targets = []

    for batch in loader:
        imgs = batch["image"].to(device)
        masks = batch["mask"].to(device)
        out = model(imgs)

        # Closed-set metrics ignore unknown pixels cleanly
        known_targets = torch.where(
            masks == int(data_cfg.get("unknown_index", 254)),
            torch.full_like(masks, int(data_cfg["ignore_index"])),
            masks,
        )
        seg_metrics.update(out["pred_classes"], known_targets)

        all_probs.append(out["probs"].cpu().numpy())
        all_scores.append(out["unknown_score"].cpu().numpy())
        all_targets.append(masks.cpu().numpy())

    seg_res = seg_metrics.compute()
    os_res = OpenSetMetrics.evaluate_open_set(
        probs=np.concatenate(all_probs, axis=0),
        unknown_scores=np.concatenate(all_scores, axis=0),
        targets=np.concatenate(all_targets, axis=0),
        num_classes=int(model_cfg["num_classes"]),
        unknown_index=int(data_cfg.get("unknown_index", 254)),
        ignore_index=int(data_cfg["ignore_index"]),
        n_bins=int(eval_cfg.get("calibration_bins", 15)),
        target_tpr=float(eval_cfg.get("target_tpr", 0.95)),
        unknown_threshold=float(model.unknown_threshold),
    )

    per_class_table = [
        {
            "class_id": cid,
            "class_name": mapper.id_to_name[cid],
            "iou": seg_res["per_class_iou"][cid],
            "dice": seg_res["per_class_dice"][cid],
        }
        for cid in range(mapper.num_classes)
    ]

    shared_ids = set(exp_cfg.get("shared_eval_classes", [0, 2, 3, 5]))
    shared_ious = [
        float(pc["iou"])
        for pc in per_class_table
        if pc["class_id"] in shared_ids and pc["iou"] is not None
    ]
    shared_miou = float(np.mean(shared_ious)) if shared_ious else 0.0

    report = {
        "exp_name": exp_name,
        "split": split,
        "domains": domains or ["all"],
        "num_samples": len(ds),
        "miou": seg_res["miou"],
        "shared_class_miou": shared_miou,
        "mean_dice": seg_res["mean_dice"],
        "pixel_accuracy": seg_res["pixel_accuracy"],
        "fw_iou": seg_res["fw_iou"],
        **os_res,
        "per_class": per_class_table,
    }

    if save_outputs:
        tables_dir = Path(paths_cfg["tables_dir"])
        graphs_dir = Path(paths_cfg["graphs_dir"])
        tables_dir.mkdir(parents=True, exist_ok=True)
        graphs_dir.mkdir(parents=True, exist_ok=True)

        tag = f"{exp_name}_{split}"
        with (tables_dir / f"eval_{tag}.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        with (tables_dir / f"per_class_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "iou", "dice"])
            writer.writeheader()
            writer.writerows(per_class_table)

        cm_arr = np.array(seg_res["confusion_matrix"], dtype=np.float64)
        _plot_confusion_matrix(cm_arr, mapper.class_names, graphs_dir / f"confusion_matrix_{tag}.png")

        db = DatabaseManager(paths_cfg.get("database_path"))
        db.upsert_experiment(
            experiment_name=tag,
            dataset_used=",".join(domains or ["TACO", "ZeroWaste"]),
            training_domain=",".join(exp_cfg.get("train_domains", ["taco", "zerowaste"])),
            testing_domain=split,
            model_architecture=str(model_cfg.get("architecture", "deeplabv3plus")),
            training_config=exp_cfg,
            known_class_miou=float(seg_res["miou"]),
            unknown_iou=None if np.isnan(os_res["unknown_iou"]) else float(os_res["unknown_iou"]),
            auroc=None if np.isnan(os_res["auroc"]) else float(os_res["auroc"]),
            aupr=None if np.isnan(os_res["aupr"]) else float(os_res["aupr"]),
            fpr95=None if np.isnan(os_res["fpr_at_95tpr"]) else float(os_res["fpr_at_95tpr"]),
            false_rejection_rate=None
            if np.isnan(os_res["false_rejection_rate"])
            else float(os_res["false_rejection_rate"]),
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained segmentation checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--domains", nargs="*", default=None)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    res = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        split=args.split,
        domains=args.domains,
        calibration_path=args.calibration,
        device_str=args.device,
    )
    print(
        f"Eval [{res['split']}] mIoU={res['miou']:.4f} | Dice={res['mean_dice']:.4f} | "
        f"ECE={res['ece']:.4f} | AUROC={res['auroc']}"
    )


if __name__ == "__main__":
    main()
