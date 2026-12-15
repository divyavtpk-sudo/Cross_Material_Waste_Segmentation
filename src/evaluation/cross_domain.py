"""Cross-domain generalization evaluation across TACO and ZeroWaste splits."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluation.evaluate import evaluate_checkpoint


def _plot_cross_domain_bars(results: dict[str, dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    domains = list(results.keys())
    if not domains:
        return

    class_names = [row["class_name"] for row in results[domains[0]]["per_class"]]
    x = np.arange(len(class_names))
    width = 0.8 / max(len(domains), 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, dom in enumerate(domains):
        vals = [
            0.0 if row["iou"] is None else float(row["iou"])
            for row in results[dom]["per_class"]
        ]
        ax.bar(x + (i - (len(domains) - 1) / 2.0) * width, vals, width, label=dom)

    ax.set_ylabel("IoU")
    ax.set_title("Cross-Domain Per-Class IoU Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_cross_domain_eval(
    checkpoint_path: Path,
    calibration_path: Optional[Path] = None,
    device_str: str = "auto",
) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = ckpt["config"]
    paths_cfg = cfg["paths"]

    split_candidates = [
        ("taco_test", ["taco"]),
        ("zerowaste_test", ["zerowaste"]),
        ("test", None),
    ]

    results: dict[str, dict] = {}
    for split_name, doms in split_candidates:
        try:
            res = evaluate_checkpoint(
                checkpoint_path=checkpoint_path,
                split=split_name,
                domains=doms,
                calibration_path=calibration_path,
                device_str=device_str,
                save_outputs=True,
            )
            results[split_name] = res
        except RuntimeError as exc:
            print(f"[warn] Skipping {split_name}: {exc}")

    if not results:
        raise RuntimeError("No test splits available for cross-domain evaluation.")

    tables_dir = Path(paths_cfg["tables_dir"])
    graphs_dir = Path(paths_cfg["graphs_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    shared_ids = set(ckpt.get("exp_config", {}).get("shared_eval_classes", [0, 2, 3, 5]))
    for name, res in results.items():
        shared_ious = [
            float(pc["iou"])
            for pc in res["per_class"]
            if pc["class_id"] in shared_ids and pc["iou"] is not None
        ]
        shared_miou = float(np.mean(shared_ious)) if shared_ious else 0.0
        rows.append(
            {
                "split": name,
                "num_samples": res["num_samples"],
                "miou": round(res["miou"], 4),
                "shared_class_miou": round(shared_miou, 4),
                "mean_dice": round(res["mean_dice"], 4),
                "pixel_accuracy": round(res["pixel_accuracy"], 4),
                "ece": round(res["ece"], 4),
                "unknown_iou": None if np.isnan(res["unknown_iou"]) else round(res["unknown_iou"], 4),
                "false_rejection_rate": None
                if np.isnan(res["false_rejection_rate"])
                else round(res["false_rejection_rate"], 4),
                "auroc": None if np.isnan(res["auroc"]) else round(res["auroc"], 4),
                "aupr": None if np.isnan(res["aupr"]) else round(res["aupr"], 4),
                "fpr_at_95tpr": None if np.isnan(res["fpr_at_95tpr"]) else round(res["fpr_at_95tpr"], 4),
            }
        )

    csv_path = tables_dir / "cross_domain_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if "taco_test" in results and "zerowaste_test" in results:
        gap = results["zerowaste_test"]["miou"] - results["taco_test"]["miou"]
        print(f"Cross-domain mIoU gap (ZeroWaste - TACO): {gap:+.4f}")

    _plot_cross_domain_bars(results, graphs_dir / "cross_domain_iou.png")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-domain evaluation across TACO and ZeroWaste.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_cross_domain_eval(
        checkpoint_path=args.checkpoint,
        calibration_path=args.calibration,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
