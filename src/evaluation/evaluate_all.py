"""Batch calibrate, evaluate, and build paper-ready comparison tables across trained checkpoints."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import shutil
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.evaluation.calibrate import calibrate_checkpoint
from src.evaluation.cross_domain import run_cross_domain_eval


def _fmt(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return round(float(val), digits)


def _plot_paper_ablation(rows: list[dict], out_path: Path) -> None:
    target_rows = [r for r in rows if r["eval_split"] == "taco_test"] or rows
    if not target_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["experiment"] for r in target_rows]
    known_miou = [r["shared_miou"] or 0.0 for r in target_rows]
    auroc = [r["auroc"] or 0.0 for r in target_rows]
    unk_iou = [r["unknown_iou"] or 0.0 for r in target_rows]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(labels)), 5))
    ax.bar(x - w, known_miou, w, label="Shared mIoU")
    ax.bar(x, auroc, w, label="Open-Set AUROC")
    ax.bar(x + w, unk_iou, w, label="Unknown IoU")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Domain & Open-Set Ablation Summary")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_markdown_table(rows: list[dict], out_path: Path) -> None:
    headers = [
        "experiment",
        "use_prototypes",
        "eval_split",
        "known_miou",
        "shared_miou",
        "unknown_iou",
        "auroc",
        "aupr",
        "fpr_at_95tpr",
        "false_rejection_rate",
        "ece",
    ]
    lines = [
        "# Paper Evaluation & Ablation Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in rows:
        vals = ["-" if r.get(h) is None else str(r.get(h)) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_all_checkpoints(
    checkpoints_dir: Path = Path("checkpoints"),
    experiment_config: Path = Path("configs/experiment_config.yaml"),
    tables_dir: Path = Path("results/tables"),
    graphs_dir: Path = Path("results/graphs"),
    device_str: str = "auto",
    recalibrate: bool = False,
) -> list[dict]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    exp_map = {}
    if experiment_config.exists():
        exp_map = yaml.safe_load(experiment_config.read_text(encoding="utf-8")).get("experiments", {})

    ckpt_paths = sorted(checkpoints_dir.glob("*_best.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No *_best.pt checkpoints found in {checkpoints_dir}.")

    summary_rows: list[dict] = []
    for ckpt_path in ckpt_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        exp_name = ckpt.get("exp_name") or ckpt_path.stem.replace("_best", "")
        exp_cfg = ckpt.get("exp_config") or exp_map.get(exp_name, {})

        cal_path = tables_dir / f"calibration_{exp_name}.json"
        if recalibrate or not cal_path.exists():
            calibrate_checkpoint(
                checkpoint_path=ckpt_path,
                split="val",
                out_path=cal_path,
                device_str=device_str,
            )

        res_by_split = run_cross_domain_eval(
            checkpoint_path=ckpt_path,
            calibration_path=cal_path,
            device_str=device_str,
        )

        default_csv = tables_dir / "cross_domain_comparison.csv"
        default_png = graphs_dir / "cross_domain_iou.png"
        if default_csv.exists():
            shutil.copy2(default_csv, tables_dir / f"cross_domain_comparison_{exp_name}.csv")
        if default_png.exists():
            shutil.copy2(default_png, graphs_dir / f"cross_domain_iou_{exp_name}.png")

        for split_name, res in res_by_split.items():
            summary_rows.append(
                {
                    "experiment": exp_name,
                    "train_domains": ",".join(exp_cfg.get("train_domains", [])),
                    "held_out_classes": str(exp_cfg.get("held_out_classes", [])),
                    "use_prototypes": bool(exp_cfg.get("use_prototypes", True)),
                    "eval_split": split_name,
                    "num_samples": res["num_samples"],
                    "known_miou": _fmt(res.get("miou")),
                    "shared_miou": _fmt(res.get("shared_class_miou")),
                    "unknown_iou": _fmt(res.get("unknown_iou")),
                    "auroc": _fmt(res.get("auroc")),
                    "aupr": _fmt(res.get("aupr")),
                    "fpr_at_95tpr": _fmt(res.get("fpr_at_95tpr")),
                    "false_rejection_rate": _fmt(res.get("false_rejection_rate")),
                    "ece": _fmt(res.get("ece")),
                }
            )

    if summary_rows:
        csv_out = tables_dir / "paper_comparison_table.csv"
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        _write_markdown_table(summary_rows, tables_dir / "paper_comparison_table.md")
        _plot_paper_ablation(summary_rows, graphs_dir / "paper_ablation_comparison.png")

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained checkpoints and build paper tables.")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--graphs-dir", type=Path, default=Path("results/graphs"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--recalibrate", action="store_true")
    args = parser.parse_args()

    rows = evaluate_all_checkpoints(
        checkpoints_dir=args.checkpoints_dir,
        experiment_config=args.experiment,
        tables_dir=args.tables_dir,
        graphs_dir=args.graphs_dir,
        device_str=args.device,
        recalibrate=args.recalibrate,
    )
    print(f"Built paper comparison summary with {len(rows)} rows in {args.tables_dir}.")


if __name__ == "__main__":
    main()
