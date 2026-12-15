"""Post-hoc temperature scaling and open-set threshold calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import WasteSegmentationDataset
from src.evaluation.metrics import OpenSetMetrics
from src.models.open_set_model import build_model
from src.training.train import resolve_device


def fit_temperature(
    logits_list: list[torch.Tensor],
    targets_list: list[torch.Tensor],
    ignore_index: int = 255,
    num_classes: int = 7,
    max_iter: int = 50,
) -> float:
    """Optimize positive scalar temperature T minimizing validation NLL."""
    device = logits_list[0].device
    log_temp = torch.nn.Parameter(torch.zeros(1, device=device))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        total_nll = torch.tensor(0.0, device=device)
        count = 0
        for logits, targets in zip(logits_list, targets_list):
            valid = (targets != ignore_index) & (targets >= 0) & (targets < num_classes)
            if not valid.any():
                continue
            safe_t = torch.where(valid, targets, torch.full_like(targets, ignore_index))
            total_nll = total_nll + F.cross_entropy(logits / temp, safe_t, ignore_index=ignore_index)
            count += 1
        loss = total_nll / max(count, 1)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=20.0).detach().item())


@torch.no_grad()
def calibrate_checkpoint(
    checkpoint_path: Path,
    split: str = "val",
    target_tpr: float = 0.95,
    out_path: Optional[Path] = None,
    device_str: str = "auto",
) -> dict:
    device = resolve_device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    exp_cfg = ckpt.get("exp_config", {})
    exp_name = ckpt.get("exp_name", "default")

    model = build_model(cfg, exp_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    model_cfg = cfg["model"]

    val_ds = WasteSegmentationDataset(
        processed_dir=paths_cfg["processed_dir"],
        split=split,
        domains=exp_cfg.get("eval_domains", ["taco", "zerowaste"]),
        image_size=tuple(data_cfg["image_size"]),
        augment=False,
        held_out_classes=exp_cfg.get("held_out_classes", []),
        unknown_as_ignore=False,
        eval_masks_dir=exp_cfg.get("eval_masks_dir"),
        taxonomy_path=paths_cfg["taxonomy_file"],
    )
    if len(val_ds) == 0:
        raise RuntimeError(f"Validation split '{split}' is empty; cannot calibrate.")

    loader = DataLoader(val_ds, batch_size=int(cfg["evaluation"].get("batch_size", 8)), shuffle=False)
    logits_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    all_scores: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for batch in loader:
        imgs = batch["image"].to(device)
        masks = batch["mask"].to(device)
        out = model(imgs)
        # Subsample spatial grid slightly if huge to keep LBFGS lightweight
        logits_list.append(out["logits"][:, :, ::2, ::2].detach())
        targets_list.append(masks[:, ::2, ::2].detach())
        all_scores.append(out["unknown_score"].cpu().numpy())
        all_targets.append(masks.cpu().numpy())

    best_temp = fit_temperature(
        logits_list,
        targets_list,
        ignore_index=int(data_cfg["ignore_index"]),
        num_classes=int(model_cfg["num_classes"]),
    )

    scores_flat = np.concatenate([s.reshape(-1) for s in all_scores])
    targets_flat = np.concatenate([t.reshape(-1) for t in all_targets])
    unknown_idx = int(data_cfg.get("unknown_index", 254))
    ignore_idx = int(data_cfg.get("ignore_index", 255))

    num_classes = int(model_cfg["num_classes"])
    valid_os = (targets_flat != ignore_idx) & (
        ((targets_flat >= 0) & (targets_flat < num_classes)) | (targets_flat == unknown_idx)
    )
    is_unknown = targets_flat[valid_os] == unknown_idx
    scores_os = scores_flat[valid_os]

    if np.any(is_unknown) and np.any(~is_unknown):
        fpr, thresh = OpenSetMetrics.compute_fpr_at_tpr(scores_os, is_unknown, target_tpr=target_tpr)
    else:
        # Fallback: 95th percentile of in-distribution unknown scores
        thresh = float(np.quantile(scores_os, 0.95)) if scores_os.size > 0 else float(model_cfg["unknown_threshold"])
        fpr = 0.05

    result = {
        "exp_name": exp_name,
        "checkpoint": str(checkpoint_path),
        "temperature": best_temp,
        "unknown_threshold": float(thresh),
        "val_fpr_at_target_tpr": float(fpr),
        "target_tpr": float(target_tpr),
    }

    dest = out_path or (Path(paths_cfg["tables_dir"]) / f"calibration_{exp_name}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate temperature and open-set threshold.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--target-tpr", type=float, default=0.95)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    res = calibrate_checkpoint(
        args.checkpoint,
        split=args.split,
        target_tpr=args.target_tpr,
        out_path=args.out,
        device_str=args.device,
    )
    print(f"Calibration complete: T={res['temperature']:.4f}, threshold={res['unknown_threshold']:.4f}")


if __name__ == "__main__":
    main()
