"""Training pipeline with checkpoint resume, prototype persistence, and SQLite registration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import WasteSegmentationDataset
from src.database.db_manager import DatabaseManager
from src.evaluation.metrics import SegmentationMetrics
from src.models.open_set_model import build_model
from src.training.losses import WasteSegmentationLoss
from src.training.prototypes import save_prototypes, update_prototypes_ema


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: WasteSegmentationLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    use_amp: bool,
    prototype_momentum: float,
    use_prototypes: bool,
    grad_clip_norm: float,
    ignore_index: int,
    max_batches: Optional[int] = None,
) -> dict[str, float]:
    model.train()
    totals = {"loss_total": 0.0, "loss_ce": 0.0, "loss_dice": 0.0, "loss_proto": 0.0, "loss_energy": 0.0}
    steps = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            outputs = model(images)
            loss, breakdown = criterion(outputs, masks)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        if use_prototypes:
            update_prototypes_ema(
                model.prototype_module,
                outputs["embeddings"],
                masks,
                momentum=prototype_momentum,
                ignore_index=ignore_index,
            )

        for k, v in breakdown.items():
            totals[k] += v
        steps += 1
        if max_batches is not None and steps >= max_batches:
            break

    return {k: v / max(steps, 1) for k, v in totals.items()}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: WasteSegmentationLoss,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    max_batches: Optional[int] = None,
) -> dict[str, float]:
    model.eval()
    metrics = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)
    val_loss = 0.0
    steps = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        outputs = model(images)
        loss, _ = criterion(outputs, masks)
        val_loss += float(loss.item())
        steps += 1
        metrics.update(outputs["pred_classes"], masks)
        if max_batches is not None and steps >= max_batches:
            break

    summary = metrics.compute()
    return {
        "val_loss": val_loss / max(steps, 1),
        "val_miou": float(summary["miou"]),
        "val_pixel_acc": float(summary["pixel_accuracy"]),
        "val_dice": float(summary["mean_dice"]),
    }


def run_training(
    config_path: Path,
    experiment_path: Path,
    exp_name: str,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    device_override: Optional[str] = None,
    resume_path: Optional[Path] = None,
    dry_run: bool = False,
    register_db: bool = True,
    freeze_backbone: Optional[bool] = None,
) -> Path:
    cfg = load_yaml(config_path)
    all_exps = load_yaml(experiment_path).get("experiments", {})
    if exp_name not in all_exps:
        raise ValueError(f"Unknown experiment '{exp_name}'. Available: {list(all_exps.keys())}")
    exp_cfg = all_exps[exp_name]

    seed = int(cfg["project"].get("seed", 42))
    set_seed(seed)
    device = resolve_device(device_override or cfg["project"].get("device", "auto"))

    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]

    held_out = exp_cfg.get("held_out_classes", [])
    train_domains = exp_cfg.get("train_domains", ["taco", "zerowaste"])
    val_domains = exp_cfg.get("val_domains", train_domains)

    train_ds = WasteSegmentationDataset(
        processed_dir=paths_cfg["processed_dir"],
        split="train",
        domains=train_domains,
        image_size=tuple(data_cfg["image_size"]),
        augment=True,
        held_out_classes=held_out,
        unknown_as_ignore=True,
        taxonomy_path=paths_cfg["taxonomy_file"],
        seed=seed,
    )
    val_ds = WasteSegmentationDataset(
        processed_dir=paths_cfg["processed_dir"],
        split="val",
        domains=val_domains,
        image_size=tuple(data_cfg["image_size"]),
        augment=False,
        held_out_classes=held_out,
        unknown_as_ignore=True,
        taxonomy_path=paths_cfg["taxonomy_file"],
        seed=seed,
    )
    if len(train_ds) == 0:
        raise RuntimeError(
            "Training dataset is empty. Run download_data.py and convert_masks.py first."
        )
    if len(val_ds) == 0:
        val_ds = train_ds

    req_batch_size = int(batch_size_override or train_cfg.get("batch_size", 8))
    train_batch_size = min(req_batch_size, len(train_ds))
    val_batch_size = min(req_batch_size, len(val_ds))
    # Ensure BatchNorm never receives a 1-sample trailing batch when len(train_ds) > 1
    drop_last_train = (len(train_ds) > train_batch_size) and (len(train_ds) % train_batch_size == 1)
    num_workers = 0 if dry_run else int(data_cfg.get("num_workers", 0))

    train_loader = DataLoader(
        train_ds,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=drop_last_train,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(cfg, exp_cfg).to(device)
    do_freeze = bool(train_cfg.get("freeze_backbone", False)) if freeze_backbone is None else bool(freeze_backbone)
    if do_freeze:
        encoder = getattr(model.seg_model.backbone, "backbone", None)
        if encoder is not None:
            for p in encoder.parameters():
                p.requires_grad = False
            print("Froze segmentation encoder backbone for fast training.")
    use_prototypes = bool(exp_cfg.get("use_prototypes", True))
    criterion = WasteSegmentationLoss(
        num_classes=int(model_cfg["num_classes"]),
        ignore_index=int(data_cfg["ignore_index"]),
        ce_weight=float(train_cfg.get("ce_weight", 1.0)),
        dice_weight=float(train_cfg.get("dice_weight", 1.0)),
        proto_weight=float(train_cfg.get("proto_loss_weight", 0.25)),
        energy_weight=float(train_cfg.get("energy_loss_weight", 0.1)),
        use_prototypes=use_prototypes,
    )

    epochs = 1 if dry_run else int(epochs_override or train_cfg.get("epochs", 40))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(paths_cfg["checkpoints_dir"])
    logs_dir = Path(paths_cfg["logs_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_miou = -1.0
    history: list[dict] = []

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_miou = float(ckpt.get("best_miou", ckpt.get("val_miou", -1.0)))
        history = list(ckpt.get("history", []))
        print(f"Resumed '{exp_name}' from {resume_path} at epoch {start_epoch} (best_mIoU={best_miou:.4f}).")

    ckpt_name = exp_cfg.get("checkpoint_name", f"{exp_name}_best.pt")
    best_ckpt_path = ckpt_dir / ckpt_name
    last_ckpt_path = ckpt_dir / f"{exp_name}_last.pt"
    proto_path = ckpt_dir / f"{exp_name}_prototypes.pt"
    max_batches = 1 if dry_run else None

    for epoch in range(start_epoch, epochs + 1):
        tr_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            prototype_momentum=float(train_cfg.get("prototype_momentum", 0.9)),
            use_prototypes=use_prototypes,
            grad_clip_norm=float(train_cfg.get("grad_clip_norm", 1.0)),
            ignore_index=int(data_cfg["ignore_index"]),
            max_batches=max_batches,
        )
        val_stats = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=int(model_cfg["num_classes"]),
            ignore_index=int(data_cfg["ignore_index"]),
            max_batches=max_batches,
        )
        scheduler.step()

        row = {"epoch": epoch, "lr": float(optimizer.param_groups[0]["lr"]), **tr_stats, **val_stats}
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train_loss={row['loss_total']:.4f} | val_loss={row['val_loss']:.4f} | "
            f"val_mIoU={row['val_miou']:.4f}"
        )

        is_best = row["val_miou"] >= best_miou
        if is_best:
            best_miou = row["val_miou"]

        payload = {
            "epoch": epoch,
            "exp_name": exp_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
            "config": cfg,
            "exp_config": exp_cfg,
            "val_miou": row["val_miou"],
            "best_miou": best_miou,
            "history": history,
        }
        torch.save(payload, last_ckpt_path)
        if is_best:
            torch.save(payload, best_ckpt_path)
            save_prototypes(model.prototype_module, proto_path)

    with (logs_dir / f"{exp_name}_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    if history:
        with (logs_dir / f"{exp_name}_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    if register_db and not dry_run:
        db = DatabaseManager(paths_cfg.get("database_path"))
        arch_label = f"{model_cfg.get('architecture', 'deeplabv3plus')}_{model_cfg.get('encoder_name', 'resnet50')}"
        ds_label = "+".join(d.upper() if d == "taco" else "ZeroWaste" for d in train_domains)
        db.upsert_model_version(
            model_name=exp_name,
            architecture=arch_label,
            checkpoint_path=str(best_ckpt_path),
            prototype_file_path=str(proto_path) if use_prototypes else None,
            calibration_threshold=float(model_cfg.get("unknown_threshold", 0.55)),
            num_classes=int(model_cfg["num_classes"]),
            training_dataset=ds_label,
            model_status="trained",
        )
        db.upsert_experiment(
            experiment_name=exp_name,
            dataset_used=ds_label,
            training_domain=",".join(train_domains),
            testing_domain=",".join(exp_cfg.get("eval_domains", val_domains)),
            model_architecture=arch_label,
            training_config={
                "epochs": epochs,
                "batch_size": train_batch_size,
                "learning_rate": train_cfg.get("learning_rate"),
                "held_out_classes": held_out,
                "use_prototypes": use_prototypes,
            },
            known_class_miou=best_miou,
        )

    return best_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cross-Material Waste Segmentation model.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--exp-name", type=str, default="joint_baseline")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-db", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    args = parser.parse_args()

    best_path = run_training(
        config_path=args.config,
        experiment_path=args.experiment,
        exp_name=args.exp_name,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        device_override=args.device,
        resume_path=args.resume,
        dry_run=args.dry_run,
        register_db=not args.no_db,
        freeze_backbone=True if args.freeze_backbone else None,
    )
    print(f"Training complete. Best checkpoint saved to {best_path}.")


if __name__ == "__main__":
    main()
