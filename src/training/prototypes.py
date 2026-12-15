"""EMA prototype bank updates and persistence utilities."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.prototype_module import PrototypeModule


@torch.no_grad()
def update_prototypes_ema(
    prototype_module: PrototypeModule,
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    momentum: float = 0.9,
    ignore_index: int = 255,
) -> None:
    """Update unit-norm class prototypes from batch pixel embeddings via EMA."""
    num_classes = prototype_module.num_classes
    emb_flat = embeddings.detach().permute(0, 2, 3, 1).reshape(-1, embeddings.shape[1])
    tgt_flat = targets.detach().reshape(-1)

    for cls_id in range(num_classes):
        mask = (tgt_flat == cls_id) & (tgt_flat != ignore_index)
        if not mask.any():
            continue

        batch_centroid = F.normalize(emb_flat[mask].mean(dim=0), p=2, dim=0)
        if not bool(prototype_module.prototype_initialized[cls_id]):
            prototype_module.prototypes[cls_id] = batch_centroid
            prototype_module.prototype_initialized[cls_id] = True
        else:
            updated = (
                momentum * prototype_module.prototypes[cls_id]
                + (1.0 - momentum) * batch_centroid
            )
            prototype_module.prototypes[cls_id] = F.normalize(updated, p=2, dim=0)


def save_prototypes(prototype_module: PrototypeModule, path: str | Path) -> None:
    """Persist prototype vectors and initialization flags."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prototypes": prototype_module.prototypes.cpu(),
            "prototype_initialized": prototype_module.prototype_initialized.cpu(),
        },
        out_path,
    )


def load_prototypes(prototype_module: PrototypeModule, path: str | Path) -> None:
    """Restore prototype vectors into an existing PrototypeModule."""
    payload = torch.load(path, map_location=prototype_module.prototypes.device)
    prototype_module.prototypes.copy_(payload["prototypes"])
    prototype_module.prototype_initialized.copy_(payload["prototype_initialized"])
