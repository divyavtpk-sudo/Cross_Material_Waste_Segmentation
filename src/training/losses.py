"""Loss functions for closed-set segmentation, prototype clustering, and open-set energy."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Multi-class soft Dice loss ignoring specified label indices."""

    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1e-5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        if not valid_mask.any():
            return logits.sum() * 0.0

        probs = F.softmax(logits, dim=1)
        safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_exp = valid_mask.unsqueeze(1).float()
        probs = probs * valid_exp
        one_hot = one_hot * valid_exp

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)

        present = one_hot.sum(dim=dims) > 0
        if not present.any():
            return logits.sum() * 0.0

        dice = (2.0 * intersection[present] + self.smooth) / (cardinality[present] + self.smooth)
        return 1.0 - dice.mean()


class PrototypeContrastiveLoss(nn.Module):
    """Aligns dense pixel embeddings to class prototypes via scaled cosine cross-entropy."""

    def __init__(self, ignore_index: int = 255) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, proto_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = proto_logits.shape[1]
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < num_classes)
        if not valid.any():
            return proto_logits.sum() * 0.0
        masked_targets = torch.where(valid, targets, torch.full_like(targets, self.ignore_index))
        return F.cross_entropy(proto_logits, masked_targets, ignore_index=self.ignore_index)


class EnergyRegularizationLoss(nn.Module):
    """Penalizes high free energy on known in-distribution pixels."""

    def __init__(self, num_classes: int, ignore_index: int = 255, margin_in: float = -5.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.margin_in = margin_in

    def forward(self, energy: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        if not valid.any():
            return energy.sum() * 0.0
        in_penalty = F.relu(energy[valid] - self.margin_in) ** 2
        return in_penalty.mean()


class WasteSegmentationLoss(nn.Module):
    """Combined cross-entropy, Dice, prototype contrastive, and energy loss."""

    def __init__(
        self,
        num_classes: int = 7,
        ignore_index: int = 255,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        proto_weight: float = 0.25,
        energy_weight: float = 0.1,
        use_prototypes: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.proto_weight = float(proto_weight) if use_prototypes else 0.0
        self.energy_weight = float(energy_weight)

        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = SoftDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.proto = PrototypeContrastiveLoss(ignore_index=ignore_index)
        self.energy = EnergyRegularizationLoss(num_classes=num_classes, ignore_index=ignore_index)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = outputs["logits"]
        # Mask out out-of-range labels (e.g., unknown_index=254) as ignore_index for supervised loss
        safe_targets = torch.where(
            (targets >= 0) & (targets < self.num_classes),
            targets,
            torch.full_like(targets, self.ignore_index),
        )

        loss_ce = self.ce(logits, safe_targets)
        loss_dice = self.dice(logits, safe_targets)
        loss_proto = (
            self.proto(outputs["proto_logits"], safe_targets)
            if self.proto_weight > 0.0
            else logits.sum() * 0.0
        )
        loss_energy = (
            self.energy(outputs["energy"], safe_targets)
            if self.energy_weight > 0.0
            else logits.sum() * 0.0
        )

        total = (
            self.ce_weight * loss_ce
            + self.dice_weight * loss_dice
            + self.proto_weight * loss_proto
            + self.energy_weight * loss_energy
        )
        breakdown = {
            "loss_total": float(total.detach().item()),
            "loss_ce": float(loss_ce.detach().item()),
            "loss_dice": float(loss_dice.detach().item()),
            "loss_proto": float(loss_proto.detach().item()),
            "loss_energy": float(loss_energy.detach().item()),
        }
        return total, breakdown
