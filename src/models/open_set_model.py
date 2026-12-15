"""Open-set prototype-augmented semantic segmentation model."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.prototype_module import PrototypeModule
from src.models.segmentation_model import WasteSegmentationModel


class OpenSetWasteSegmenter(nn.Module):
    """Combines dense segmentation logits with prototype similarity and energy uncertainty."""

    def __init__(
        self,
        seg_model: WasteSegmentationModel,
        prototype_module: PrototypeModule,
        use_prototypes: bool = True,
        prototype_weight: float = 0.5,
        energy_temperature: float = 1.0,
        unknown_threshold: float = 0.55,
        unknown_index: int = 254,
    ) -> None:
        super().__init__()
        self.seg_model = seg_model
        self.prototype_module = prototype_module
        self.use_prototypes = use_prototypes
        self.prototype_weight = float(prototype_weight)
        self.energy_temperature = float(energy_temperature)
        self.unknown_threshold = float(unknown_threshold)
        self.unknown_index = int(unknown_index)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        seg_out = self.seg_model(x)
        logits = seg_out["logits"]
        embeddings = seg_out["embeddings"]

        proto_out = self.prototype_module(embeddings)
        proto_logits = proto_out["proto_logits"]

        fused_logits = (
            logits + self.prototype_weight * proto_logits
            if self.use_prototypes
            else logits
        )

        temp = max(self.energy_temperature, 1e-6)
        probs = F.softmax(fused_logits / temp, dim=1)
        max_prob, pred_classes = probs.max(dim=1)
        msp_uncertainty = 1.0 - max_prob

        # Free energy: -T * logsumexp(logits / T)
        energy = -temp * torch.logsumexp(fused_logits / temp, dim=1)

        # Prototype distance in [0, 2], clamped to [0, 1] for normalized score fusion
        proto_dist = torch.clamp(proto_out["proto_distance"], min=0.0, max=1.0)
        if self.use_prototypes:
            unknown_score = 0.5 * msp_uncertainty + 0.5 * proto_dist
        else:
            unknown_score = msp_uncertainty

        return {
            "logits": fused_logits,
            "raw_logits": logits,
            "embeddings": embeddings,
            "proto_logits": proto_logits,
            "cosine_sim": proto_out["cosine_sim"],
            "max_cosine_sim": proto_out["max_cosine_sim"],
            "proto_distance": proto_dist,
            "probs": probs,
            "pred_classes": pred_classes,
            "energy": energy,
            "unknown_score": unknown_score,
        }

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        unknown_threshold: Optional[float] = None,
        enable_open_set: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run inference and optionally threshold open-set unknown pixels."""
        out = self.forward(x)
        pred_mask = out["pred_classes"].clone()
        thresh = self.unknown_threshold if unknown_threshold is None else float(unknown_threshold)
        if enable_open_set:
            unknown_mask = out["unknown_score"] > thresh
            pred_mask[unknown_mask] = self.unknown_index
        out["pred_mask"] = pred_mask
        return out


def build_model(config: dict, exp_config: Optional[dict] = None) -> OpenSetWasteSegmenter:
    """Construct OpenSetWasteSegmenter from YAML config dictionaries."""
    m_cfg = config.get("model", {})
    d_cfg = config.get("data", {})
    exp_cfg = exp_config or {}

    num_classes = int(m_cfg.get("num_classes", 7))
    embedding_dim = int(m_cfg.get("embedding_dim", 256))

    seg_model = WasteSegmentationModel(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        backend=m_cfg.get("backend", "smp"),
        architecture=m_cfg.get("architecture", "deeplabv3plus"),
        encoder_name=m_cfg.get("encoder_name", "resnet50"),
        encoder_weights=m_cfg.get("encoder_weights", "imagenet"),
    )
    proto_module = PrototypeModule(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        temperature=float(m_cfg.get("prototype_temperature", 0.1)),
    )
    return OpenSetWasteSegmenter(
        seg_model=seg_model,
        prototype_module=proto_module,
        use_prototypes=bool(exp_cfg.get("use_prototypes", True)),
        prototype_weight=float(m_cfg.get("prototype_weight", 0.5)),
        energy_temperature=float(m_cfg.get("energy_temperature", 1.0)),
        unknown_threshold=float(m_cfg.get("unknown_threshold", 0.55)),
        unknown_index=int(d_cfg.get("unknown_index", 254)),
    )
