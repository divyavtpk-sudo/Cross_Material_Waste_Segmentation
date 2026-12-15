"""Class prototype bank and dense cosine-similarity scoring for open-set segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeModule(nn.Module):
    """Maintains L2-normalized class prototypes and computes pixel-wise similarity maps."""

    def __init__(
        self,
        num_classes: int = 7,
        embedding_dim: int = 256,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.temperature = float(temperature)

        init_proto = torch.randn(num_classes, embedding_dim)
        init_proto = F.normalize(init_proto, p=2, dim=-1)
        self.register_buffer("prototypes", init_proto)
        self.register_buffer("prototype_initialized", torch.zeros(num_classes, dtype=torch.bool))

    def normalized_prototypes(self) -> torch.Tensor:
        """Return unit-norm class prototypes of shape (K, D)."""
        return F.normalize(self.prototypes, p=2, dim=-1)

    def forward(self, embeddings: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute cosine similarity and distance maps for pixel embeddings (B, D, H, W)."""
        emb_norm = F.normalize(embeddings, p=2, dim=1)
        proto_norm = self.normalized_prototypes()  # (K, D)

        # (B, D, H, W) x (K, D) -> (B, K, H, W)
        cosine_sim = torch.einsum("bdhw,kd->bkhw", emb_norm, proto_norm)
        proto_logits = cosine_sim / max(self.temperature, 1e-6)
        max_cosine_sim, nearest_class = cosine_sim.max(dim=1)
        proto_distance = 1.0 - max_cosine_sim

        return {
            "cosine_sim": cosine_sim,
            "proto_logits": proto_logits,
            "max_cosine_sim": max_cosine_sim,
            "proto_distance": proto_distance,
            "nearest_class": nearest_class,
        }
