"""Segmentation backbone wrapper with true DeepLabV3+ ResNet50 and dense embedding head."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None

try:
    import torchvision.models as tv_models
    import torchvision.models.segmentation as tv_seg
    from torchvision.models._utils import IntermediateLayerGetter
    from torchvision.models.segmentation.deeplabv3 import ASPP
except ImportError:
    tv_models = None
    tv_seg = None
    IntermediateLayerGetter = None
    ASPP = None


class _DeepLabV3PlusResNet50(nn.Module):
    """True DeepLabV3+ decoder on dilated ResNet50 backbone with low-level skip fusion."""

    def __init__(
        self,
        num_classes: int = 6,
        weights: Optional[str] = "DEFAULT",
        low_level_channels: int = 48,
        decoder_channels: int = 256,
    ) -> None:
        super().__init__()
        if tv_models is None or IntermediateLayerGetter is None or ASPP is None:
            raise ImportError("torchvision is required for _DeepLabV3PlusResNet50.")

        backbone_weights = tv_models.ResNet50_Weights.DEFAULT if weights else None
        resnet = tv_models.resnet50(
            weights=backbone_weights,
            replace_stride_with_dilation=[False, True, True],
        )
        self.backbone = IntermediateLayerGetter(
            resnet,
            return_layers={"layer1": "low", "layer4": "high"},
        )
        # ASPP on 2048-ch stride-8 high-level features (atrous rates 6, 12, 18)
        self.aspp = ASPP(in_channels=2048, atrous_rates=[6, 12, 18], out_channels=decoder_channels)
        # Low-level projection from layer1 (256-ch stride-4)
        self.low_proj = nn.Sequential(
            nn.Conv2d(256, low_level_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(low_level_channels),
            nn.ReLU(inplace=True),
        )
        # Decoder fusion convs producing decoder_channels features before classifier head
        self.decoder = nn.Sequential(
            nn.Conv2d(decoder_channels + low_level_channels, decoder_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(decoder_channels, num_classes, kernel_size=1)
        self.out_channels = decoder_channels

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = x.shape[-2:]
        feats = self.backbone(x)
        high = self.aspp(feats["high"])
        low = self.low_proj(feats["low"])

        high_up = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        dec_feat = self.decoder(torch.cat([high_up, low], dim=1))
        logits = self.classifier(dec_feat)
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits, dec_feat


class _LightweightConvSeg(nn.Module):
    """Minimal pure-PyTorch encoder-decoder fallback when torchvision/smp are unavailable."""

    def __init__(self, num_classes: int = 6, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(base_channels * 2, num_classes, kernel_size=1)
        self.out_channels = base_channels * 2

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = x.shape[-2:]
        f1 = self.enc1(x)
        f2 = self.enc2(f1)
        feat = self.dec(f2)
        feat_up = F.interpolate(feat, size=(h, w), mode="bilinear", align_corners=False)
        logits = self.head(feat_up)
        return logits, feat_up


class WasteSegmentationModel(nn.Module):
    """Wraps DeepLabV3+ ResNet50 (or SMP/torchvision variants) with a dense embedding head."""

    def __init__(
        self,
        num_classes: int = 6,
        embedding_dim: int = 256,
        backend: str = "torchvision",
        architecture: str = "deeplabv3plus",
        encoder_name: str = "resnet50",
        encoder_weights: Optional[str] = "DEFAULT",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.requested_backend = backend
        self.architecture = architecture
        self.encoder_name = encoder_name
        self._hooked_features: Optional[torch.Tensor] = None

        self.backend_used, self.backbone, feat_channels = self._build_backbone(
            backend=backend,
            architecture=architecture,
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            num_classes=num_classes,
        )

        self.embedding_proj = nn.Sequential(
            nn.Conv2d(feat_channels, embedding_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1, bias=True),
        )

    def _capture_hook(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
        self._hooked_features = inputs[0]

    def _build_backbone(
        self,
        backend: str,
        architecture: str,
        encoder_name: str,
        encoder_weights: Optional[str],
        num_classes: int,
    ) -> tuple[str, nn.Module, int]:
        arch_l = architecture.lower()
        if backend == "lightweight":
            model = _LightweightConvSeg(num_classes=num_classes)
            return "lightweight", model, model.out_channels

        if backend == "smp" and smp is not None:
            arch_map = {
                "deeplabv3plus": smp.DeepLabV3Plus,
                "unet": smp.Unet,
                "fpn": smp.FPN,
            }
            if hasattr(smp, "Segformer"):
                arch_map["segformer"] = smp.Segformer

            cls = arch_map.get(arch_l, smp.DeepLabV3Plus)
            model = cls(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=3,
                classes=num_classes,
            )
            seg_conv = model.segmentation_head[0]
            seg_conv.register_forward_hook(self._capture_hook)
            return "smp", model, int(seg_conv.in_channels)

        if backend in ("smp", "torchvision") and tv_seg is not None:
            weights_arg = "DEFAULT" if encoder_weights else None
            if arch_l in ("deeplabv3plus", "deeplabv3_plus", "deeplabv3plus_resnet50"):
                model = _DeepLabV3PlusResNet50(num_classes=num_classes, weights=weights_arg)
                return "torchvision_deeplabv3plus", model, model.out_channels
            if arch_l == "fcn":
                model = tv_seg.fcn_resnet50(
                    weights=None,
                    weights_backbone=weights_arg,
                    num_classes=num_classes,
                )
            elif arch_l == "lraspp":
                model = tv_seg.lraspp_mobilenet_v3_large(
                    weights=None,
                    weights_backbone=weights_arg,
                    num_classes=num_classes,
                )
            else:
                model = tv_seg.deeplabv3_resnet50(
                    weights=None,
                    weights_backbone=weights_arg,
                    num_classes=num_classes,
                )
            final_conv = (
                model.classifier[-1]
                if isinstance(model.classifier, nn.Sequential)
                else model.classifier.high_classifier
            )
            final_conv.register_forward_hook(self._capture_hook)
            return "torchvision", model, int(final_conv.in_channels)

        model = _LightweightConvSeg(num_classes=num_classes)
        return "lightweight", model, model.out_channels

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, w = x.shape[-2:]
        self._hooked_features = None

        if self.backend_used in ("lightweight", "torchvision_deeplabv3plus"):
            logits, feat = self.backbone.forward_with_features(x)
        elif self.backend_used == "torchvision":
            out = self.backbone(x)
            logits = out["out"]
            feat = self._hooked_features
        else:
            logits = self.backbone(x)
            feat = self._hooked_features

        if feat is None:
            raise RuntimeError("Failed to capture decoder features from segmentation backbone.")

        if logits.shape[-2:] != (h, w):
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

        emb = self.embedding_proj(feat)
        if emb.shape[-2:] != (h, w):
            emb = F.interpolate(emb, size=(h, w), mode="bilinear", align_corners=False)
        emb = F.normalize(emb, p=2, dim=1)

        return {"logits": logits, "embeddings": emb}
