"""PyTorch Dataset and paired augmentation utilities for cross-material waste segmentation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageEnhance

from src.data.taxonomy_mapping import TaxonomyMapper

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - allows non-torch unit tests on metadata/transforms
    torch = None
    Dataset = object


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_split_metadata(
    processed_dir: str | Path,
    split: str = "train",
    domains: Optional[Iterable[str]] = None,
) -> list[dict]:
    """Load sample metadata records filtered by split file and optional domains."""
    processed_path = Path(processed_dir)
    split_file = processed_path / "splits" / f"{split}.txt"
    meta_file = processed_path / "metadata.csv"

    if not split_file.exists() or not meta_file.exists():
        return []

    with split_file.open("r", encoding="utf-8") as f:
        allowed_ids = {line.strip() for line in f if line.strip()}

    domain_set = {d.lower() for d in domains} if domains else None
    samples: list[dict] = []
    with meta_file.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["sample_id"] not in allowed_ids:
                continue
            if domain_set and row["domain"].lower() not in domain_set:
                continue
            samples.append(row)
    return samples


def preprocess_pair(
    image: Image.Image,
    mask: Image.Image,
    image_size: tuple[int, int] = (512, 512),
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> tuple[np.ndarray, np.ndarray]:
    """Synchronously resize, optionally augment, and normalize an (image, mask) pair."""
    rng = rng or np.random.default_rng()
    w, h = image_size[1], image_size[0]
    img_r = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    msk_r = mask.convert("L").resize((w, h), Image.Resampling.NEAREST)

    if augment:
        if rng.random() < 0.5:
            img_r = img_r.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            msk_r = msk_r.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng.random() < 0.25:
            img_r = img_r.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            msk_r = msk_r.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if rng.random() < 0.5:
            brightness = float(rng.uniform(0.85, 1.15))
            contrast = float(rng.uniform(0.85, 1.15))
            img_r = ImageEnhance.Brightness(img_r).enhance(brightness)
            img_r = ImageEnhance.Contrast(img_r).enhance(contrast)

    img_arr = np.asarray(img_r, dtype=np.float32) / 255.0
    img_arr = (img_arr - mean) / std
    img_chw = np.transpose(img_arr, (2, 0, 1)).astype(np.float32)
    msk_hw = np.asarray(msk_r, dtype=np.int64)
    return img_chw, msk_hw


class WasteSegmentationDataset(Dataset):
    """Unified TACO + ZeroWaste semantic segmentation dataset with open-set holdout support."""

    def __init__(
        self,
        processed_dir: str | Path = "datasets/processed",
        split: str = "train",
        domains: Optional[Iterable[str]] = None,
        image_size: tuple[int, int] = (512, 512),
        augment: bool = False,
        held_out_classes: Optional[Iterable[int]] = None,
        unknown_as_ignore: bool = True,
        eval_masks_dir: Optional[str | Path] = None,
        taxonomy_path: Optional[str | Path] = None,
        seed: int = 42,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.split = split
        self.image_size = tuple(image_size)
        self.augment = augment
        self.held_out_classes = list(held_out_classes) if held_out_classes else []
        self.unknown_as_ignore = unknown_as_ignore
        self.eval_masks_dir = Path(eval_masks_dir) if eval_masks_dir else None
        self.mapper = TaxonomyMapper(taxonomy_path) if taxonomy_path else TaxonomyMapper()
        self.rng = np.random.default_rng(seed)

        self.samples = load_split_metadata(self.processed_dir, split=split, domains=domains)

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_sample_path(self, raw_path: str, subdir: str) -> Path:
        norm = raw_path.replace("\\", "/")
        candidate = Path(norm)
        if candidate.exists():
            return candidate
        return self.processed_dir / subdir / Path(norm).name

    def __getitem__(self, index: int) -> dict:
        rec = self.samples[index]
        img_path = self._resolve_sample_path(rec["image_path"], "images")
        mask_path = self._resolve_sample_path(rec["mask_path"], "masks")
        if self.eval_masks_dir is not None and not self.unknown_as_ignore:
            candidate = self.eval_masks_dir / f"{rec['sample_id']}.png"
            if candidate.exists():
                mask_path = candidate

        with Image.open(img_path) as im, Image.open(mask_path) as mm:
            img_chw, msk_hw = preprocess_pair(
                im,
                mm,
                image_size=self.image_size,
                augment=self.augment,
                rng=self.rng,
            )

        if self.held_out_classes:
            msk_hw = self.mapper.apply_held_out_classes(
                msk_hw.astype(np.uint8),
                held_out_classes=self.held_out_classes,
                unknown_as_ignore=self.unknown_as_ignore,
            ).astype(np.int64)

        if torch is not None:
            image_out = torch.from_numpy(img_chw)
            mask_out = torch.from_numpy(msk_hw)
        else:
            image_out = img_chw
            mask_out = msk_hw

        return {
            "image": image_out,
            "mask": mask_out,
            "sample_id": rec["sample_id"],
            "domain": rec["domain"],
        }
