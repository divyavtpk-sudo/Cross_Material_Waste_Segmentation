"""Mask overlay and multi-panel visualization helpers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.data.dataset import load_split_metadata
from src.data.taxonomy_mapping import TaxonomyMapper


def blend_mask(
    image: np.ndarray,
    mask: np.ndarray,
    mapper: TaxonomyMapper,
    alpha: float = 0.55,
) -> np.ndarray:
    """Alpha-blend non-background semantic labels onto an RGB uint8 image."""
    img_f = image.astype(np.float32)
    color_mask = mapper.colorize_mask(mask).astype(np.float32)
    fg = (mask != mapper.background_index) & (mask != mapper.ignore_index)

    blended = img_f.copy()
    blended[fg] = (1.0 - alpha) * img_f[fg] + alpha * color_mask[fg]
    return np.clip(blended, 0, 255).astype(np.uint8)


def _legend_patches(mapper: TaxonomyMapper, mask: np.ndarray) -> list[mpatches.Patch]:
    present = set(int(x) for x in np.unique(mask))
    patches = []
    for cid, name in mapper.id_to_name.items():
        if cid == mapper.background_index or cid not in present:
            continue
        rgb = tuple(v / 255.0 for v in mapper.id_to_color[cid])
        patches.append(mpatches.Patch(color=rgb, label=name))
    if mapper.unknown_index in present:
        rgb = tuple(v / 255.0 for v in mapper.id_to_color[mapper.unknown_index])
        patches.append(mpatches.Patch(color=rgb, label=mapper.unknown_name))
    return patches


def save_prediction_panel(
    image: np.ndarray,
    pred_mask: np.ndarray,
    unknown_score: Optional[np.ndarray],
    mapper: TaxonomyMapper,
    out_path: Path,
    gt_mask: Optional[np.ndarray] = None,
    alpha: float = 0.55,
) -> None:
    """Save a side-by-side visualization panel for waste segmentation."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panels = [("Input Image", image)]
    if gt_mask is not None:
        panels.append(("Ground Truth", blend_mask(image, gt_mask, mapper, alpha=alpha)))
    panels.append(("Prediction Overlay", blend_mask(image, pred_mask, mapper, alpha=alpha)))

    n_cols = len(panels) + (1 if unknown_score is not None else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]

    for idx, (title, arr) in enumerate(panels):
        axes[idx].imshow(arr)
        axes[idx].set_title(title)
        axes[idx].axis("off")

    if unknown_score is not None:
        im = axes[-1].imshow(unknown_score, cmap="magma", vmin=0.0, vmax=1.0)
        axes[-1].set_title("Open-Set Unknown Score")
        axes[-1].axis("off")
        fig.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04)

    patches = _legend_patches(mapper, pred_mask if gt_mask is None else np.maximum(pred_mask, gt_mask))
    if patches:
        fig.legend(handles=patches, loc="lower center", ncol=min(len(patches), 4), frameon=False)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize processed dataset ground-truth masks.")
    parser.add_argument("--processed-dir", type=Path, default=Path("datasets/processed"))
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("results/predictions/gt_preview"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/taxonomy.json"))
    args = parser.parse_args()

    mapper = TaxonomyMapper(args.taxonomy)
    samples = load_split_metadata(args.processed_dir, split=args.split)[: args.limit]
    for rec in samples:
        with Image.open(rec["image_path"]) as im, Image.open(rec["mask_path"]) as mm:
            img_arr = np.array(im.convert("RGB"), dtype=np.uint8)
            msk_arr = np.array(mm, dtype=np.uint8)
            save_prediction_panel(
                image=img_arr,
                pred_mask=msk_arr,
                unknown_score=None,
                mapper=mapper,
                out_path=args.out_dir / f"{rec['sample_id']}_gt.png",
            )
    print(f"Saved {len(samples)} mask visualizations to {args.out_dir}.")


if __name__ == "__main__":
    main()
