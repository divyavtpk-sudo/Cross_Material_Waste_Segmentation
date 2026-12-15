"""Inference pipeline for single images or directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.data.taxonomy_mapping import TaxonomyMapper
from src.database.db_manager import DatabaseManager
from src.models.open_set_model import build_model
from src.training.train import resolve_device
from src.visualization.visualize_masks import save_prediction_panel


def preprocess_image(image: Image.Image, target_size: tuple[int, int]) -> torch.Tensor:
    """Resize and normalize a PIL RGB image into a (1, 3, H, W) tensor."""
    w, h = target_size[1], target_size[0]
    resized = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1)).astype(np.float32)
    return torch.from_numpy(chw).unsqueeze(0)


def summarize_mask(pred_mask: np.ndarray, mapper: TaxonomyMapper) -> dict[str, float]:
    """Compute percentage area covered by each material class and unknown_material."""
    total = float(pred_mask.size) if pred_mask.size > 0 else 1.0
    breakdown: dict[str, float] = {}
    for cls_id, name in mapper.id_to_name.items():
        breakdown[name] = round(100.0 * float(np.sum(pred_mask == cls_id)) / total, 2)
    breakdown[mapper.unknown_name] = round(
        100.0 * float(np.sum(pred_mask == mapper.unknown_index)) / total, 2
    )
    return breakdown


@torch.no_grad()
def predict_image(
    image: Image.Image,
    checkpoint_path: Path,
    unknown_threshold: Optional[float] = None,
    calibration_path: Optional[Path] = None,
    device_str: str = "auto",
) -> dict:
    device = resolve_device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    exp_cfg = ckpt.get("exp_config", {})

    model = build_model(cfg, exp_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    if calibration_path and calibration_path.exists():
        with calibration_path.open("r", encoding="utf-8") as f:
            cal = json.load(f)
        model.energy_temperature = float(cal.get("temperature", model.energy_temperature))
        if unknown_threshold is None:
            unknown_threshold = float(cal.get("unknown_threshold", model.unknown_threshold))
    model.eval()

    target_size = tuple(cfg["data"]["image_size"])
    tensor = preprocess_image(image, target_size).to(device)
    out = model.predict(tensor, unknown_threshold=unknown_threshold, enable_open_set=True)

    pred_mask = out["pred_mask"][0].cpu().numpy().astype(np.uint8)
    unknown_score = out["unknown_score"][0].cpu().numpy().astype(np.float32)

    # Resize back to original image dimensions for visualization convenience
    orig_w, orig_h = image.size
    pred_pil = Image.fromarray(pred_mask, mode="L").resize((orig_w, orig_h), Image.Resampling.NEAREST)
    score_pil = Image.fromarray(unknown_score, mode="F").resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    mapper = TaxonomyMapper(cfg["paths"]["taxonomy_file"])
    pred_orig = np.array(pred_pil, dtype=np.uint8)
    score_orig = np.array(score_pil, dtype=np.float32)

    return {
        "pred_mask": pred_orig,
        "unknown_score": score_orig,
        "class_breakdown_pct": summarize_mask(pred_orig, mapper),
        "mapper": mapper,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on an image or directory.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    inputs = (
        sorted(p for p in args.image.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if args.image.is_dir()
        else [args.image]
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in inputs:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            res = predict_image(
                rgb,
                checkpoint_path=args.checkpoint,
                unknown_threshold=args.threshold,
                calibration_path=args.calibration,
                device_str=args.device,
            )
            stem = img_path.stem
            mask_out = args.out_dir / f"{stem}_mask.png"
            panel_out = args.out_dir / f"{stem}_panel.png"
            Image.fromarray(res["pred_mask"], mode="L").save(mask_out)
            save_prediction_panel(
                image=np.array(rgb),
                pred_mask=res["pred_mask"],
                unknown_score=res["unknown_score"],
                mapper=res["mapper"],
                out_path=panel_out,
            )
            with (args.out_dir / f"{stem}_summary.json").open("w", encoding="utf-8") as f:
                json.dump(res["class_breakdown_pct"], f, indent=2)

            db = DatabaseManager()
            total_px = max(res["pred_mask"].size, 1)
            mat_rows = []
            for cid, name in res["mapper"].id_to_name.items():
                px = int(np.sum(res["pred_mask"] == cid))
                mat_rows.append(
                    {
                        "material_name": name,
                        "pixel_count": px,
                        "material_percentage": round(100.0 * px / total_px, 2),
                        "max_similarity_score": None,
                    }
                )
            unknown_pct = float(res["class_breakdown_pct"].get(res["mapper"].unknown_name, 0.0))
            db.insert_prediction(
                uploaded_image_filename=img_path.name,
                model_version=args.checkpoint.name,
                output_mask_path=str(mask_out),
                overlay_image_path=str(panel_out),
                unknown_region_percentage=unknown_pct,
                material_results=mat_rows,
            )
            print(f"Predicted {img_path.name}: {res['class_breakdown_pct']}")


if __name__ == "__main__":
    main()
