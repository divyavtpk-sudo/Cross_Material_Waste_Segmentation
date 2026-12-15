"""Convert TACO COCO polygons and ZeroWaste semantic masks into unified PNG masks, splits, and DB rows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.data.inspect_data import _find_taco_annotations, _find_zerowaste_root, _resolve_taco_image
from src.data.taxonomy_mapping import TaxonomyMapper
from src.database.db_manager import DatabaseManager
from src.visualization.visualize_masks import save_prediction_panel


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rasterize_taco_annotations(
    width: int,
    height: int,
    annotations: list[dict],
    categories: dict[int, dict],
    mapper: TaxonomyMapper,
) -> np.ndarray:
    """Rasterize TACO polygon annotations onto a Background-initialized uint8 mask."""
    mask_img = Image.new("L", (width, height), int(mapper.background_index))
    draw = ImageDraw.Draw(mask_img)

    sorted_anns = sorted(annotations, key=lambda a: float(a.get("area", 0.0)), reverse=True)
    for ann in sorted_anns:
        cat = categories.get(int(ann["category_id"]), {})
        uid = mapper.map_taco_category(
            cat.get("name", "other"),
            cat.get("supercategory"),
        )
        segs = ann.get("segmentation", [])
        if isinstance(segs, list):
            for poly in segs:
                if isinstance(poly, list) and len(poly) >= 6:
                    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)]
                    draw.polygon(pts, fill=int(uid))
    return np.array(mask_img, dtype=np.uint8)


def _split_deterministic(
    items: list[str], ratios: tuple[float, float, float], seed: int = 42
) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    order = list(items)
    rng.shuffle(order)
    n = len(order)
    n_train = max(1, int(round(n * ratios[0]))) if n >= 3 else max(1, n - 1)
    n_val = max(1, int(round(n * ratios[1]))) if n >= 3 else (1 if n >= 2 else 0)
    split_map: dict[str, str] = {}
    for idx, item in enumerate(order):
        if idx < n_train:
            split_map[item] = "train"
        elif idx < n_train + n_val:
            split_map[item] = "val"
        else:
            split_map[item] = "test"
    return split_map


def convert_all(
    taco_dir: Path,
    zw_dir: Path,
    processed_dir: Path,
    mapper: TaxonomyMapper,
    target_size: Optional[tuple[int, int]] = (512, 512),
    seed: int = 42,
    db: Optional[DatabaseManager] = None,
    reports_dir: Optional[Path] = None,
    num_visual_samples: int = 6,
) -> list[dict]:
    """Convert TACO & ZeroWaste into unified images/masks/splits, validate integrity, and update SQLite."""
    images_out = processed_dir / "images"
    masks_out = processed_dir / "masks"
    splits_out = processed_dir / "splits"
    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)
    splits_out.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    db_image_rows: list[dict] = []
    seen_hashes: dict[str, str] = {}
    duplicate_records: list[dict] = []
    dimension_errors: list[str] = []
    failed_files: list[str] = []
    class_pixel_totals: Counter[int] = Counter()
    visual_candidates: list[tuple[str, Path, Path]] = []

    # 1. Process TACO
    taco_ann_path = _find_taco_annotations(taco_dir)
    if taco_ann_path is not None:
        with taco_ann_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)
        categories = {int(c["id"]): c for c in coco.get("categories", [])}
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        available_imgs = []
        for img_meta in coco.get("images", []):
            src_path = _resolve_taco_image(taco_dir, taco_ann_path.parent, img_meta.get("file_name", ""))
            if src_path is not None:
                available_imgs.append((img_meta, src_path))

        taco_ids = [f"taco_{int(m['id']):06d}" for m, _ in available_imgs]
        taco_splits = _split_deterministic(taco_ids, (0.7, 0.15, 0.15), seed=seed)

        for img_meta, src_path in tqdm(available_imgs, desc="Converting TACO", unit="img"):
            sample_id = f"taco_{int(img_meta['id']):06d}"
            split_name = taco_splits[sample_id]
            try:
                digest = _md5_file(src_path)
                is_dup = digest in seen_hashes
                if is_dup:
                    duplicate_records.append(
                        {"sample_id": sample_id, "duplicate_of": seen_hashes[digest], "domain": "TACO"}
                    )
                else:
                    seen_hashes[digest] = sample_id

                with Image.open(src_path) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    mask_arr = _rasterize_taco_annotations(
                        w, h, anns_by_img[int(img_meta["id"])], categories, mapper
                    )
                    mask_im = Image.fromarray(mask_arr, mode="L")
                    if target_size is not None:
                        rgb = rgb.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
                        mask_im = mask_im.resize((target_size[1], target_size[0]), Image.Resampling.NEAREST)

                    if rgb.size != mask_im.size:
                        dimension_errors.append(sample_id)

                    img_dst = images_out / f"{sample_id}.png"
                    mask_dst = masks_out / f"{sample_id}.png"
                    rgb.save(img_dst)
                    mask_im.save(mask_dst)

                    out_mask_arr = np.array(mask_im, dtype=np.uint8)
                    u_ids, cnts = np.unique(out_mask_arr, return_counts=True)
                    for u_id, cnt in zip(u_ids, cnts):
                        class_pixel_totals[int(u_id)] += int(cnt)

                    proc_status = "duplicate" if is_dup else "processed"
                    if not is_dup:
                        records.append(
                            {
                                "sample_id": sample_id,
                                "original_id": str(img_meta["id"]),
                                "original_filename": img_meta.get("file_name", src_path.name),
                                "domain": "taco",
                                "split": split_name,
                                "image_path": str(img_dst),
                                "mask_path": str(mask_dst),
                                "width": rgb.size[0],
                                "height": rgb.size[1],
                                "present_classes": ",".join(map(str, sorted(int(x) for x in u_ids))),
                            }
                        )
                        if len(visual_candidates) < num_visual_samples // 2:
                            visual_candidates.append((sample_id, img_dst, mask_dst))

                    db_image_rows.append(
                        {
                            "original_image_filename": img_meta.get("file_name", src_path.name),
                            "dataset_name": "TACO",
                            "image_path": str(img_dst),
                            "annotation_path": str(mask_dst),
                            "image_width": rgb.size[0],
                            "image_height": rgb.size[1],
                            "split_assignment": split_name,
                            "processing_status": proc_status,
                        }
                    )
            except Exception:
                failed_files.append(sample_id)

    # 2. Process ZeroWaste
    zw_root = _find_zerowaste_root(zw_dir)
    for split in ("train", "val", "test"):
        img_dir = zw_root / split / "data"
        mask_dir = zw_root / split / "sem_seg"
        if not img_dir.exists() or not mask_dir.exists():
            continue

        img_files = sorted(
            p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        mask_by_stem = {
            p.stem: p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"
        }
        for img_path in tqdm(img_files, desc=f"Converting ZeroWaste ({split})", unit="img"):
            mask_path = mask_by_stem.get(img_path.stem)
            sample_id = f"zw_{split}_{img_path.stem}"
            if mask_path is None or not mask_path.exists():
                failed_files.append(sample_id)
                continue
            try:
                digest = _md5_file(img_path)
                is_dup = digest in seen_hashes
                if is_dup:
                    duplicate_records.append(
                        {"sample_id": sample_id, "duplicate_of": seen_hashes[digest], "domain": "ZeroWaste"}
                    )
                else:
                    seen_hashes[digest] = sample_id

                with Image.open(img_path) as im, Image.open(mask_path) as mm:
                    if im.size != mm.size:
                        dimension_errors.append(sample_id)
                    rgb = im.convert("RGB")
                    raw_mask = np.array(mm, dtype=np.uint8)
                    unified_arr = mapper.remap_zerowaste_mask(raw_mask)
                    mask_im = Image.fromarray(unified_arr, mode="L")

                    if target_size is not None:
                        rgb = rgb.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
                        mask_im = mask_im.resize((target_size[1], target_size[0]), Image.Resampling.NEAREST)

                    if rgb.size != mask_im.size:
                        dimension_errors.append(sample_id)

                    img_dst = images_out / f"{sample_id}.png"
                    mask_dst = masks_out / f"{sample_id}.png"
                    rgb.save(img_dst)
                    mask_im.save(mask_dst)

                    out_mask_arr = np.array(mask_im, dtype=np.uint8)
                    u_ids, cnts = np.unique(out_mask_arr, return_counts=True)
                    for u_id, cnt in zip(u_ids, cnts):
                        class_pixel_totals[int(u_id)] += int(cnt)

                    proc_status = "duplicate" if is_dup else "processed"
                    if not is_dup:
                        records.append(
                            {
                                "sample_id": sample_id,
                                "original_id": img_path.stem,
                                "original_filename": f"{split}/{img_path.name}",
                                "domain": "zerowaste",
                                "split": split,
                                "image_path": str(img_dst),
                                "mask_path": str(mask_dst),
                                "width": rgb.size[0],
                                "height": rgb.size[1],
                                "present_classes": ",".join(map(str, sorted(int(x) for x in u_ids))),
                            }
                        )
                        if len(visual_candidates) < num_visual_samples:
                            visual_candidates.append((sample_id, img_dst, mask_dst))

                    db_image_rows.append(
                        {
                            "original_image_filename": f"{split}/{img_path.name}",
                            "dataset_name": "ZeroWaste",
                            "image_path": str(img_dst),
                            "annotation_path": str(mask_dst),
                            "image_width": rgb.size[0],
                            "image_height": rgb.size[1],
                            "split_assignment": split,
                            "processing_status": proc_status,
                        }
                    )
            except Exception:
                failed_files.append(sample_id)

    _write_metadata_and_splits(records, processed_dir, splits_out)

    if db is not None:
        db.bulk_upsert_categories(mapper.build_category_rows())
        db.bulk_upsert_images(db_image_rows)

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        mapper.export_mapping_csv(reports_dir / "taxonomy_mapping.csv")
        _write_integrity_report(
            records=records,
            duplicates=duplicate_records,
            dimension_errors=dimension_errors,
            failed_files=failed_files,
            class_pixel_totals=class_pixel_totals,
            mapper=mapper,
            reports_dir=reports_dir,
        )
        vis_dir = reports_dir / "visual_samples"
        for sample_id, img_p, msk_p in visual_candidates:
            with Image.open(img_p) as im, Image.open(msk_p) as mm:
                save_prediction_panel(
                    image=np.array(im.convert("RGB"), dtype=np.uint8),
                    pred_mask=np.array(mm, dtype=np.uint8),
                    unknown_score=None,
                    mapper=mapper,
                    out_path=vis_dir / f"{sample_id}_mapped.png",
                )

    return records


def _write_integrity_report(
    records: list[dict],
    duplicates: list[dict],
    dimension_errors: list[str],
    failed_files: list[str],
    class_pixel_totals: Counter[int],
    mapper: TaxonomyMapper,
    reports_dir: Path,
) -> None:
    split_counts = Counter((r["domain"], r["split"]) for r in records)
    payload = {
        "total_processed_unique": len(records),
        "num_duplicates_detected": len(duplicates),
        "duplicates_sample": duplicates[:25],
        "num_dimension_mismatches": len(dimension_errors),
        "num_failed_files": len(failed_files),
        "split_breakdown": {f"{d}_{s}": c for (d, s), c in sorted(split_counts.items())},
        "pixel_distribution": {
            mapper.id_to_name.get(cid, "Ignore" if cid == mapper.ignore_index else f"id_{cid}"): cnt
            for cid, cnt in sorted(class_pixel_totals.items())
        },
    }
    with (reports_dir / "dataset_integrity_report.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Dataset Integrity & Split Report\n",
        f"- Total unique processed image-mask pairs: `{len(records)}`",
        f"- Duplicate images detected: `{len(duplicates)}`",
        f"- Image-mask dimension mismatches: `{len(dimension_errors)}`",
        f"- Failed files: `{len(failed_files)}`\n",
        "## Split Breakdown",
    ]
    for k, v in payload["split_breakdown"].items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("\n## Unified Class Pixel Counts")
    for k, v in payload["pixel_distribution"].items():
        lines.append(f"- `{k}`: `{v:,}`")

    with (reports_dir / "dataset_integrity_report.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _write_metadata_and_splits(
    records: Iterable[dict],
    processed_dir: Path,
    splits_out: Path,
) -> None:
    records_list = list(records)
    meta_path = processed_dir / "metadata.csv"
    fieldnames = [
        "sample_id",
        "original_id",
        "original_filename",
        "domain",
        "split",
        "image_path",
        "mask_path",
        "width",
        "height",
        "present_classes",
    ]
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records_list)

    buckets: dict[str, list[str]] = defaultdict(list)
    for rec in records_list:
        buckets[rec["split"]].append(rec["sample_id"])
        buckets[f"{rec['domain']}_{rec['split']}"].append(rec["sample_id"])

    for split_name in (
        "train",
        "val",
        "test",
        "taco_train",
        "taco_val",
        "taco_test",
        "zerowaste_train",
        "zerowaste_val",
        "zerowaste_test",
    ):
        with (splits_out / f"{split_name}.txt").open("w", encoding="utf-8") as f:
            ids = buckets.get(split_name, [])
            f.write("\n".join(ids) + ("\n" if ids else ""))


def _compute_dhash_bits(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        arr = np.asarray(g, dtype=np.int16)
        return (arr[:, 1:] > arr[:, :-1]).flatten().astype(np.uint8)


def deduplicate_cross_split_leaks(
    processed_dir: Path,
    db: Optional[DatabaseManager] = None,
    reports_dir: Optional[Path] = None,
    dhash_threshold: int = 4,
    mae_threshold: float = 10.0,
) -> list[dict]:
    """Detect and quarantine near-duplicate images across train/val/test splits."""
    meta_path = processed_dir / "metadata.csv"
    if not meta_path.exists():
        return []

    with meta_path.open("r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    if not records:
        return []

    H = np.stack([_compute_dhash_bits(Path(r["image_path"])) for r in records])
    splits = np.array([r["split"] for r in records])
    to_drop: dict[str, dict] = {}

    # Priority: keep test > val > train
    for keep_split, drop_split in (("test", "train"), ("test", "val"), ("val", "train")):
        keep_idx = np.where(splits == keep_split)[0]
        drop_idx = np.where(splits == drop_split)[0]
        if len(keep_idx) == 0 or len(drop_idx) == 0:
            continue
        for i in range(0, len(drop_idx), 256):
            chunk = drop_idx[i : i + 256]
            dists = np.sum(H[chunk][:, None, :] != H[keep_idx][None, :, :], axis=2)
            a, b = np.where(dists <= dhash_threshold)
            for ai, bi in zip(a, b):
                d_rec = records[int(chunk[ai])]
                k_rec = records[int(keep_idx[bi])]
                xa = np.asarray(Image.open(d_rec["image_path"]), dtype=np.float32)
                xb = np.asarray(Image.open(k_rec["image_path"]), dtype=np.float32)
                mae = float(np.mean(np.abs(xa - xb)))
                if mae < mae_threshold:
                    to_drop[d_rec["sample_id"]] = {
                        "dropped_sample_id": d_rec["sample_id"],
                        "dropped_split": drop_split,
                        "matched_sample_id": k_rec["sample_id"],
                        "matched_split": keep_split,
                        "dhash_distance": int(dists[ai, bi]),
                        "pixel_mae": round(mae, 3),
                    }

    if to_drop:
        kept_records = [r for r in records if r["sample_id"] not in to_drop]
        _write_metadata_and_splits(kept_records, processed_dir, processed_dir / "splits")
        if db is not None:
            for sid in to_drop:
                rec = next(r for r in records if r["sample_id"] == sid)
                ds_name = "TACO" if rec["domain"] == "taco" else "ZeroWaste"
                db.upsert_image(
                    original_image_filename=rec["original_filename"],
                    dataset_name=ds_name,
                    image_path=rec["image_path"],
                    annotation_path=rec["mask_path"],
                    image_width=int(rec["width"]),
                    image_height=int(rec["height"]),
                    split_assignment="quarantined",
                    processing_status="duplicate",
                )

    if reports_dir is not None:
        integrity_json = reports_dir / "dataset_integrity_report.json"
        if integrity_json.exists():
            payload = json.loads(integrity_json.read_text(encoding="utf-8"))
            payload["cross_split_near_duplicates_removed"] = list(to_drop.values())
            payload["total_processed_unique"] = len(records) - len(to_drop)
            integrity_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return list(to_drop.values())


def generate_open_set_eval_masks(
    processed_dir: Path,
    mapper: TaxonomyMapper,
    held_out_classes: list[int],
    out_dir: Path,
    splits: tuple[str, ...] = ("val", "test"),
) -> int:
    """Generate experiment-specific evaluation masks mapping held-out classes to 254 (UNKNOWN)."""
    meta_path = processed_dir / "metadata.csv"
    if not meta_path.exists():
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    split_set = set(splits)
    count = 0
    with meta_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] not in split_set:
                continue
            with Image.open(row["mask_path"]) as mm:
                arr = np.array(mm, dtype=np.uint8)
            mapped = mapper.apply_held_out_classes(
                arr,
                held_out_classes=held_out_classes,
                unknown_as_ignore=False,
            )
            Image.fromarray(mapped, mode="L").save(out_dir / f"{row['sample_id']}.png")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert TACO and ZeroWaste datasets into unified masks.")
    parser.add_argument("--taco-dir", type=Path, default=Path("datasets/TACO"))
    parser.add_argument("--zerowaste-dir", type=Path, default=Path("datasets/ZeroWaste"))
    parser.add_argument("--processed-dir", type=Path, default=Path("datasets/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("datasets/dataset_reports"))
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/taxonomy.json"))
    parser.add_argument("--size", type=int, nargs=2, default=[512, 512])
    parser.add_argument("--keep-original-size", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-db", action="store_true")
    parser.add_argument("--finalize-open-set", action="store_true")
    args = parser.parse_args()

    mapper = TaxonomyMapper(args.taxonomy)
    db = None if args.no_db else DatabaseManager()

    if not args.finalize_open_set:
        target_size = None if args.keep_original_size else (args.size[0], args.size[1])
        records = convert_all(
            args.taco_dir,
            args.zerowaste_dir,
            args.processed_dir,
            mapper,
            target_size=target_size,
            seed=args.seed,
            db=db,
            reports_dir=args.reports_dir,
        )
        print(f"Processed {len(records)} unique image-mask pairs into {args.processed_dir}.")

    removed = deduplicate_cross_split_leaks(
        args.processed_dir, db=db, reports_dir=args.reports_dir
    )
    print(f"Cross-split near-duplicate leaks quarantined: {len(removed)}")

    n_glass = generate_open_set_eval_masks(
        args.processed_dir,
        mapper,
        held_out_classes=[4],
        out_dir=args.processed_dir / "eval_masks" / "glass_holdout",
    )
    n_paper = generate_open_set_eval_masks(
        args.processed_dir,
        mapper,
        held_out_classes=[1],
        out_dir=args.processed_dir / "eval_masks" / "paper_holdout",
    )
    print(f"Generated open-set eval masks: glass_holdout={n_glass}, paper_holdout={n_paper}")


if __name__ == "__main__":
    main()
