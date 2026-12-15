"""Comprehensive dataset inspection and SQLite registration for TACO and ZeroWaste."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from src.database.database_utils import compute_directory_size
from src.database.db_manager import DatabaseManager


ZEROWASTE_FALLBACK_CLASSES = {
    0: "background",
    1: "rigid_plastic",
    2: "cardboard",
    3: "metal",
    4: "soft_plastic",
}


def _find_taco_annotations(taco_dir: Path) -> Optional[Path]:
    for candidate in (
        taco_dir / "annotations.json",
        taco_dir / "data" / "annotations.json",
        taco_dir / "TACO" / "data" / "annotations.json",
    ):
        if candidate.exists():
            return candidate
    found = [p for p in taco_dir.rglob("annotations.json") if "__MACOSX" not in p.parts]
    return found[0] if found else None


def _resolve_taco_image(taco_dir: Path, ann_dir: Path, file_name: str) -> Optional[Path]:
    for candidate in (
        ann_dir / file_name,
        taco_dir / "data" / file_name,
        taco_dir / file_name,
    ):
        if candidate.exists():
            return candidate
    return None


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_taco(taco_dir: Path, db: Optional[DatabaseManager] = None) -> dict:
    """Inspect TACO COCO annotations, image files, polygons, and duplicates."""
    ann_path = _find_taco_annotations(taco_dir)
    if ann_path is None:
        return {"status": "missing", "path": str(taco_dir)}

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    cats = {int(c["id"]): c for c in coco.get("categories", [])}
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    present_imgs = 0
    missing_images: list[str] = []
    unreadable_images: list[str] = []
    hashes: dict[str, str] = {}
    duplicate_images: list[tuple[str, str]] = []
    widths, heights = [], []

    for img_meta in images:
        rel_name = img_meta.get("file_name", "")
        resolved = _resolve_taco_image(taco_dir, ann_path.parent, rel_name)
        if resolved is None:
            missing_images.append(rel_name)
            continue
        present_imgs += 1
        try:
            with Image.open(resolved) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
            digest = _md5_file(resolved)
            if digest in hashes:
                duplicate_images.append((rel_name, hashes[digest]))
            else:
                hashes[digest] = rel_name
        except Exception:
            unreadable_images.append(rel_name)

    cat_instance_counts: Counter[str] = Counter()
    supercat_instance_counts: Counter[str] = Counter()
    polygon_count = 0
    rle_count = 0
    invalid_annotations = 0

    for ann in annotations:
        cid = int(ann.get("category_id", -1))
        cat = cats.get(cid)
        if cat is None:
            invalid_annotations += 1
            continue

        segs = ann.get("segmentation")
        has_valid_seg = False
        if isinstance(segs, list):
            valid_polys = [p for p in segs if isinstance(p, list) and len(p) >= 6]
            if valid_polys:
                has_valid_seg = True
                polygon_count += 1
        elif isinstance(segs, dict) and "counts" in segs:
            has_valid_seg = True
            rle_count += 1

        if not has_valid_seg:
            invalid_annotations += 1

        cat_instance_counts[cat["name"]] += 1
        supercat_instance_counts[cat.get("supercategory", cat["name"])] += 1

    if db:
        db.upsert_dataset(
            dataset_name="TACO",
            source_url="https://doi.org/10.5281/zenodo.3587843",
            version_info="TACO v1.0 (Zenodo 3587843)",
            download_location=str(taco_dir),
            dataset_size_bytes=compute_directory_size(taco_dir),
            num_images=present_imgs,
            num_categories=len(cats),
            download_status="completed" if present_imgs > 0 else "annotations_only",
            inspection_status="completed",
        )
        cat_rows = [
            {
                "original_category_name": c["name"],
                "original_dataset_name": "TACO",
                "mapped_material_category": None,
                "common_class_id": None,
                "known_or_held_out": "pending",
                "mapping_confidence_status": "pending_review",
            }
            for c in cats.values()
        ]
        db.bulk_upsert_categories(cat_rows)

    return {
        "status": "ok",
        "annotations_path": str(ann_path),
        "num_images_listed": len(images),
        "num_images_present": present_imgs,
        "num_missing_images": len(missing_images),
        "missing_images_sample": missing_images[:20],
        "num_unreadable_images": len(unreadable_images),
        "num_duplicate_images": len(duplicate_images),
        "num_annotations": len(annotations),
        "num_categories": len(cats),
        "polygon_annotations": polygon_count,
        "rle_annotations": rle_count,
        "invalid_annotations": invalid_annotations,
        "mean_resolution": [
            round(float(np.mean(widths)), 1) if widths else 0.0,
            round(float(np.mean(heights)), 1) if heights else 0.0,
        ],
        "categories": [
            {
                "id": c["id"],
                "name": c["name"],
                "supercategory": c.get("supercategory", c["name"]),
                "instances": cat_instance_counts.get(c["name"], 0),
            }
            for c in sorted(cats.values(), key=lambda x: x["id"])
        ],
        "supercategory_counts": dict(supercat_instance_counts.most_common()),
    }


def _find_zerowaste_root(zw_dir: Path) -> Path:
    if not zw_dir.exists():
        return zw_dir
    if (zw_dir / "train").exists():
        return zw_dir
    for p in zw_dir.iterdir():
        if p.is_dir() and (p / "train").exists():
            return p
    return zw_dir


def inspect_zerowaste(zw_dir: Path, db: Optional[DatabaseManager] = None) -> dict:
    """Inspect ZeroWaste splits, labels.json / COCO annotations, semantic masks, and integrity."""
    root = _find_zerowaste_root(zw_dir)
    splits_summary = {}
    pixel_counts: Counter[str] = Counter()
    instance_counts: Counter[str] = Counter()
    class_id_to_name = dict(ZEROWASTE_FALLBACK_CLASSES)
    total_images = 0
    missing_masks: list[str] = []
    dimension_mismatches: list[str] = []
    unreadable_files: list[str] = []
    hashes: dict[str, str] = {}
    duplicate_images: list[tuple[str, str]] = []
    found_splits = False

    for split in ("train", "val", "test"):
        split_dir = root / split
        img_dir = split_dir / "data"
        mask_dir = split_dir / "sem_seg"
        if not img_dir.exists() or not mask_dir.exists():
            splits_summary[split] = {"status": "missing", "images": 0, "masks": 0}
            continue

        found_splits = True
        labels_json = split_dir / "labels.json"
        if labels_json.exists():
            with labels_json.open("r", encoding="utf-8") as f:
                coco = json.load(f)
            coco_cats = {int(c["id"]): c["name"] for c in coco.get("categories", [])}
            for cid, cname in coco_cats.items():
                class_id_to_name[cid] = cname
            for ann in coco.get("annotations", []):
                cname = coco_cats.get(int(ann["category_id"]), f"class_{ann['category_id']}")
                instance_counts[cname] += 1

        img_files = sorted(
            p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        mask_files = sorted(p for p in mask_dir.iterdir() if p.suffix.lower() == ".png")
        mask_by_stem = {p.stem: p for p in mask_files}
        total_images += len(img_files)
        splits_summary[split] = {
            "status": "ok",
            "images": len(img_files),
            "masks": len(mask_files),
            "has_labels_json": labels_json.exists(),
        }

        for img_path in img_files:
            mask_path = mask_by_stem.get(img_path.stem)
            if mask_path is None or not mask_path.exists():
                missing_masks.append(f"{split}/{img_path.name}")
                continue
            try:
                with Image.open(img_path) as im, Image.open(mask_path) as mm:
                    if im.size != mm.size:
                        dimension_mismatches.append(f"{split}/{img_path.name}")
                    arr = np.array(mm, dtype=np.uint8)
                digest = _md5_file(img_path)
                if digest in hashes:
                    duplicate_images.append((f"{split}/{img_path.name}", hashes[digest]))
                else:
                    hashes[digest] = f"{split}/{img_path.name}"

                u_ids, cnts = np.unique(arr, return_counts=True)
                for uid, cnt in zip(u_ids, cnts):
                    cname = class_id_to_name.get(int(uid), f"class_{int(uid)}")
                    pixel_counts[cname] += int(cnt)
            except Exception:
                unreadable_files.append(f"{split}/{img_path.name}")

    if db and found_splits:
        db.upsert_dataset(
            dataset_name="ZeroWaste",
            source_url="https://doi.org/10.5281/zenodo.6412647",
            version_info="ZeroWaste-f (Zenodo 6412647)",
            download_location=str(zw_dir),
            dataset_size_bytes=compute_directory_size(zw_dir),
            num_images=total_images,
            num_categories=len(class_id_to_name),
            download_status="completed" if total_images > 0 else "failed",
            inspection_status="completed",
        )
        cat_rows = [
            {
                "original_category_name": cname,
                "original_dataset_name": "ZeroWaste",
                "mapped_material_category": None,
                "common_class_id": None,
                "known_or_held_out": "pending",
                "mapping_confidence_status": "pending_review",
            }
            for cname in class_id_to_name.values()
        ]
        db.bulk_upsert_categories(cat_rows)

    return {
        "status": "ok" if found_splits else "missing",
        "root_resolved": str(root),
        "total_images": total_images,
        "splits": splits_summary,
        "classes": class_id_to_name,
        "instance_counts": dict(instance_counts),
        "pixel_counts": dict(pixel_counts),
        "num_missing_masks": len(missing_masks),
        "num_dimension_mismatches": len(dimension_mismatches),
        "num_unreadable_files": len(unreadable_files),
        "num_duplicate_images": len(duplicate_images),
    }


def write_inspection_reports(taco_report: dict, zw_report: dict, out_dir: Path) -> None:
    """Write JSON, CSV category counts, and Markdown inspection reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "taco_report.json").open("w", encoding="utf-8") as f:
        json.dump(taco_report, f, indent=2)
    with (out_dir / "zerowaste_report.json").open("w", encoding="utf-8") as f:
        json.dump(zw_report, f, indent=2)

    if taco_report.get("status") == "ok":
        with (out_dir / "taco_categories.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "name", "supercategory", "instances"])
            writer.writeheader()
            writer.writerows(taco_report.get("categories", []))

    if zw_report.get("status") == "ok":
        with (out_dir / "zerowaste_categories.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "instances", "pixel_count"])
            writer.writeheader()
            inst = zw_report.get("instance_counts", {})
            px = zw_report.get("pixel_counts", {})
            for cid, cname in sorted(zw_report.get("classes", {}).items()):
                writer.writerow(
                    {
                        "class_id": cid,
                        "class_name": cname,
                        "instances": inst.get(cname, 0),
                        "pixel_count": px.get(cname, 0),
                    }
                )

    lines = [
        "# Dataset Inspection Report\n",
        "## TACO",
        f"- Status: `{taco_report.get('status')}`",
        f"- Images present / listed: `{taco_report.get('num_images_present', 0)}` / `{taco_report.get('num_images_listed', 0)}`",
        f"- Missing images: `{taco_report.get('num_missing_images', 0)}`",
        f"- Annotations: `{taco_report.get('num_annotations', 0)}` (polygons: `{taco_report.get('polygon_annotations', 0)}`, RLE: `{taco_report.get('rle_annotations', 0)}`, invalid: `{taco_report.get('invalid_annotations', 0)}`)",
        f"- Categories: `{taco_report.get('num_categories', 0)}`\n",
        "## ZeroWaste-f",
        f"- Status: `{zw_report.get('status')}`",
        f"- Total images: `{zw_report.get('total_images', 0)}`",
        f"- Missing masks: `{zw_report.get('num_missing_masks', 0)}`",
        f"- Dimension mismatches: `{zw_report.get('num_dimension_mismatches', 0)}`",
        f"- Classes: `{zw_report.get('classes', {})}`",
    ]
    with (out_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect TACO and ZeroWaste datasets.")
    parser.add_argument("--taco-dir", type=Path, default=Path("datasets/TACO"))
    parser.add_argument("--zerowaste-dir", type=Path, default=Path("datasets/ZeroWaste"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/dataset_reports"))
    parser.add_argument("--no-db", action="store_true")
    args = parser.parse_args()

    db = None if args.no_db else DatabaseManager()
    taco_report = inspect_taco(args.taco_dir, db=db)
    zw_report = inspect_zerowaste(args.zerowaste_dir, db=db)
    write_inspection_reports(taco_report, zw_report, args.out_dir)
    print(f"Inspection reports saved to {args.out_dir}.")


if __name__ == "__main__":
    main()
