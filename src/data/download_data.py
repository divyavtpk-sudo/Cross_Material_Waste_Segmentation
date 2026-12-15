"""Resumable dataset acquisition and DB registration for TACO and ZeroWaste."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import zipfile
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
import requests
from tqdm import tqdm

from src.database.database_utils import compute_directory_size
from src.database.db_manager import DatabaseManager


TACO_ZENODO_RECORD = "https://zenodo.org/api/records/3587843"
TACO_ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
)
ZEROWASTE_ZENODO_RECORD = "https://zenodo.org/api/records/6412647"
ZEROWASTE_ZIP_KEY = "zerowaste-f-final.zip"
ZEROWASTE_ZIP_PASSWORD = b"UP#1VuX409z4"


def check_disk_space(target_dir: Path, required_bytes: int) -> tuple[bool, int]:
    """Return (has_enough_space, free_bytes) requiring >= 2.2x archive size."""
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    return free_bytes >= int(required_bytes * 2.2), free_bytes


def resumable_download(
    url: str,
    dest: Path,
    expected_bytes: Optional[int] = None,
    chunk_size: int = 1024 * 1024,
    timeout: int = 60,
    max_retries: int = 12,
) -> bool:
    """Download a file with HTTP Range resume support, automatic retries, and size verification."""
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and expected_bytes and dest.stat().st_size == expected_bytes:
        print(f"[skip] {dest.name} already downloaded ({expected_bytes / (1024**2):.2f} MB).")
        return True

    for attempt in range(1, max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if expected_bytes and existing == expected_bytes:
            part_path.replace(dest)
            return True

        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416 and expected_bytes and existing >= expected_bytes:
                    part_path.replace(dest)
                    return True
                resp.raise_for_status()

                is_partial = resp.status_code == 206
                mode = "ab" if (existing > 0 and is_partial) else "wb"
                initial = existing if (existing > 0 and is_partial) else 0
                total_size = expected_bytes or (
                    int(resp.headers.get("Content-Length", 0)) + initial
                )

                with part_path.open(mode) as f, tqdm(
                    total=total_size or None,
                    initial=initial,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            if expected_bytes and part_path.stat().st_size != expected_bytes:
                print(
                    f"[warn] Incomplete download attempt {attempt}/{max_retries} for {dest.name}: "
                    f"{part_path.stat().st_size}/{expected_bytes} bytes."
                )
                time.sleep(min(5 * attempt, 30))
                continue

            part_path.replace(dest)
            return True
        except requests.RequestException as exc:
            print(f"[warn] Attempt {attempt}/{max_retries} failed for {dest.name}: {exc}")
            time.sleep(min(5 * attempt, 30))

    print(f"[error] Exhausted {max_retries} download retries for {url}.")
    return False


def _safe_extract_zip(zip_path: Path, dest_dir: Path, password: Optional[bytes] = None) -> bool:
    """Extract zip safely into dest_dir without overwriting existing files."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            for info in tqdm(members, desc=f"Extracting {zip_path.name}", unit="file"):
                target_path = (dest_dir / info.filename).resolve()
                if not str(target_path).startswith(str(dest_dir.resolve())):
                    raise RuntimeError(f"Unsafe zip path detected: {info.filename}")
                if info.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                if target_path.exists() and target_path.stat().st_size == info.file_size:
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with zf.open(info, pwd=password) as src, target_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                except RuntimeError:
                    # Fallback if archive is unencrypted despite password argument or vice versa
                    with zf.open(info) as src, target_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        return True
    except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
        print(f"[error] Extraction failed for {zip_path}: {exc}")
        return False


def _fetch_zenodo_file_info(
    record_url: str, key_name: str, max_retries: int = 5
) -> tuple[Optional[str], Optional[int]]:
    import time

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(record_url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            for fmeta in data.get("files", []):
                if fmeta.get("key") == key_name:
                    return fmeta["links"]["self"], int(fmeta["size"])
            return None, None
        except requests.RequestException as exc:
            print(f"[warn] Zenodo metadata attempt {attempt}/{max_retries} failed: {exc}")
            time.sleep(min(3 * attempt, 15))
    return None, None


def download_taco(taco_dir: Path, db: Optional[DatabaseManager] = None) -> bool:
    """Download official TACO archive from Zenodo and extract into datasets/TACO/."""
    taco_dir.mkdir(parents=True, exist_ok=True)
    ann_candidate = list(taco_dir.rglob("annotations.json"))
    if ann_candidate and compute_directory_size(taco_dir) > 100 * 1024 * 1024:
        print(f"TACO already appears extracted in {taco_dir}.")
        if db:
            db.upsert_dataset(
                dataset_name="TACO",
                source_url="https://doi.org/10.5281/zenodo.3587843",
                version_info="TACO v1.0 (Zenodo 3587843)",
                download_location=str(taco_dir),
                dataset_size_bytes=compute_directory_size(taco_dir),
                download_status="completed",
                inspection_status="pending",
            )
        return True

    url, expected_size = _fetch_zenodo_file_info(TACO_ZENODO_RECORD, "TACO.zip")
    if not url or not expected_size:
        if db:
            db.upsert_dataset(
                dataset_name="TACO",
                source_url="https://doi.org/10.5281/zenodo.3587843",
                download_location=str(taco_dir),
                download_status="failed",
            )
        return False

    ok_space, free_bytes = check_disk_space(taco_dir, expected_size)
    print(
        f"TACO archive size: {expected_size / (1024**3):.2f} GB | "
        f"Available disk space: {free_bytes / (1024**3):.2f} GB"
    )
    if not ok_space:
        print("[error] Insufficient disk space to download and extract TACO.zip.")
        return False

    zip_dest = taco_dir / "TACO.zip"
    if not resumable_download(url, zip_dest, expected_bytes=expected_size):
        if db:
            db.upsert_dataset(
                dataset_name="TACO",
                source_url="https://doi.org/10.5281/zenodo.3587843",
                download_location=str(taco_dir),
                dataset_size_bytes=compute_directory_size(taco_dir),
                download_status="failed",
            )
        return False

    extracted = _safe_extract_zip(zip_dest, taco_dir)
    if db:
        db.upsert_dataset(
            dataset_name="TACO",
            source_url="https://doi.org/10.5281/zenodo.3587843",
            version_info="TACO v1.0 (Zenodo 3587843)",
            download_location=str(taco_dir),
            dataset_size_bytes=compute_directory_size(taco_dir),
            download_status="completed" if extracted else "extraction_failed",
            inspection_status="pending",
        )
    return extracted


def download_zerowaste(zw_dir: Path, db: Optional[DatabaseManager] = None) -> bool:
    """Download ZeroWaste-f archive from Zenodo and extract into datasets/ZeroWaste/."""
    zw_dir.mkdir(parents=True, exist_ok=True)
    if list(zw_dir.rglob("sem_seg")):
        print(f"ZeroWaste-f already appears extracted in {zw_dir}.")
        if db:
            db.upsert_dataset(
                dataset_name="ZeroWaste",
                source_url="https://doi.org/10.5281/zenodo.6412647",
                version_info="ZeroWaste-f (Zenodo 6412647)",
                download_location=str(zw_dir),
                dataset_size_bytes=compute_directory_size(zw_dir),
                download_status="completed",
                inspection_status="pending",
            )
        return True

    url, expected_size = _fetch_zenodo_file_info(ZEROWASTE_ZENODO_RECORD, ZEROWASTE_ZIP_KEY)
    if not url or not expected_size:
        print(
            "[error] Unable to retrieve ZeroWaste-f archive metadata from Zenodo. "
            "Manual download URL: https://ai.bu.edu/zerowaste/ (Zenodo DOI: 10.5281/zenodo.6412647)."
        )
        if db:
            db.upsert_dataset(
                dataset_name="ZeroWaste",
                source_url="https://doi.org/10.5281/zenodo.6412647",
                download_location=str(zw_dir),
                download_status="failed",
            )
        return False

    ok_space, free_bytes = check_disk_space(zw_dir, expected_size)
    print(
        f"ZeroWaste-f archive size: {expected_size / (1024**3):.2f} GB | "
        f"Available disk space: {free_bytes / (1024**3):.2f} GB"
    )
    if not ok_space:
        print("[error] Insufficient disk space to download and extract zerowaste-f-final.zip.")
        return False

    zip_dest = zw_dir / ZEROWASTE_ZIP_KEY
    if not resumable_download(url, zip_dest, expected_bytes=expected_size):
        if db:
            db.upsert_dataset(
                dataset_name="ZeroWaste",
                source_url="https://doi.org/10.5281/zenodo.6412647",
                download_location=str(zw_dir),
                dataset_size_bytes=compute_directory_size(zw_dir),
                download_status="failed",
            )
        return False

    extracted = _safe_extract_zip(zip_dest, zw_dir, password=ZEROWASTE_ZIP_PASSWORD)
    if db:
        db.upsert_dataset(
            dataset_name="ZeroWaste",
            source_url="https://doi.org/10.5281/zenodo.6412647",
            version_info="ZeroWaste-f (Zenodo 6412647)",
            download_location=str(zw_dir),
            dataset_size_bytes=compute_directory_size(zw_dir),
            download_status="completed" if extracted else "extraction_failed",
            inspection_status="pending",
        )
    return extracted


def create_synthetic_datasets(
    taco_dir: Path,
    zw_dir: Path,
    num_samples: int = 12,
    seed: int = 42,
) -> None:
    """Create small synthetic TACO/ZeroWaste fixtures strictly for isolated unit tests."""
    import json

    rng = np.random.default_rng(seed)
    width, height = 256, 256

    taco_data_dir = taco_dir / "data"
    taco_data_dir.mkdir(parents=True, exist_ok=True)
    taco_categories = [
        {"id": 1, "name": "Clear plastic bottle", "supercategory": "Bottle"},
        {"id": 2, "name": "Plastic film", "supercategory": "Plastic film"},
        {"id": 3, "name": "Corrugated carton", "supercategory": "Carton"},
        {"id": 4, "name": "Drink can", "supercategory": "Can"},
        {"id": 5, "name": "Glass bottle", "supercategory": "Glass bottle"},
        {"id": 6, "name": "Normal paper", "supercategory": "Paper"},
    ]
    taco_colors = {
        1: (70, 130, 200),
        2: (180, 220, 230),
        3: (185, 135, 80),
        4: (160, 160, 175),
        5: (60, 150, 80),
        6: (230, 230, 220),
    }

    images_meta = []
    annotations_meta = []
    ann_id = 1
    for i in range(num_samples):
        fname = f"taco_syn_{i:04d}.png"
        bg = (int(rng.integers(50, 110)), int(rng.integers(60, 120)), int(rng.integers(40, 100)))
        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)

        chosen_cats = rng.choice([1, 2, 3, 4, 5, 6], size=2, replace=False)
        for idx, cat_id in enumerate(chosen_cats):
            x0 = int(rng.integers(20, 110)) + idx * 45
            y0 = int(rng.integers(30, 120))
            w = int(rng.integers(40, 80))
            h = int(rng.integers(40, 80))
            pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
            draw.polygon(pts, fill=taco_colors[int(cat_id)])
            flat_poly = [float(coord) for pt in pts for coord in pt]
            annotations_meta.append(
                {
                    "id": ann_id,
                    "image_id": i + 1,
                    "category_id": int(cat_id),
                    "segmentation": [flat_poly],
                    "area": float(w * h),
                    "bbox": [float(x0), float(y0), float(w), float(h)],
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        img.save(taco_data_dir / fname)
        images_meta.append({"id": i + 1, "file_name": fname, "width": width, "height": height})

    coco_payload = {
        "info": {"description": "Synthetic TACO test fixture"},
        "images": images_meta,
        "annotations": annotations_meta,
        "categories": taco_categories,
    }
    with (taco_dir / "annotations.json").open("w", encoding="utf-8") as f:
        json.dump(coco_payload, f, indent=2)

    zw_colors = {
        1: (60, 130, 210),
        2: (190, 140, 75),
        3: (170, 170, 185),
        4: (190, 225, 235),
    }
    split_counts = {
        "train": max(2, int(round(num_samples * 0.6))),
        "val": max(1, int(round(num_samples * 0.2))),
        "test": max(1, num_samples - max(2, int(round(num_samples * 0.6))) - max(1, int(round(num_samples * 0.2)))),
    }
    for split, count in split_counts.items():
        img_dir = zw_dir / split / "data"
        mask_dir = zw_dir / split / "sem_seg"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            fname = f"zw_{split}_{i:04d}.png"
            img = Image.new("RGB", (width, height), (35, 38, 42))
            mask = Image.new("L", (width, height), 0)
            img_draw = ImageDraw.Draw(img)
            mask_draw = ImageDraw.Draw(mask)
            chosen = rng.choice([1, 2, 3, 4], size=2, replace=False)
            for idx, zw_cls in enumerate(chosen):
                x0 = int(rng.integers(20, 100)) + idx * 50
                y0 = int(rng.integers(25, 110))
                w = int(rng.integers(45, 85))
                h = int(rng.integers(45, 85))
                box = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
                img_draw.polygon(box, fill=zw_colors[int(zw_cls)])
                mask_draw.polygon(box, fill=int(zw_cls))
            img.save(img_dir / fname)
            mask.save(mask_dir / fname)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official TACO and ZeroWaste-f datasets.")
    parser.add_argument("--dataset", choices=["taco", "zerowaste", "all"], default="all")
    parser.add_argument("--taco-dir", type=Path, default=Path("datasets/TACO"))
    parser.add_argument("--zerowaste-dir", type=Path, default=Path("datasets/ZeroWaste"))
    parser.add_argument("--no-db", action="store_true")
    parser.add_argument("--create-synthetic", action="store_true")
    parser.add_argument("--num-synthetic", type=int, default=12)
    args = parser.parse_args()

    if args.create_synthetic:
        create_synthetic_datasets(args.taco_dir, args.zerowaste_dir, num_samples=args.num_synthetic)
        return

    db = None if args.no_db else DatabaseManager()
    if args.dataset in ("taco", "all"):
        ok = download_taco(args.taco_dir, db=db)
        print(f"TACO download status: {'SUCCESS' if ok else 'FAILED'}")
    if args.dataset in ("zerowaste", "all"):
        ok = download_zerowaste(args.zerowaste_dir, db=db)
        print(f"ZeroWaste-f download status: {'SUCCESS' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
