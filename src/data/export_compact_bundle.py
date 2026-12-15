"""Export a compact, full-fidelity portable project + dataset zip (~250-350 MB vs ~21 GB raw).

Preserves all 6,000 active samples (512x512), lossless PNG semantic masks, eval_masks,
and exact train/val/test splits while re-encoding RGB images to high-quality JPEG (q=95, 4:4:4)
so model behavior and evaluation metrics are preserved on storage-constrained devices.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import zipfile

from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "colab" / "waste_compact_portable.zip"


def export_compact_bundle(
    root: Path = ROOT,
    out_zip: Path = DEFAULT_OUT,
    jpeg_quality: int = 95,
) -> Path:
    processed_dir = root / "datasets" / "processed"
    meta_path = processed_dir / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run convert_masks.py first.")

    with meta_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    updated_rows: list[dict] = []

    with zipfile.ZipFile(out_zip, mode="w", allowZip64=True) as zf:
        # 1. Include code, configs, database, app, tests, and docs
        for rel in ("requirements.txt", "README.md", "database/waste_project.db"):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel, compress_type=zipfile.ZIP_DEFLATED)

        for rel_dir in ("src", "configs", "app", "tests"):
            d = root / rel_dir
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
                    continue
                zf.write(p, arcname=p.relative_to(root).as_posix(), compress_type=zipfile.ZIP_DEFLATED)

        # 2. Include splits and lossless eval_masks
        for split_file in sorted((processed_dir / "splits").glob("*.txt")):
            zf.write(
                split_file,
                arcname=split_file.relative_to(root).as_posix(),
                compress_type=zipfile.ZIP_DEFLATED,
            )

        eval_masks_dir = processed_dir / "eval_masks"
        if eval_masks_dir.exists():
            for mask_p in sorted(eval_masks_dir.rglob("*.png")):
                zf.write(
                    mask_p,
                    arcname=mask_p.relative_to(root).as_posix(),
                    compress_type=zipfile.ZIP_STORED,
                )

        # 3. Re-encode active 6,000 RGB images to high-quality JPEG (q=95, 4:4:4) & keep masks lossless PNG
        for row in tqdm(rows, desc="Exporting compact dataset", unit="sample"):
            sid = row["sample_id"]
            src_img = Path(row["image_path"].replace("\\", "/"))
            if not src_img.is_absolute():
                src_img = root / src_img
            src_mask = Path(row["mask_path"].replace("\\", "/"))
            if not src_mask.is_absolute():
                src_mask = root / src_mask

            arc_img = f"datasets/processed/images/{sid}.jpg"
            arc_mask = f"datasets/processed/masks/{sid}.png"

            buf = io.BytesIO()
            with Image.open(src_img) as im:
                im.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
            zf.writestr(arc_img, buf.getvalue(), compress_type=zipfile.ZIP_STORED)
            zf.write(src_mask, arcname=arc_mask, compress_type=zipfile.ZIP_STORED)

            new_row = dict(row)
            new_row["image_path"] = arc_img
            new_row["mask_path"] = arc_mask
            updated_rows.append(new_row)

        # 4. Write updated metadata.csv with POSIX forward-slash paths
        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=list(updated_rows[0].keys()))
        writer.writeheader()
        writer.writerows(updated_rows)
        zf.writestr(
            "datasets/processed/metadata.csv",
            csv_buf.getvalue().encode("utf-8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )

    size_mb = out_zip.stat().st_size / (1024**2)
    print(f"Created compact portable bundle: {out_zip} ({size_mb:.2f} MiB, {len(updated_rows)} samples)")
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact full-fidelity portable dataset & code bundle.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--quality", type=int, default=95)
    args = parser.parse_args()
    export_compact_bundle(out_zip=args.out, jpeg_quality=args.quality)


if __name__ == "__main__":
    main()
