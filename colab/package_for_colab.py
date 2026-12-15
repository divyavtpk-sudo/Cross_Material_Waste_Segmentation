"""Package code, configs, database, and preprocessed dataset for Google Colab GPU training."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "colab" / "waste_colab_bundle.zip"

INCLUDE_FILES = [
    "requirements.txt",
    "README.md",
    "database/waste_project.db",
]

INCLUDE_DIRS = [
    "src",
    "configs",
    "datasets/processed",
]

PRECOMPRESSED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".zip", ".gz"}


def collect_files(root: Path, code_only: bool = False) -> list[Path]:
    files: list[Path] = []
    for rel in INCLUDE_FILES:
        p = root / rel
        if p.is_file():
            files.append(p)
        else:
            print(f"[warn] Missing optional file: {rel}")

    dirs = ["src", "configs"] if code_only else INCLUDE_DIRS
    for rel_dir in dirs:
        d = root / rel_dir
        if not d.exists():
            raise FileNotFoundError(f"Required directory not found: {d}")
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
                continue
            files.append(p)
    return files


def build_bundle(out_path: Path = DEFAULT_OUT, code_only: bool = False) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = collect_files(ROOT, code_only=code_only)
    total_raw = sum(p.stat().st_size for p in files)
    print(f"Packaging {len(files)} files ({total_raw / (1024**2):.2f} MiB uncompressed) into {out_path}...")

    with zipfile.ZipFile(out_path, mode="w", allowZip64=True) as zf:
        for p in tqdm(files, desc="Zipping bundle", unit="file"):
            arcname = p.relative_to(ROOT).as_posix()
            compress_type = (
                zipfile.ZIP_STORED
                if p.suffix.lower() in PRECOMPRESSED_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            zf.write(p, arcname=arcname, compress_type=compress_type)

    zip_mb = out_path.stat().st_size / (1024**2)
    print(f"Created Colab bundle: {out_path} ({zip_mb:.2f} MiB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Colab training zip bundle.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Package only src/, configs/, and database/ (~1 MB) so Colab downloads datasets directly.",
    )
    args = parser.parse_args()
    out = args.out or (ROOT / "colab" / ("waste_code_only.zip" if args.code_only else "waste_colab_bundle.zip"))
    build_bundle(out, code_only=args.code_only)


if __name__ == "__main__":
    main()
