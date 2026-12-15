"""Initialize and seed waste_project.db with base dataset records."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.database.database_utils import compute_directory_size, resolve_db_path
from src.database.db_manager import DatabaseManager


DEFAULT_DATASETS = [
    {
        "dataset_name": "TACO",
        "source_url": "https://doi.org/10.5281/zenodo.3587843",
        "version_info": "TACO v1.0 (Zenodo 3587843 / pedropro/TACO)",
        "download_location": "datasets/TACO",
    },
    {
        "dataset_name": "ZeroWaste",
        "source_url": "https://ai.bu.edu/zerowaste/",
        "version_info": "ZeroWaste-f (CVPR 2022 / dbash/zerowaste)",
        "download_location": "datasets/ZeroWaste",
    },
]


def seed_database(db_path: Path | None = None) -> DatabaseManager:
    """Create SQLite schema and register base TACO and ZeroWaste dataset entries."""
    resolved = db_path or resolve_db_path()
    db = DatabaseManager(db_path=resolved)
    for ds in DEFAULT_DATASETS:
        existing = db.get_dataset(ds["dataset_name"])
        loc = Path(ds["download_location"])
        size_bytes = compute_directory_size(loc)
        db.upsert_dataset(
            dataset_name=ds["dataset_name"],
            source_url=ds["source_url"],
            version_info=ds["version_info"],
            download_location=ds["download_location"],
            dataset_size_bytes=size_bytes,
            num_images=existing["num_images"] if existing else 0,
            num_categories=existing["num_categories"] if existing else 0,
            download_status=existing["download_status"] if existing else "pending",
            inspection_status=existing["inspection_status"] if existing else "pending",
        )
    return db


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize and seed waste_project.db.")
    parser.add_argument("--db-path", type=Path, default=None)
    args = parser.parse_args()

    db = seed_database(args.db_path)
    print(f"Database initialized at {db.db_path}")
    print("Table counts:", db.get_table_counts())


if __name__ == "__main__":
    main()
