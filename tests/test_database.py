"""Unit tests for SQLite schema creation, CRUD operations, foreign keys, and rollbacks."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database.database_utils import get_connection
from src.database.db_manager import DatabaseManager


def test_database_creation_and_tables(tmp_path: Path) -> None:
    db_file = tmp_path / "waste_project.db"
    db = DatabaseManager(db_path=db_file)
    assert db_file.exists()

    expected = {
        "datasets",
        "categories",
        "images",
        "predictions",
        "material_results",
        "experiments",
        "model_versions",
    }
    conn = get_connection(db_file)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
        found = {r["name"] for r in rows}
        assert expected.issubset(found)
        fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1
    finally:
        conn.close()


def test_crud_and_duplicate_handling(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test.db")
    ds_id_1 = db.upsert_dataset(
        dataset_name="TACO",
        source_url="https://doi.org/10.5281/zenodo.3587843",
        download_location="datasets/TACO",
        dataset_size_bytes=1024,
        num_images=10,
        num_categories=5,
        download_status="completed",
        inspection_status="completed",
    )
    ds_id_2 = db.upsert_dataset(
        dataset_name="TACO",
        source_url="https://doi.org/10.5281/zenodo.3587843",
        download_location="datasets/TACO",
        dataset_size_bytes=2048,
        num_images=15,
        num_categories=6,
        download_status="completed",
        inspection_status="completed",
    )
    assert ds_id_1 == ds_id_2
    rec = db.get_dataset("TACO")
    assert rec is not None
    assert rec["num_images"] == 15
    assert rec["dataset_size_bytes"] == 2048

    db.upsert_category(
        original_category_name="Clear plastic bottle",
        original_dataset_name="TACO",
        mapped_material_category="Plastic",
        common_class_id=0,
        known_or_held_out="known",
        mapping_confidence_status="approved",
    )
    cats = db.list_categories("TACO")
    assert len(cats) == 1
    assert cats[0]["mapped_material_category"] == "Plastic"

    db.upsert_image(
        original_image_filename="img_001.jpg",
        dataset_name="TACO",
        image_path="datasets/processed/images/taco_000001.png",
        annotation_path="datasets/processed/masks/taco_000001.png",
        image_width=512,
        image_height=512,
        split_assignment="train",
        processing_status="processed",
    )
    imgs = db.list_images(dataset_name="TACO", split_assignment="train")
    assert len(imgs) == 1
    assert imgs[0]["image_width"] == 512


def test_foreign_key_enforcement_and_cascade(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "fk_test.db")
    # Inserting category for non-existent dataset must fail due to FK
    with pytest.raises(sqlite3.IntegrityError):
        db.upsert_category(
            original_category_name="Bottle",
            original_dataset_name="NON_EXISTENT",
        )

    model_id = db.upsert_model_version(
        model_name="deeplabv3_v1",
        architecture="deeplabv3_resnet50",
        checkpoint_path="checkpoints/best_model.pt",
        num_classes=5,
        training_dataset="TACO+ZeroWaste",
    )
    pred_id = db.insert_prediction(
        uploaded_image_filename="sample.png",
        model_version="deeplabv3_v1",
        model_id=model_id,
        output_mask_path="results/predictions/sample_mask.png",
        overlay_image_path="results/predictions/sample_panel.png",
        unknown_region_percentage=12.5,
        material_results=[
            {
                "material_name": "Plastic",
                "pixel_count": 5000,
                "material_percentage": 50.0,
                "max_similarity_score": 0.91,
            },
            {
                "material_name": "Metal",
                "pixel_count": 3750,
                "material_percentage": 37.5,
                "max_similarity_score": 0.84,
            },
        ],
    )
    fetched = db.get_prediction_with_materials(pred_id)
    assert fetched is not None
    assert len(fetched["material_results"]) == 2

    # Deleting prediction cascades to material_results
    assert db.delete_prediction(pred_id) == 1
    assert db.get_prediction_with_materials(pred_id) is None

    exp_id = db.upsert_experiment(
        experiment_name="taco_to_zerowaste_v1",
        dataset_used="TACO+ZeroWaste",
        training_domain="taco",
        testing_domain="zerowaste",
        model_architecture="deeplabv3_resnet50",
        training_config={"lr": 3e-4, "epochs": 40},
        known_class_miou=0.68,
        unknown_iou=0.41,
        auroc=0.87,
        aupr=0.79,
        fpr95=0.22,
        false_rejection_rate=0.05,
    )
    assert exp_id >= 1
    assert len(db.list_experiments()) == 1
