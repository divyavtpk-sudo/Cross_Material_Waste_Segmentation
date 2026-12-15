"""SQLite database manager for Cross-Material Open-Set Waste Segmentation."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Optional

from src.database.database_utils import (
    DEFAULT_SCHEMA_PATH,
    get_connection,
    resolve_db_path,
    transaction,
)


class DatabaseManager:
    """Manages schema initialization and parameterized CRUD across all 7 tables."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        schema_path: str | Path = DEFAULT_SCHEMA_PATH,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else resolve_db_path()
        self.schema_path = Path(schema_path)
        self.initialize_database()

    def initialize_database(self) -> None:
        """Create database file and tables if they do not exist."""
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with transaction(self.db_path) as conn:
            conn.executescript(schema_sql)
            conn.execute("PRAGMA foreign_keys = ON;")

    def _fetchall(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _fetchone(self, query: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(query, params).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 1. datasets
    # ------------------------------------------------------------------
    def upsert_dataset(
        self,
        dataset_name: str,
        source_url: str,
        download_location: str,
        version_info: Optional[str] = None,
        dataset_size_bytes: int = 0,
        num_images: int = 0,
        num_categories: int = 0,
        download_status: str = "pending",
        inspection_status: str = "pending",
    ) -> int:
        sql = """
        INSERT INTO datasets (
            dataset_name, source_url, version_info, download_location,
            dataset_size_bytes, num_images, num_categories,
            download_status, inspection_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(dataset_name) DO UPDATE SET
            source_url = excluded.source_url,
            version_info = COALESCE(excluded.version_info, datasets.version_info),
            download_location = excluded.download_location,
            dataset_size_bytes = excluded.dataset_size_bytes,
            num_images = excluded.num_images,
            num_categories = excluded.num_categories,
            download_status = excluded.download_status,
            inspection_status = excluded.inspection_status;
        """
        with transaction(self.db_path) as conn:
            conn.execute(
                sql,
                (
                    dataset_name,
                    source_url,
                    version_info,
                    str(download_location),
                    int(dataset_size_bytes),
                    int(num_images),
                    int(num_categories),
                    download_status,
                    inspection_status,
                ),
            )
            row = conn.execute(
                "SELECT dataset_id FROM datasets WHERE dataset_name = ?",
                (dataset_name,),
            ).fetchone()
            return int(row["dataset_id"])

    def get_dataset(self, dataset_name: str) -> Optional[dict[str, Any]]:
        return self._fetchone("SELECT * FROM datasets WHERE dataset_name = ?", (dataset_name,))

    def list_datasets(self) -> list[dict[str, Any]]:
        return self._fetchall("SELECT * FROM datasets ORDER BY dataset_id")

    def delete_dataset(self, dataset_name: str) -> int:
        with transaction(self.db_path) as conn:
            cur = conn.execute("DELETE FROM datasets WHERE dataset_name = ?", (dataset_name,))
            return cur.rowcount

    # ------------------------------------------------------------------
    # 2. categories
    # ------------------------------------------------------------------
    def upsert_category(
        self,
        original_category_name: str,
        original_dataset_name: str,
        mapped_material_category: Optional[str] = None,
        common_class_id: Optional[int] = None,
        known_or_held_out: str = "pending",
        mapping_confidence_status: str = "pending_review",
    ) -> int:
        sql = """
        INSERT INTO categories (
            original_category_name, original_dataset_name,
            mapped_material_category, common_class_id,
            known_or_held_out, mapping_confidence_status
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(original_dataset_name, original_category_name) DO UPDATE SET
            mapped_material_category = excluded.mapped_material_category,
            common_class_id = excluded.common_class_id,
            known_or_held_out = excluded.known_or_held_out,
            mapping_confidence_status = excluded.mapping_confidence_status;
        """
        with transaction(self.db_path) as conn:
            conn.execute(
                sql,
                (
                    original_category_name,
                    original_dataset_name,
                    mapped_material_category,
                    common_class_id,
                    known_or_held_out,
                    mapping_confidence_status,
                ),
            )
            row = conn.execute(
                """
                SELECT category_id FROM categories
                WHERE original_dataset_name = ? AND original_category_name = ?
                """,
                (original_dataset_name, original_category_name),
            ).fetchone()
            return int(row["category_id"])

    def bulk_upsert_categories(self, rows: Iterable[dict[str, Any]]) -> int:
        sql = """
        INSERT INTO categories (
            original_category_name, original_dataset_name,
            mapped_material_category, common_class_id,
            known_or_held_out, mapping_confidence_status
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(original_dataset_name, original_category_name) DO UPDATE SET
            mapped_material_category = excluded.mapped_material_category,
            common_class_id = excluded.common_class_id,
            known_or_held_out = excluded.known_or_held_out,
            mapping_confidence_status = excluded.mapping_confidence_status;
        """
        payload = [
            (
                r["original_category_name"],
                r["original_dataset_name"],
                r.get("mapped_material_category"),
                r.get("common_class_id"),
                r.get("known_or_held_out", "pending"),
                r.get("mapping_confidence_status", "pending_review"),
            )
            for r in rows
        ]
        if not payload:
            return 0
        with transaction(self.db_path) as conn:
            conn.executemany(sql, payload)
        return len(payload)

    def list_categories(self, dataset_name: Optional[str] = None) -> list[dict[str, Any]]:
        if dataset_name:
            return self._fetchall(
                "SELECT * FROM categories WHERE original_dataset_name = ? ORDER BY category_id",
                (dataset_name,),
            )
        return self._fetchall("SELECT * FROM categories ORDER BY original_dataset_name, category_id")

    # ------------------------------------------------------------------
    # 3. images
    # ------------------------------------------------------------------
    def upsert_image(
        self,
        original_image_filename: str,
        dataset_name: str,
        image_path: str,
        annotation_path: Optional[str] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        split_assignment: str = "unassigned",
        processing_status: str = "raw",
    ) -> int:
        sql = """
        INSERT INTO images (
            original_image_filename, dataset_name, image_path, annotation_path,
            image_width, image_height, split_assignment, processing_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(dataset_name, original_image_filename) DO UPDATE SET
            image_path = excluded.image_path,
            annotation_path = COALESCE(excluded.annotation_path, images.annotation_path),
            image_width = COALESCE(excluded.image_width, images.image_width),
            image_height = COALESCE(excluded.image_height, images.image_height),
            split_assignment = excluded.split_assignment,
            processing_status = excluded.processing_status;
        """
        with transaction(self.db_path) as conn:
            conn.execute(
                sql,
                (
                    original_image_filename,
                    dataset_name,
                    str(image_path),
                    str(annotation_path) if annotation_path else None,
                    image_width,
                    image_height,
                    split_assignment,
                    processing_status,
                ),
            )
            row = conn.execute(
                "SELECT image_id FROM images WHERE dataset_name = ? AND original_image_filename = ?",
                (dataset_name, original_image_filename),
            ).fetchone()
            return int(row["image_id"])

    def bulk_upsert_images(self, rows: Iterable[dict[str, Any]]) -> int:
        sql = """
        INSERT INTO images (
            original_image_filename, dataset_name, image_path, annotation_path,
            image_width, image_height, split_assignment, processing_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(dataset_name, original_image_filename) DO UPDATE SET
            image_path = excluded.image_path,
            annotation_path = COALESCE(excluded.annotation_path, images.annotation_path),
            image_width = COALESCE(excluded.image_width, images.image_width),
            image_height = COALESCE(excluded.image_height, images.image_height),
            split_assignment = excluded.split_assignment,
            processing_status = excluded.processing_status;
        """
        payload = [
            (
                r["original_image_filename"],
                r["dataset_name"],
                str(r["image_path"]),
                str(r["annotation_path"]) if r.get("annotation_path") else None,
                r.get("image_width"),
                r.get("image_height"),
                r.get("split_assignment", "unassigned"),
                r.get("processing_status", "raw"),
            )
            for r in rows
        ]
        if not payload:
            return 0
        with transaction(self.db_path) as conn:
            conn.executemany(sql, payload)
        return len(payload)

    def list_images(
        self,
        dataset_name: Optional[str] = None,
        split_assignment: Optional[str] = None,
        processing_status: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if dataset_name:
            clauses.append("dataset_name = ?")
            params.append(dataset_name)
        if split_assignment:
            clauses.append("split_assignment = ?")
            params.append(split_assignment)
        if processing_status:
            clauses.append("processing_status = ?")
            params.append(processing_status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._fetchall(f"SELECT * FROM images {where} ORDER BY image_id", tuple(params))

    def count_images_by_split(self, dataset_name: Optional[str] = None) -> list[dict[str, Any]]:
        if dataset_name:
            return self._fetchall(
                """
                SELECT dataset_name, split_assignment, processing_status, COUNT(*) AS count
                FROM images
                WHERE dataset_name = ?
                GROUP BY dataset_name, split_assignment, processing_status
                ORDER BY dataset_name, split_assignment
                """,
                (dataset_name,),
            )
        return self._fetchall(
            """
            SELECT dataset_name, split_assignment, processing_status, COUNT(*) AS count
            FROM images
            GROUP BY dataset_name, split_assignment, processing_status
            ORDER BY dataset_name, split_assignment
            """
        )

    # ------------------------------------------------------------------
    # 4 & 5. predictions + material_results
    # ------------------------------------------------------------------
    def insert_prediction(
        self,
        uploaded_image_filename: str,
        model_version: str,
        output_mask_path: str,
        overlay_image_path: Optional[str] = None,
        unknown_region_percentage: float = 0.0,
        model_id: Optional[int] = None,
        material_results: Optional[list[dict[str, Any]]] = None,
    ) -> int:
        pred_sql = """
        INSERT INTO predictions (
            uploaded_image_filename, model_version, model_id,
            output_mask_path, overlay_image_path, unknown_region_percentage
        ) VALUES (?, ?, ?, ?, ?, ?);
        """
        mat_sql = """
        INSERT INTO material_results (
            prediction_id, material_name, pixel_count, material_percentage, max_similarity_score
        ) VALUES (?, ?, ?, ?, ?);
        """
        with transaction(self.db_path) as conn:
            cur = conn.execute(
                pred_sql,
                (
                    uploaded_image_filename,
                    model_version,
                    model_id,
                    str(output_mask_path),
                    str(overlay_image_path) if overlay_image_path else None,
                    float(unknown_region_percentage),
                ),
            )
            pred_id = int(cur.lastrowid)
            if material_results:
                conn.executemany(
                    mat_sql,
                    [
                        (
                            pred_id,
                            m["material_name"],
                            int(m["pixel_count"]),
                            float(m["material_percentage"]),
                            m.get("max_similarity_score"),
                        )
                        for m in material_results
                    ],
                )
            return pred_id

    def get_prediction_with_materials(self, prediction_id: int) -> Optional[dict[str, Any]]:
        pred = self._fetchone("SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,))
        if pred is None:
            return None
        pred["material_results"] = self._fetchall(
            "SELECT * FROM material_results WHERE prediction_id = ? ORDER BY result_id",
            (prediction_id,),
        )
        return pred

    def list_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._fetchall(
            "SELECT * FROM predictions ORDER BY prediction_id DESC LIMIT ?",
            (int(limit),),
        )

    def delete_prediction(self, prediction_id: int) -> int:
        with transaction(self.db_path) as conn:
            cur = conn.execute("DELETE FROM predictions WHERE prediction_id = ?", (prediction_id,))
            return cur.rowcount

    # ------------------------------------------------------------------
    # 6. experiments
    # ------------------------------------------------------------------
    def upsert_experiment(
        self,
        experiment_name: str,
        dataset_used: str,
        training_domain: str,
        testing_domain: str,
        model_architecture: str,
        training_config: Optional[dict[str, Any] | str] = None,
        known_class_miou: Optional[float] = None,
        unknown_iou: Optional[float] = None,
        auroc: Optional[float] = None,
        aupr: Optional[float] = None,
        fpr95: Optional[float] = None,
        false_rejection_rate: Optional[float] = None,
    ) -> int:
        cfg_str = (
            json.dumps(training_config)
            if isinstance(training_config, dict)
            else training_config
        )
        sql = """
        INSERT INTO experiments (
            experiment_name, dataset_used, training_domain, testing_domain,
            model_architecture, training_config, known_class_miou, unknown_iou,
            auroc, aupr, fpr95, false_rejection_rate
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(experiment_name) DO UPDATE SET
            dataset_used = excluded.dataset_used,
            training_domain = excluded.training_domain,
            testing_domain = excluded.testing_domain,
            model_architecture = excluded.model_architecture,
            training_config = excluded.training_config,
            known_class_miou = excluded.known_class_miou,
            unknown_iou = excluded.unknown_iou,
            auroc = excluded.auroc,
            aupr = excluded.aupr,
            fpr95 = excluded.fpr95,
            false_rejection_rate = excluded.false_rejection_rate,
            experiment_timestamp = datetime('now');
        """
        with transaction(self.db_path) as conn:
            conn.execute(
                sql,
                (
                    experiment_name,
                    dataset_used,
                    training_domain,
                    testing_domain,
                    model_architecture,
                    cfg_str,
                    known_class_miou,
                    unknown_iou,
                    auroc,
                    aupr,
                    fpr95,
                    false_rejection_rate,
                ),
            )
            row = conn.execute(
                "SELECT experiment_id FROM experiments WHERE experiment_name = ?",
                (experiment_name,),
            ).fetchone()
            return int(row["experiment_id"])

    def list_experiments(self) -> list[dict[str, Any]]:
        return self._fetchall("SELECT * FROM experiments ORDER BY experiment_id DESC")

    # ------------------------------------------------------------------
    # 7. model_versions
    # ------------------------------------------------------------------
    def upsert_model_version(
        self,
        model_name: str,
        architecture: str,
        checkpoint_path: str,
        num_classes: int,
        prototype_file_path: Optional[str] = None,
        calibration_threshold: Optional[float] = None,
        training_dataset: Optional[str] = None,
        model_status: str = "registered",
    ) -> int:
        sql = """
        INSERT INTO model_versions (
            model_name, architecture, checkpoint_path, prototype_file_path,
            calibration_threshold, num_classes, training_dataset, model_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(model_name) DO UPDATE SET
            architecture = excluded.architecture,
            checkpoint_path = excluded.checkpoint_path,
            prototype_file_path = excluded.prototype_file_path,
            calibration_threshold = excluded.calibration_threshold,
            num_classes = excluded.num_classes,
            training_dataset = excluded.training_dataset,
            model_status = excluded.model_status;
        """
        with transaction(self.db_path) as conn:
            conn.execute(
                sql,
                (
                    model_name,
                    architecture,
                    str(checkpoint_path),
                    str(prototype_file_path) if prototype_file_path else None,
                    calibration_threshold,
                    int(num_classes),
                    training_dataset,
                    model_status,
                ),
            )
            row = conn.execute(
                "SELECT model_id FROM model_versions WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            return int(row["model_id"])

    def list_model_versions(self) -> list[dict[str, Any]]:
        return self._fetchall("SELECT * FROM model_versions ORDER BY model_id DESC")

    # ------------------------------------------------------------------
    # Summary counts
    # ------------------------------------------------------------------
    def get_table_counts(self) -> dict[str, int]:
        tables = [
            "datasets",
            "categories",
            "images",
            "predictions",
            "material_results",
            "experiments",
            "model_versions",
        ]
        conn = get_connection(self.db_path)
        try:
            counts: dict[str, int] = {}
            for tbl in tables:
                row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
                counts[tbl] = int(row["cnt"])
            return counts
        finally:
            conn.close()
