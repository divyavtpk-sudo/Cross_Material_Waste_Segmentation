# Database Documentation (`waste_project.db`)

## 1. Overview

The project uses SQLite (`database/waste_project.db`) via Python's built-in `sqlite3` module to track datasets, category mappings, image split assignments, model versions, inference predictions, and experimental evaluation metrics.

All database interactions are encapsulated in:
- `src/database/schema.sql`: Declarative table definitions, foreign keys, and indexes.
- `src/database/database_utils.py`: Path resolution from `configs/config.yaml`, `PRAGMA foreign_keys = ON` connection factory, atomic transaction context manager, and directory byte-size utilities.
- `src/database/db_manager.py`: Parameterized CRUD operations (`DatabaseManager`) with upsert conflict safety and automatic schema initialization on startup.
- `src/database/seed_database.py`: CLI initializer registering the `TACO` and `ZeroWaste` dataset metadata records.

## 2. Entity-Relationship Schema

1. **`datasets`** (`dataset_id` PK, `dataset_name` UNIQUE): Tracks source URL, version, local download path, disk size in bytes, image count, category count, download status, and inspection status.
2. **`categories`** (`category_id` PK, `original_dataset_name` FK → `datasets.dataset_name` ON DELETE CASCADE): Stores every raw class from TACO and ZeroWaste, its mapped common material name, common class ID, `known_or_held_out` status, and `mapping_confidence_status`.
3. **`images`** (`image_id` PK, `dataset_name` FK → `datasets.dataset_name` ON DELETE CASCADE): Stores original image filename, processed image path, converted mask path, width, height, split assignment (`train` / `val` / `test`), and processing status (`raw` / `processed` / `duplicate` / `failed`).
4. **`model_versions`** (`model_id` PK, `model_name` UNIQUE): Registers architecture, checkpoint file path, prototype bank path, calibration threshold, class count, training dataset, and status.
5. **`predictions`** (`prediction_id` PK, `model_id` FK → `model_versions.model_id` ON DELETE SET NULL): Stores uploaded filename, prediction timestamp, model version, output mask path, overlay panel path, and unknown-region percentage.
6. **`material_results`** (`result_id` PK, `prediction_id` FK → `predictions.prediction_id` ON DELETE CASCADE): Stores per-material pixel count, area percentage, and optional max prototype similarity score for each prediction.
7. **`experiments`** (`experiment_id` PK, `experiment_name` UNIQUE): Logs dataset used, training/testing domains, model architecture, serialized config JSON, `known_class_miou`, `unknown_iou`, `auroc`, `aupr`, `fpr95`, and `false_rejection_rate`.

## 3. Design & Integrity Rules

- **Foreign Keys Enforced**: Every connection executes `PRAGMA foreign_keys = ON;`.
- **No Binary BLOBs**: Only filesystem paths (`image_path`, `annotation_path`, `checkpoint_path`, `output_mask_path`) are stored in SQLite.
- **Transactional Safety**: All writes run inside `transaction(db_path)` with automatic rollback on exception.
- **Idempotency**: `upsert_*` and `bulk_upsert_*` methods handle re-runs safely without creating duplicate records.

## 4. Initialization & Pipeline Integration

```bash
python -m src.database.seed_database
```

`DatabaseManager()` is also invoked automatically by:
- `src/data/download_data.py` (records download location, byte size, and status)
- `src/data/inspect_data.py` (updates image/category counts and registers raw categories)
- `src/data/convert_masks.py` (registers processed image/mask paths, dimensions, and splits)
- `src/evaluation/evaluate.py` (logs experiment evaluation metrics)
- `src/inference/predict.py` and `app/streamlit_app.py` (saves predictions and material breakdowns)
