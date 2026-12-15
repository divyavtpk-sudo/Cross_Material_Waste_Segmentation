PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL UNIQUE,
    source_url TEXT NOT NULL,
    version_info TEXT,
    download_location TEXT NOT NULL,
    dataset_size_bytes INTEGER DEFAULT 0,
    num_images INTEGER DEFAULT 0,
    num_categories INTEGER DEFAULT 0,
    download_status TEXT NOT NULL DEFAULT 'pending',
    inspection_status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS categories (
    category_id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_category_name TEXT NOT NULL,
    original_dataset_name TEXT NOT NULL,
    mapped_material_category TEXT,
    common_class_id INTEGER,
    known_or_held_out TEXT NOT NULL DEFAULT 'pending',
    mapping_confidence_status TEXT NOT NULL DEFAULT 'pending_review',
    FOREIGN KEY (original_dataset_name)
        REFERENCES datasets (dataset_name)
        ON DELETE CASCADE
        ON UPDATE CASCADE,
    UNIQUE (original_dataset_name, original_category_name)
);

CREATE TABLE IF NOT EXISTS images (
    image_id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_image_filename TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    image_path TEXT NOT NULL,
    annotation_path TEXT,
    image_width INTEGER,
    image_height INTEGER,
    split_assignment TEXT NOT NULL DEFAULT 'unassigned',
    processing_status TEXT NOT NULL DEFAULT 'raw',
    FOREIGN KEY (dataset_name)
        REFERENCES datasets (dataset_name)
        ON DELETE CASCADE
        ON UPDATE CASCADE,
    UNIQUE (dataset_name, original_image_filename)
);

CREATE TABLE IF NOT EXISTS model_versions (
    model_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL UNIQUE,
    architecture TEXT NOT NULL,
    checkpoint_path TEXT NOT NULL,
    prototype_file_path TEXT,
    calibration_threshold REAL,
    num_classes INTEGER NOT NULL,
    training_dataset TEXT,
    training_timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    model_status TEXT NOT NULL DEFAULT 'registered'
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    uploaded_image_filename TEXT NOT NULL,
    prediction_timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    model_version TEXT NOT NULL,
    model_id INTEGER,
    output_mask_path TEXT NOT NULL,
    overlay_image_path TEXT,
    unknown_region_percentage REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (model_id)
        REFERENCES model_versions (model_id)
        ON DELETE SET NULL
        ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS material_results (
    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL,
    material_name TEXT NOT NULL,
    pixel_count INTEGER NOT NULL,
    material_percentage REAL NOT NULL,
    max_similarity_score REAL,
    FOREIGN KEY (prediction_id)
        REFERENCES predictions (prediction_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_name TEXT NOT NULL UNIQUE,
    dataset_used TEXT NOT NULL,
    training_domain TEXT NOT NULL,
    testing_domain TEXT NOT NULL,
    model_architecture TEXT NOT NULL,
    training_config TEXT,
    known_class_miou REAL,
    unknown_iou REAL,
    auroc REAL,
    aupr REAL,
    fpr95 REAL,
    false_rejection_rate REAL,
    experiment_timestamp TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_categories_dataset ON categories (original_dataset_name);
CREATE INDEX IF NOT EXISTS idx_categories_common_id ON categories (common_class_id);
CREATE INDEX IF NOT EXISTS idx_images_dataset_split ON images (dataset_name, split_assignment);
CREATE INDEX IF NOT EXISTS idx_images_status ON images (processing_status);
CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions (prediction_timestamp);
CREATE INDEX IF NOT EXISTS idx_material_results_pred ON material_results (prediction_id);
CREATE INDEX IF NOT EXISTS idx_experiments_name ON experiments (experiment_name);
