# Cross-Material Open-Set Segmentation for Recyclable Waste Streams

Research foundation for cross-domain and open-set semantic segmentation across **TACO** (in-the-wild litter) and **ZeroWaste-f** (industrial MRF conveyor waste), backed by SQLite metadata tracking (`database/waste_project.db`).

## Project Structure

- `configs/` — `config.yaml`, `taxonomy.json`, `experiment_config.yaml`
- `database/` — `waste_project.db` (SQLite database with 7 normalized tables)
- `datasets/` — `TACO/`, `ZeroWaste/`, `processed/{images,masks,splits}/`, and `dataset_reports/`
- `src/database/` — `schema.sql`, `db_manager.py`, `database_utils.py`, `seed_database.py`
- `src/data/` — `download_data.py`, `inspect_data.py`, `taxonomy_mapping.py`, `convert_masks.py`, `dataset.py`
- `src/models/` — `segmentation_model.py`, `prototype_module.py`, `open_set_model.py`
- `src/training/` — `train.py`, `losses.py`, `prototypes.py`
- `src/evaluation/` — `metrics.py`, `calibrate.py`, `evaluate.py`, `cross_domain.py`
- `src/visualization/` & `src/inference/` — `visualize_masks.py`, `predict.py`
- `app/` — `streamlit_app.py`
- `tests/` — `test_database.py`, `test_dataset.py`, `test_metrics.py`, `test_model.py`
- `reports/` — `dataset_analysis.md`, `database_documentation.md`, `taxonomy_report.md`, `methodology.md`, `limitations.md`

## Setup & Installation

```powershell
python -m pip install -r requirements.txt
```

*(On CPU-only Windows systems, install `torch` and `torchvision` from `https://download.pytorch.org/whl/cpu` if preferred.)*

## Database Initialization

```powershell
python -m src.database.seed_database
```

This creates `database/waste_project.db` with foreign-key enforcement enabled across `datasets`, `categories`, `images`, `predictions`, `material_results`, `experiments`, and `model_versions`.

## Dataset Acquisition, Inspection & Preprocessing

1. **Download official datasets (resumable, disk-space checked):**
   ```powershell
   python -m src.data.download_data --dataset all
   ```
2. **Inspect raw datasets and register categories in SQLite:**
   ```powershell
   python -m src.data.inspect_data
   ```
3. **Convert masks (512×512, nearest-neighbor masks, duplicate & dimension checks, reproducible splits, DB registration):**
   ```powershell
   python -m src.data.convert_masks
   ```

## Approved Material Taxonomy

- `0`: `Plastic`
- `1`: `Paper` *(TACO-only; excluded from shared-class cross-domain evaluation; secondary holdout in `open_set_paper_holdout`)*
- `2`: `Cardboard`
- `3`: `Metal`
- `4`: `Glass` *(primary held-out `UNKNOWN` class in open-set evaluation)*
- `5`: `Background`
- `254`: `UNKNOWN` *(open-set inference label)*
- `255`: `Ignore` *(unannotated / ambiguous composites / non-target litter)*

## Running Tests & Streamlit Dashboard

```powershell
python -m pytest -v
streamlit run app/streamlit_app.py
```

## Model Development (Next Stage)

```powershell
python -m src.training.train --config configs/config.yaml --experiment configs/experiment_config.yaml --exp-name zerowaste_to_taco
python -m src.training.train --config configs/config.yaml --experiment configs/experiment_config.yaml --exp-name open_set_paper_holdout
```
