# Taxonomy Mapping & Experimental Protocol Report

## 1. Unified Common Taxonomy

Based on inspection of TACO (`60` original categories, `4,784` polygon annotations) and ZeroWaste-f (`5` semantic classes across `4,503` images), both datasets are aligned into the following approved common label space (`configs/taxonomy.json`):

| Common ID | Class Name | Description | Present in TACO | Present in ZeroWaste-f |
|---|---|---|---|---|
| `0` | `Plastic` | Rigid & soft plastics, bottles, films, bags, wrappers, caps, containers, Styrofoam | Yes | Yes (`rigid_plastic` + `soft_plastic`) |
| `1` | `Paper` | Printed paper, tissues, wrapping paper, paper bags, paper cups, paper straws | Yes | No |
| `2` | `Cardboard` | Corrugated cartons, meal/egg cartons, pizza boxes, toilet tubes, other cartons | Yes | Yes (`cardboard`) |
| `3` | `Metal` | Drink/food/aerosol cans, aluminum foil, metal caps/lids, pop tabs, scrap metal | Yes | Yes (`metal`) |
| `4` | `Glass` | Glass bottles, glass jars, glass cups, broken glass | Yes | No |
| `5` | `Background` | Conveyor belt, pavement, grass, unannotated surroundings | Yes | Yes (`background`) |
| `254` | `UNKNOWN` | Open-set prediction label emitted at inference for out-of-taxonomy / held-out regions | Eval target | Eval target |
| `255` | `Ignore` | Ambiguous composites, unannotated litter, and non-target waste excluded from loss/IoU | Yes | Supported |

## 2. Ambiguous, Composite, and Non-Target Categories

To avoid introducing noisy or physically inconsistent supervision, multi-material composites and non-recyclable/non-target categories are mapped to `255` (`Ignore`) during supervised training (`mapping_confidence_status` recorded in `waste_project.db`):

- **Ambiguous Multi-Material Composites (`ambiguous_composite` -> `255`)**:
  - `Drink carton` (`45` instances in TACO — Tetra Pak paperboard/plastic/foil laminate)
  - `Crisp packet` (`39` instances — metallized plastic film)
  - `Aluminium blister pack` (`6`), `Carded blister pack` (`1`), `Squeezable tube` (`7`), `Plastified paper bag` (`0`)
- **Non-Target / Unlabeled Waste (`non_target_ignored` / `unannotated_ignored` -> `255`)**:
  - `Cigarette` (`667`), `Unlabeled litter` (`517`), `Rope & strings` (`29`), `Food waste` (`8`), `Shoe` (`7`), `Battery` (`2`)

## 3. Experimental Protocol & Held-Out Open-Set Design

All original unified annotations (`0..5`, `255`) are preserved intact in `datasets/processed/masks/`. Held-out exclusions are enforced dynamically at dataset-loading time (`WasteSegmentationDataset` with `unknown_as_ignore=True` during training) so **held-out categories are never used during known-class training**:

1. **Primary Open-Set Experiment (`zerowaste_to_taco` & `open_set_glass_holdout`)**:
   - **Held-out unknown class**: `Glass` (`4`, absent from ZeroWaste-f, `254` instances in TACO).
   - **TACO-only category handling**: `Paper` (`1`, `246` instances in TACO, `0` in ZeroWaste-f) is preserved as a TACO-only category and **excluded from shared-class cross-domain evaluation** (`shared_cross_domain_classes: [0, 2, 3, 5]` = `Plastic`, `Cardboard`, `Metal`, `Background`).
2. **Secondary Open-Set Experiment (`open_set_paper_holdout`)**:
   - **Held-out unknown class**: `Paper` (`1`) strictly masked to `255` during training and evaluated as `UNKNOWN` (`254`) on TACO.

Full per-category mappings are exported in `datasets/dataset_reports/taxonomy_mapping.csv` and stored in the `categories` table of `database/waste_project.db`.
