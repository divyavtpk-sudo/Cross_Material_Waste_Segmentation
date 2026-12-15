# TACO & ZeroWaste Label Harmonization & Mask Verification Report

## 1. Executive Summary

- **Original TACO categories extracted from `annotations.json`**: **60** (`4,784` polygon instances across `1,500` images; `Plastified paper bag` has `0` instances).
- **Original ZeroWaste-f categories extracted from `labels.json` & `sem_seg/`**: **5** (`4` explicit object classes in `labels.json`: `rigid_plastic`, `cardboard`, `metal`, `soft_plastic` totaling `26,766` instances across `4,503` images, plus implicit semantic class `0: background`).
- **Confirmed high-confidence single-material / background mappings**: **47** (`42` TACO + `5` ZeroWaste).
- **Borderline mapped TACO categories flagged for review**: **6** (`Paper cup`, `Meal carton`, `Other carton`, `Styrofoam piece`, `Foam cup`, `Foam food container`).
- **Ignored TACO categories (`ignore_index=255`)**: **12** (`6` multi-material composites + `5` non-target waste + `1` unlabeled litter).
- **Dataset-specific categories**: `Glass` (`4` TACO categories, `254` instances) and `Paper` (`7` TACO categories, `246` instances) exist **only in TACO**; `ZeroWaste` contains `0` `Glass` and `0` `Paper` pixels.

## 2. Genuine Cross-Dataset Class Availability

| Common ID | Class Name | TACO Processed Pixels (`1,500` imgs) | ZeroWaste Processed Pixels (`4,500` active imgs) | Genuinely Shared? | Experimental Role |
|---|---|---|---|---|---|
| `0` | `Plastic` | `10,725,779` | `71,651,260` | **Yes** | Shared known class |
| `1` | `Paper` | `1,395,890` | `0` | **No (TACO-only)** | Excluded from shared mIoU; secondary holdout (`open_set_paper_holdout`) |
| `2` | `Cardboard` | `2,641,886` | `126,935,022` | **Yes** | Shared known class |
| `3` | `Metal` | `1,966,564` | `1,158,363` | **Yes** | Shared known class |
| `4` | `Glass` | `612,983` | `0` | **No (TACO-only)** | Primary open-set `UNKNOWN` holdout (`zerowaste_to_taco`, `open_set_glass_holdout`) |
| `5` | `Background` | `374,797,455` | `979,903,355` | **Yes** | Shared background class |
| `255` | `Ignore` | `1,075,443` | `0` | TACO composites/litter | Excluded from loss & open-set unknown metrics |

## 3. Processed Mask Consistency Audit (`6,000` active masks + `3,898` eval masks)

1. **Class ID Consistency**: Across all `1,500` TACO masks and `4,500` active ZeroWaste masks in `datasets/processed/masks/`, **0 invalid pixel values** were found (`allowed = {0, 1, 2, 3, 4, 5, 255}`).
2. **Cross-Dataset Equivalence**:
   - ZeroWaste `rigid_plastic (1)` and `soft_plastic (4)` both map consistently to `0` (`Plastic`), matching TACO's `23` plastic categories.
   - ZeroWaste `cardboard (2)` maps to `2` (`Cardboard`), matching TACO's `6` carton categories.
   - ZeroWaste `metal (3)` maps to `3` (`Metal`), matching TACO's `8` metal categories.
   - ZeroWaste `background (0)` maps to `5` (`Background`), matching TACO's background canvas (`5`).
3. **One-to-One Category Determinism**: No original category maps to two different common IDs, and no distinct materials (e.g., `Paper` vs `Cardboard`, `Glass` vs `Plastic`) are merged.
4. **Composite, Ignore, and Unknown Separation**:
   - Preserved original masks in `datasets/processed/masks/` contain **0** pixels with `254` (`UNKNOWN`) and preserve all `1,075,443` `Ignore (255)` pixels cleanly.
   - `datasets/processed/eval_masks/glass_holdout/` (`1,949` val/test masks) contains strictly `[0, 1, 2, 3, 5, 254, 255]` (`4 -> 254`).
   - `datasets/processed/eval_masks/paper_holdout/` (`1,949` val/test masks) contains strictly `[0, 2, 3, 4, 5, 254, 255]` (`1 -> 254`).

## 4. Generated Report Artifacts

1. `datasets/dataset_reports/complete_label_mapping.csv` (`65` rows)
2. `datasets/dataset_reports/taco_category_report.csv` (`60` rows)
3. `datasets/dataset_reports/zerowaste_category_report.csv` (`5` rows)
4. `datasets/dataset_reports/label_mismatch_report.md`
5. `datasets/dataset_reports/label_harmonization_report.md`
