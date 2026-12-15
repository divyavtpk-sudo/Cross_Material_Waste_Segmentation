# Dataset Analysis: TACO and ZeroWaste-f

## 1. Dataset Summary & Integrity

| Metric | TACO (v1.0) | ZeroWaste-f (Deblurred) | Combined Processed |
|---|---|---|---|
| **Source** | Zenodo `3587843` / `pedropro/TACO` | Zenodo `6412647` / `ai.bu.edu/zerowaste/` | `datasets/processed/` (`512×512`) |
| **Disk Size (Raw + Archive)** | `5,466,473,644` bytes (~5.09 GiB) | `15,051,856,601` bytes (~14.02 GiB) | 6,003 image-mask pairs |
| **Images Present / Listed** | `1,500` / `1,500` (`0` missing) | `4,503` / `4,503` (`0` missing) | `6,003` (`0` duplicates, `0` failed) |
| **Annotation Format** | COCO JSON polygons (`4,784` valid polygons, `0` invalid) | Semantic PNG masks (`sem_seg`) + COCO `labels.json` | Single-channel `uint8` PNG masks |
| **Original Categories** | `60` fine categories (`28` supercategories) | `5` semantic classes (`0..4`) | `6` known classes + `255` Ignore |
| **Dimension Mismatches** | `0` | `0` | `0` |
| **Split Breakdown (Train / Val / Test)** | `1,050` / `225` / `225` | `3,001` / `570` / `929` *(3 cross-split duplicates quarantined)* | `4,051` / `795` / `1,154` (`6,000` active) |

## 2. Original Category & Instance Breakdown

### ZeroWaste-f Classes (`4,503` images)
- `background` (`0`): `7,757,341,780` raw pixels
- `cardboard` (`2`): `17,751` instances (`1,004,052,017` raw pixels)
- `soft_plastic` (`4`): `6,864` instances (`499,524,891` raw pixels)
- `rigid_plastic` (`1`): `1,769` instances (`67,346,189` raw pixels)
- `metal` (`3`): `382` instances (`9,155,923` raw pixels — severely underrepresented)

### TACO Top Supercategories (`1,500` images, `4,784` polygons)
- `Plastic bag & wrapper`: `850` | `Cigarette`: `667` | `Unlabeled litter`: `517` | `Bottle`: `439` | `Bottle cap`: `289`
- `Can`: `273` | `Other plastic`: `273` | `Carton`: `251` | `Cup`: `192` | `Straw`: `161`
- `Paper`: `148` | `Broken glass`: `138` | `Styrofoam piece`: `112` | `Pop tab`: `99` | `Lid`: `87`
- `Plastic container`: `72` | `Aluminium foil`: `62` | `Plastic utensils`: `37` | `Rope & strings`: `29` | `Paper bag`: `27`
- `Scrap metal`: `20` | `Food waste`: `8` | `Squeezable tube`: `7` | `Shoe`: `7` | `Blister pack`: `7` | `Glass jar`: `6` | `Plastic glooves`: `4` | `Battery`: `2`
- Note: `Plastified paper bag` has `0` instances in `annotations.json`.

## 3. Unified Processed Pixel Distribution (`512×512`)

| Unified ID | Class Name | Processed Pixels (`6,003` images) | Share (%) | Cross-Domain Role |
|---|---|---|---|---|
| `0` | `Plastic` | `82,419,849` | `5.24%` | Shared (`TACO` + `ZeroWaste`) |
| `1` | `Paper` | `1,395,890` | `0.09%` | TACO-only (excluded from shared eval; secondary open-set holdout) |
| `2` | `Cardboard` | `129,618,162` | `8.24%` | Shared (`TACO` + `ZeroWaste`) |
| `3` | `Metal` | `3,124,927` | `0.20%` | Shared (`TACO` + `ZeroWaste`) |
| `4` | `Glass` | `612,983` | `0.04%` | TACO-only; **Primary held-out `UNKNOWN` class** |
| `5` | `Background` | `1,355,403,178` | `86.13%` | Shared (`TACO` + `ZeroWaste`) |
| `255` | `Ignore` | `1,075,443` | `0.07%` | Ambiguous composites & non-target litter |

## 4. Missing Classes & Dataset Limitations

1. **Missing Classes in ZeroWaste-f**: ZeroWaste-f contains zero `Paper` (`1`) and zero `Glass` (`4`) annotations. `Glass` serves as the primary held-out `UNKNOWN` category in open-set cross-domain experiments, while `Paper` is preserved as a TACO-only category (excluded from shared-class cross-domain mIoU and evaluated in the secondary `open_set_paper_holdout` experiment).
2. **Severe Class Imbalance**: `Background` comprises `86.13%` of pixels, whereas `Glass` (`0.04%`), `Paper` (`0.09%`), and `Metal` (`0.20%`) occupy small pixel fractions, requiring Dice/weighted loss terms during DeepLabV3 training.
3. **Domain Shift**: TACO images average `3189.3 × 2858.4` pixels in natural outdoor environments, whereas ZeroWaste-f captures cluttered industrial conveyor streams under artificial lighting.
