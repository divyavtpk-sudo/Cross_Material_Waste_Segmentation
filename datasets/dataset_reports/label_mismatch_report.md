# Cross-Dataset Label Mismatch & Ambiguity Report

## 1. Categories Appearing Only in TACO (`43` non-ZeroWaste-stream categories)

ZeroWaste-f annotates only `rigid_plastic`, `soft_plastic`, `cardboard`, `metal`, and implicit `background` (`0`). The following TACO categories have **no counterpart** in ZeroWaste-f:

- **Glass (`4`, `254` instances — Primary Open-Set Holdout)**: `Glass bottle` (`104`), `Broken glass` (`138`), `Glass cup` (`6`), `Glass jar` (`6`).
- **Paper (`1`, `246` instances — TACO-Only, Secondary Holdout)**: `Normal paper` (`82`), `Paper cup` (`67`), `Tissues` (`42`), `Paper bag` (`27`), `Magazine paper` (`12`), `Wrapping paper` (`12`), `Paper straw` (`4`).
- **Composites & Non-Target Litter (`255`, `1,328` instances)**:
  - *Composites (`98` instances)*: `Drink carton` (`45`), `Crisp packet` (`39`), `Squeezable tube` (`7`), `Aluminium blister pack` (`6`), `Carded blister pack` (`1`), `Plastified paper bag` (`0`).
  - *Non-target / unannotated (`1,230` instances)*: `Cigarette` (`667`), `Unlabeled litter` (`517`), `Rope & strings` (`29`), `Food waste` (`8`), `Shoe` (`7`), `Battery` (`2`).

## 2. Categories Appearing Only in ZeroWaste-f (Sub-Stream Split)

ZeroWaste-f does not introduce any material *class* absent from TACO, but splits `Plastic` into two industrial conveyor sub-streams that TACO represents by object shape:
- `rigid_plastic` (`id=1`, `1,769` instances)
- `soft_plastic` (`id=4`, `6,864` instances)

## 3. Categories Present in Both Datasets with Different Names

| Common Material (`ID`) | ZeroWaste Original Label(s) | TACO Original Labels (Sample / Count) | Normalization Notes |
|---|---|---|---|
| **Plastic (`0`)** | `rigid_plastic` (`1,769`), `soft_plastic` (`6,864`) | `23` object/polymer categories (`Clear plastic bottle`: 285, `Plastic film`: 451, `Other plastic`: 273, `Other plastic wrapper`: 260, `Plastic bottle cap`: 209, `Plastic straw`: 157, `Styrofoam piece`: 112, `Plastic glooves`: 4, etc.) | `snake_case` vs mixed case/hyphens; typo `glooves` -> `gloves`. |
| **Cardboard (`2`)** | `cardboard` (`17,751`) | `6` carton categories (`Other carton`: 93, `Corrugated carton`: 64, `Meal carton`: 30, `Egg carton`: 11, `Toilet tube`: 5, `Pizza box`: 3) | ZeroWaste uses material name `cardboard`; TACO uses packaging object names (`*carton`, `Pizza box`, `Toilet tube`). |
| **Metal (`3`)** | `metal` (`382`) | `8` metal categories (`Drink can`: 229, `Pop tab`: 99, `Metal bottle cap`: 80, `Aluminium foil`: 62, `Food Can`: 34, `Scrap metal`: 20, `Aerosol`: 10, `Metal lid`: 10) | Inconsistent casing (`Food Can` vs `Drink can`); UK spelling `Aluminium` (`Aluminium foil`). |
| **Background (`5`)** | `background` (implicit `sem_seg=0` across `4,503` masks) | Unannotated scene background canvas | ZeroWaste `sem_seg=0` is not listed inside `labels.json` (`categories` has IDs `1..4` only). |

## 4. Ambiguous, Multi-Material, and Unsafe Categories

### A. Currently Excluded via `ignore_index = 255` (`12` TACO categories)
1. **Multi-Material Composites (`6` categories, `98` active instances)**:
   - `Drink carton` (`45`) — paperboard + polyethylene + aluminum foil (Tetra Pak).
   - `Crisp packet` (`39`) — metallized polymer film.
   - `Squeezable tube` (`7`) — polymer/foil laminate.
   - `Aluminium blister pack` (`6`) & `Carded blister pack` (`1`) — foil/cardboard + plastic blister.
   - `Plastified paper bag` (`0` instances in dataset) — coated paper/plastic composite.
2. **Non-Target / Unlabeled (`6` categories, `1,230` instances)**:
   - `Cigarette` (`667`), `Unlabeled litter` (`517`), `Rope & strings` (`29`), `Food waste` (`8`), `Shoe` (`7`), `Battery` (`2`).

### B. Borderline Categories Mapped Under Prior Approval — Flagged for Confirmation (`6` TACO categories)
1. `Paper cup` (`67` instances, `62` images) — currently mapped to `Paper (1)`, though disposable cups often contain a thin PE/PLA moisture barrier.
2. `Other carton` (`93` instances, `79` images) & `Meal carton` (`30` instances, `27` images) — currently mapped to `Cardboard (2)`, though some takeaway cartons may be coated paperboard.
3. `Styrofoam piece` (`112`), `Foam cup` (`13`), `Foam food container` (`15`) — currently mapped to `Plastic (0)` (expanded polystyrene polymer), visually distinct from rigid/film plastics.
