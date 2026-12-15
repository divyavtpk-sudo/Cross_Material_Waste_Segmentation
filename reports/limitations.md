# Limitations and Known Failure Modes

## 1. Material Visual Ambiguity
- **Clear PET vs. Glass**: Transparent rigid plastics and clear glass share strong specular highlights and refraction patterns, especially when flattened or wet, leading to mutual confusion in RGB-only segmentation.
- **Soiled & Printed Packaging**: Heavily contaminated cardboard, food-stained films, and multi-layer laminates (e.g., Tetra Pak cartons) blur texture cues between `paper_cardboard`, `soft_plastic`, and `metal`.

## 2. Dataset & Annotation Constraints
- **TACO Polygon Overlap & Unlabeled Litter**: TACO includes an explicit `Unlabeled litter` category and occasional coarse polygons around cluttered scenes, introducing boundary label noise.
- **ZeroWaste Resolution & Conveyor Motion**: Industrial conveyor imagery exhibits motion blur and severe occlusion, meaning pixel-level ground truth is inherently coarser on fragmented debris.
- **No Spectral / Depth Modality**: RGB appearance alone cannot reliably distinguish chemically different polymers (e.g., PET vs. PP vs. PS) that share identical colors, unlike near-infrared (NIR) hyperspectral sorters.

## 3. Open-Set & Cross-Domain Sensitivity
- **Threshold Transfer Under Covariate Shift**: An unknown rejection threshold $\gamma$ calibrated on validation data from domain $\mathcal{D}_A$ can over-reject legitimate known objects in $\mathcal{D}_B$ when lighting or background textures shift dramatically.
- **Prototype Collapse for Rare Classes**: Classes with low pixel counts (e.g., `metal` or `glass` in small batches) receive noisy EMA prototype updates unless batch sampling or focal weighting is carefully tuned.

## 4. Recommended Mitigations
- Pair RGB segmentation with domain-randomized photometric/geometric augmentations and pseudo-unknown outlier exposure.
- Re-calibrate temperature $T$ and unknown threshold $\gamma$ on a small labeled target-domain validation slice whenever deploying to a new MRF facility.
