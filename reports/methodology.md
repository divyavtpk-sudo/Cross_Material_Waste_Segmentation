# Methodology: Prototype-Augmented Open-Set Waste Segmentation

## 1. Problem Formulation

Given an RGB waste image $x \in \mathbb{R}^{3 \times H \times W}$ from either domain $\mathcal{D}_{\text{TACO}}$ or $\mathcal{D}_{\text{ZeroWaste}}$, the goal is to predict a dense semantic map $\hat{y} \in (\mathcal{Y}_{\text{known}} \cup \{\text{unknown}\})^{H \times W}$, where $\mathcal{Y}_{\text{known}}$ denotes known material categories seen during training and `unknown` (`254`) flags out-of-taxonomy or cross-domain novel materials.

## 2. Architecture (`src/models/`)

1. **Backbone & Segmentation Decoder (`WasteSegmentationModel`)**:
   - Supports `segmentation_models_pytorch` architectures (`DeepLabV3Plus`, `UNet`, `FPN`, `SegFormer`) with ImageNet-pretrained encoders (default `resnet50`), plus a `torchvision` fallback (`deeplabv3_resnet50`).
   - Splits predictions into a standard dense classification head $\mathbf{z} \in \mathbb{R}^{K \times H \times W}$ and a $1\times 1$ Conv-BN-ReLU-Conv projection head producing L2-normalized pixel embeddings $\mathbf{e}_{i,j} \in \mathbb{S}^{D-1}$ ($D=256$).
2. **Class Prototype Bank (`PrototypeModule`)**:
   - Maintains unit-norm class prototypes $\{\mathbf{p}_c\}_{c=0}^{K-1}$ updated via Exponential Moving Average (EMA) during training (`src/training/prototypes.py`).
   - Computes pixel-wise cosine similarity maps $s_c(i,j) = \langle \mathbf{e}_{i,j}, \mathbf{p}_c \rangle / \tau_p$.
3. **Open-Set Fusion & Unknown Scoring (`OpenSetWasteSegmenter`)**:
   - Fuses classifier logits with scaled prototype similarities: $\tilde{\mathbf{z}} = \mathbf{z} + \alpha \cdot \mathbf{s}$.
   - Scores pixel-level novelty by combining normalized energy uncertainty and prototype cosine distance:
     $$u(i,j) = \frac{1}{2}\left(1 - \max_c \text{softmax}(\tilde{\mathbf{z}}_{i,j}/T)_c\right) + \frac{1}{2}\left(1 - \max_c \langle \mathbf{e}_{i,j}, \mathbf{p}_c \rangle\right)$$
   - Pixels exceeding calibrated threshold $\gamma$ are assigned `unknown_material` (`254`).

## 3. Training Objectives (`src/training/losses.py`)

The total loss combines four weighted components:
- **Cross-Entropy Loss** (ignoring `255` and held-out unknown pixels)
- **Multi-Class Soft Dice Loss** to counter severe foreground-background and rare-material imbalance (e.g., `metal`, `glass`)
- **Prototype Contrastive Loss** pulling pixel embeddings toward their ground-truth class prototype while separating inter-class prototypes
- **Energy Margin Regularization** bounding known-pixel energy below a reference margin

## 4. Calibration & Cross-Domain Protocol (`src/evaluation/`)

- **Post-Hoc Calibration (`calibrate.py`)**: Fits scalar temperature $T$ via validation NLL minimization and selects $\gamma$ at the target TPR (`0.95`) or maximum Youden's $J$.
- **Evaluation (`evaluate.py`, `cross_domain.py`)**: Reports closed-set mIoU, per-class IoU, Dice, pixel accuracy, Expected Calibration Error (ECE), open-set AUROC/AUPR/FPR@95TPR, and cross-domain $\Delta\text{mIoU}$.
