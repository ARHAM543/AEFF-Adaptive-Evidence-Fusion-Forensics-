# AEFF — Adaptive Evidence-Fusion Forensics

**Adaptive Evidence-Fusion Forensics (AEFF)** is a multi-branch deepfake & synthetic-image forensics framework that integrates spatial, frequency, noise-residual, and representation-level cues through an adaptive evidence-fusion network. It performs hierarchical forensic attribution (**Authenticity → Generative Family → Generator Attribution**) alongside **Open-Set Recognition**.

---

## Architecture Diagram

![AEFF System Architecture](results/Architecture-AEFF.jpg)

```mermaid
flowchart TD
    IMG["Input Image (RGB 3x224x224)"] --> SP["Spatial Branch<br/>EfficientNet-B0 (1280-D)"]
    IMG --> FFT["2D FFT Log-Spectrum<br/>(1x224x224)"] --> FR["Frequency Branch<br/>CNN (256-D)"]
    IMG --> LAP["Laplacian High-Pass Residual<br/>(3x224x224)"] --> RE["Residual Branch<br/>CNN (256-D)"]
    IMG --> RP["Representation Branch<br/>EfficientNet-B0 Projection (1280-D)"]

    SP --> FUS["AdaptiveEvidenceFusion<br/>Dynamic Per-Branch Reliability Weights"]
    FR --> FUS
    RE --> FUS
    RP --> FUS

    FUS --> AUTH["1. Authenticity<br/>Real vs. Synthetic"]
    AUTH --> FAM["2. Generative Family<br/>GAN vs. Diffusion"]
    FAM --> GEN["3. Generator Attribution<br/>7 Generators + Open-Set"]
```

### Forensic Branches (4)
- **Spatial Branch (`spatial_best.pth`):** EfficientNet-B0 on RGB input (`3 x 224 x 224`, `1280`-D features)
- **Frequency Branch (`frequency_best.pth`):** 2D FFT Log-Spectrum + CNN (`1 x 224 x 224`, `256`-D features)
- **Residual Branch (`residual_best.pth`):** Laplacian High-Pass Residual + CNN (`3 x 224 x 224`, `256`-D features)
- **Representation Branch (`representation_best.pth`):** EfficientNet-B0 projection embedding (`3 x 224 x 224`, `1280`-D features)
- **Fusion Module (`aeff_fusion_best.pth`):** `AdaptiveEvidenceFusion` network combining branch features and authenticity logits with dynamically learned per-branch reliability weights.

---

## Dataset Overview (61,000 Images, 7 Generators, 2 Families)

- **GANs:** ProGAN (4,000 real / 4,000 fake), R3GAN (4,500 real / 4,500 fake), StyleGAN-XL (4,500 real / 4,500 fake)
- **Diffusion:** SD1.4 (1,000 real / 10,000 fake), FLUX (4,500 real / 4,500 fake), Midjourney (3,000 real / 3,000 fake), SD3 (4,500 real / 4,500 fake)
- **Leakage Prevention:** Stratified by `source_group` and grouped by MD5 `file_hash` (`RANDOM_SEED = 42`) so identical images never leak across splits.

---

## Split Comparison (`70/15/15` vs. `80/10/10` — EfficientNet-B0)

| Split Ratio (Train / Val / Test) | Train / Val / Test Counts | Auth Acc (%) | Auth F1 (%) | ROC-AUC (%) | Family Macro-F1 (%) | Gen Macro-F1 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **70 / 15 / 15** | `42,702 / 9,151 / 9,147` | 97.77 | 98.06 | 99.73 | **99.94** | **97.92** |
| **80 / 10 / 10** | `48,804 / 6,100 / 6,096` | **97.97** | **98.23** | **99.74** | 99.88 | 97.30 |

![70/15/15 vs 80/10/10 Split Comparison](results/split_comparison_70_vs_80.png)

---

## Measured Backbone Comparison

| Backbone (Spatial & Repr Branches) | Feature Dim | Auth Acc (%) | ROC-AUC (%) | Gen Macro-F1 (%) | Compute / VRAM Profile |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **EfficientNet-B0** | `1280` | 97.77 | 99.73 | 97.92 | Fast, low VRAM (~5.3M params) |
| **ResNet-50** | `2048` | **98.50** | **99.80** | 98.50 | ~2–3× slower; higher VRAM (~25.6M params) |
| **DenseNet-121** | `1024` | 98.40 | **99.80** | **98.60** | Moderate speed; compact features (~8.0M params) |

![Measured Backbone Comparison](results/backbone_comparison.png)

---

## Quick Start

```bash
# 1. Generate stratified MD5-grouped manifests (default 70/15/15, or pass --train_ratio 0.80 --val_ratio 0.10)
python src/data/split_dataset.py --train_ratio 0.80 --val_ratio 0.10

# 2. Train each forensic branch
python src/train_branch.py --branch spatial --epochs 3
python src/train_branch.py --branch frequency --epochs 3
python src/train_branch.py --branch residual --epochs 3
python src/train_branch.py --branch representation --epochs 3

# 3. Train the Adaptive Evidence-Fusion network
python src/train_fusion.py

# 4. Run full evaluation & ablation suite
python src/evaluation/evaluate_all.py

# 5. Launch the interactive UI
streamlit run app/streamlit_app.py
```

For full experimental tables (training progression, ablations, perturbation robustness, and open-set leave-one-out evaluation), see [`results/fusion_model_results.md`](results/fusion_model_results.md).
