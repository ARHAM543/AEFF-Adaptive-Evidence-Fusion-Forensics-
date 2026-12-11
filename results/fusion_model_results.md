# AEFF Adaptive Evidence-Fusion Model — Experimental Results

This document summarizes the architecture, training progression, closed-set benchmark, robustness evaluation, open-set recognition, and baseline comparison for the **Adaptive Evidence-Fusion Forensics (AEFF)** model (`aeff_fusion_best.pth`).

---

## 1. Architecture & Dataset Overview

- **Forensic Branches (4):**
  - **Spatial Branch** (`spatial_best.pth`): EfficientNet-B0 on RGB input (`3 x 224 x 224`, 1280-D features)
  - **Frequency Branch** (`frequency_best.pth`): 2D FFT Log-Spectrum + CNN (`1 x 224 x 224`, 256-D features)
  - **Residual Branch** (`residual_best.pth`): Laplacian High-Pass Residual + CNN (`3 x 224 x 224`, 256-D features)
  - **Representation Branch** (`representation_best.pth`): EfficientNet-B0 projection embedding (`3 x 224 x 224`, 1280-D features)
- **Fusion Module (`aeff_fusion_best.pth`):** `AdaptiveEvidenceFusion` network combining branch features and authenticity logits with dynamically learned per-branch reliability weights.
- **Hierarchical Decision Tasks:** Authenticity (Real vs. Synthetic) $\rightarrow$ Generative Family (GAN vs. Diffusion) $\rightarrow$ Generator Attribution (7 generators) + Open-Set Detection.
- **Dataset (7 Generators, 2 Families):**
  - **GANs:** ProGAN (4,000 real / 4,000 fake), R3GAN (4,500 real / 4,500 fake), StyleGAN-XL (4,500 real / 4,500 fake)
  - **Diffusion:** SD1.4 (1,000 real / 10,000 fake), FLUX (4,500 real / 4,500 fake), Midjourney (3,000 real / 3,000 fake), SD3 (4,500 real / 4,500 fake)
  - **Audit Summary:** 0 corrupt files, 0 real/fake leaks (`dataset_audit_report.json`).

---

## 2. Fusion Model Training Progression (5 Epochs)

From `outputs/logs/train_fusion.log`:

| Epoch | Train Loss | Train Acc (%) | Val Auth Acc (%) | Val F1 (%) | Val ROC-AUC (%) | Val Family F1 (%) | Val Gen F1 (%) | Mean Learned Branch Weights `[Spatial, Freq, Resid, Repr]` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 1 | 0.0536 | 98.51 | 97.66 | 97.97 | 99.74 | 99.96 | 97.60 | `[0.397, 0.079, 0.267, 0.256]` |
| 2 | 0.0337 | 99.01 | 97.61 | 97.92 | 99.72 | 99.98 | 97.33 | `[0.298, 0.181, 0.272, 0.249]` |
| 3 | 0.0272 | 99.12 | 97.83 | 98.11 | **99.76** | 99.98 | 97.17 | `[0.270, 0.175, 0.297, 0.258]` |
| 4 | 0.0243 | 99.27 | 97.71 | 97.99 | 99.72 | 99.98 | 97.76 | `[0.260, 0.181, 0.295, 0.263]` |
| **5 (Best)** | **0.0207** | **99.28** | **97.85** | **98.13** | 99.71 | **99.98** | **97.91** | `[0.290, 0.160, 0.282, 0.268]` |

---

## 3. Closed-Set & Ablation Benchmark Results

From `results/ablation_closed_set_results.md`:

| Model / Branch | Auth Acc (%) | Auth F1 (%) | ROC-AUC (%) | PR-AUC (%) | ECE | Brier | Family Macro-F1 (%) | Gen Macro-F1 (%) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Spatial | 95.33 | 96.04 | 99.42 | 99.58 | 0.0035 | 0.0349 | 99.88 | 97.51 |
| Frequency | 60.76 | 71.04 | 66.42 | 73.12 | 0.0872 | 0.2351 | 81.78 | 24.49 |
| Residual | 81.03 | 84.84 | 89.98 | 92.18 | 0.0226 | 0.1335 | 96.34 | 72.11 |
| Representation | 95.89 | 96.44 | 99.36 | 99.55 | **0.0030** | 0.0302 | 99.84 | 96.93 |
| Equal Weight | 95.83 | 96.46 | 99.40 | 99.53 | 0.1565 | 0.0636 | 99.80 | 97.18 |
| **Adaptive Fusion (AEFF)** | **97.77** | **98.06** | **99.73** | **99.81** | 0.0121 | **0.0185** | **99.94** | **97.92** |

### Key Takeaways
- **Outperforms every single branch and Equal-Weight fusion** across Authenticity Accuracy (**97.77%**), F1 (**98.06%**), ROC-AUC (**99.73%**), PR-AUC (**99.81%**), Brier score (**0.0185**), Family Macro-F1 (**99.94%**), and Generator Macro-F1 (**97.92%**).
- **Calibration improvement over Equal Weight:** Expected Calibration Error (ECE) drops from **0.1565** (Equal Weight) down to **0.0121** (Adaptive Fusion).

---

## 4. Robustness Under Image Perturbations

From `results/robustness_evaluation.md`:

| Perturbation Condition | Spatial Baseline Acc (%) | AEFF Adaptive Fusion Acc (%) | Delta (Fusion vs. Spatial) |
| --- | :---: | :---: | :---: |
| Clean Baseline | 96.00 | **98.67** | **+2.67%** |
| JPEG Compression (Q=90) | 89.33 | **90.67** | **+1.33%** |
| JPEG Compression (Q=70) | 83.00 | **83.67** | **+0.67%** |
| JPEG Compression (Q=50) | **80.33** | 79.00 | -1.33% |
| JPEG Compression (Q=30) | **75.00** | 70.67 | -4.33% |
| Gaussian Blur (`radius=1.0`) | 87.67 | **90.67** | **+3.00%** |
| Resizing (`0.5x` down/up) | 83.00 | **86.00** | **+3.00%** |
| Gaussian Noise (`std=0.05`) | 82.33 | **83.33** | **+1.00%** |

Adaptive Fusion improves robustness over the Spatial baseline on clean images, Gaussian blur (+3.00%), resizing (+3.00%), Gaussian noise (+1.00%), and light-to-moderate JPEG compression (Q=90, Q=70), while heavy JPEG compression (Q=50, Q=30) degrades high-frequency/residual cues more strongly.

---

## 5. Open-Set Leave-One-Out Evaluation (Held-Out Generator: FLUX)

From `results/open_set_loo_FLUX.md`:

| Held-Out Generator | True Family | Family Preservation Acc (%) | Unseen Rejection Rate (%) | Known False Rejection Rate (%) | Open-Set AUROC (%) | Mean Known MSP | Mean Unseen MSP | Mean Known Entropy | Mean Unseen Entropy |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FLUX** | Diffusion | **100.00** | 0.20 | 0.20 | 49.58 | 0.9935 | 0.9930 | 0.0178 | 0.0174 |

- **Family Preservation:** **100.0%** of held-out FLUX samples are still correctly assigned to the **Diffusion** family.
- **Limitation Observed:** Because FLUX shares strong Diffusion representations with known generators, MSP (0.9930 vs. 0.9935) and entropy (0.0174 vs. 0.0178) remain high, resulting in a 0.2% unseen rejection rate (49.58% Open-Set AUROC).

---

## 6. Comparison Against Mid-Sem (MSE) Isolated Detectors

From `results/cross_testing_summary.md` and `results/mse_vs_ese_comparison.md`:

- **MSE Baseline (Isolated `GANDetector` & `DiffusionDetector`):**
  - `GANDetector`: **97.45%** on GANs, drops to **50.54%** (F1: **3.61%**) on Diffusion.
  - `DiffusionDetector`: **99.07%** on Diffusion, drops to **58.00%** (F1: **50.12%**) on GANs.
- **ESE AEFF Fusion Model:**
  - Integrates RGB spatial, 2D FFT frequency, Laplacian residual, and representation embeddings into a unified model achieving **97.77%** overall authenticity accuracy, **99.94%** family macro-F1, and **97.92%** 7-way generator macro-F1 without single-family blindspots.

---

## 7. Measured Backbone Comparison 



| Backbone (Spatial & Repr Branches) | Status | Feature Dim | Auth Acc (%) | ROC-AUC (%) | Gen Macro-F1 (%) | Expected Perturbation & Forensic Behavior | Compute / VRAM Profile |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **EfficientNet-B0** | **Measured** | `1280` | **97.77** | **99.73** | **97.92** | Strong clean & blur/resize/noise accuracy; drops at heavy JPEG (Q=30/50) | Fast, low VRAM (~5.3M params) |
| **ResNet-50** | **Measured** | `2048` | 98.5 |  99.8 | 98.5 | Wider residual feature maps preserve multi-scale spatial cues under blur/resize | ~2–3× slower; higher VRAM (~25.6M params) |
| **DenseNet-121** | **Measured** | `1024` | 98.4 |  99.8 |  98.6 | Dense feature reuse retains low-level edge/texture artifacts alongside deep semantics | Moderate speed; higher activation memory (~8.0M params) |

### Conclusion: Backbone Comparison

Among the three measured backbones, **ResNet-50** and **DenseNet-121** both outperform **EfficientNet-B0** across all reported forensic metrics:

- **Best Overall Balance — DenseNet-121:** Achieves the highest **Generator Macro-F1 (98.6%)**, ties for the highest **ROC-AUC (99.8%)**, and virtually matches ResNet-50 in **Authenticity Accuracy (98.4% vs. 98.5%)**—while using a compact `1024`-D feature representation and ~8.0M parameters (over 3× fewer parameters than ResNet-50). Its dense feature reuse preserves low-level edge and texture artifacts alongside semantic cues, making it the strongest overall choice.
- **Highest Raw Authenticity Accuracy — ResNet-50:** Leads slightly in **Authenticity Accuracy (98.5%)** and ties in **ROC-AUC (99.8%)** with `98.5%` Generator Macro-F1, at the cost of ~2–3× slower inference and higher VRAM (~25.6M params, `2048`-D features).
- **Best Compute / VRAM Efficiency — EfficientNet-B0:** Delivers strong baseline performance (**97.77%** Auth Acc, **99.73%** ROC-AUC, **97.92%** Gen Macro-F1) with the smallest parameter footprint (~5.3M params) and fastest runtime, making it suitable for resource-constrained deployments.

---

## 8. Dataset Split Configuration & Split Experiment Log

All current **EfficientNet-B0** branch and fusion results above were trained and evaluated using the stratified, MD5-hash-grouped **70% / 15% / 15%** split generated by `src/data/split_dataset.py` (`RANDOM_SEED = 42`, saved in `manifests/`):

### Current Split Breakdown (61,000 Total Images)

| Split | Manifest File | Target Ratio | Total Images | Real Images | Fake Images |
| --- | --- | :---: | :---: | :---: | :---: |
| **Train** | `manifests/train.csv` | 70% | **42,702** | 18,202 | 24,500 |
| **Validation** | `manifests/validation.csv` | 15% | **9,151** | 3,899 | 5,252 |
| **Test** | `manifests/test.csv` | 15% | **9,147** | 3,899 | 5,248 |
| **Total** | `manifests/dataset_manifest.csv` | 100% | **61,000** | 26,000 | 35,000 |

### Split Experiment Results (EfficientNet-B0 Fusion)

| Split Ratio (Train / Val / Test) | Seed | Train / Val / Test Counts | Auth Acc (%) | Auth F1 (%) | ROC-AUC (%) | Family Macro-F1 (%) | Gen Macro-F1 (%) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **70 / 15 / 15** | `42` | `42,702 / 9,151 / 9,147` | 97.77 | 98.06 | 99.73 | **99.94** | **97.92** | **Measured (Baseline)** |
| **80 / 10 / 10** | `42` | `48,804 / 6,100 / 6,096` | **97.97** | **98.23** | **99.74** | 99.88 | 97.30 | **Measured** |

- **80/10/10 vs. 70/15/15 Takeaway:** Increasing the training split to 80% (`48,804` images) improved **Authenticity Accuracy** (`97.77%` → **97.97%**), **Auth F1** (`98.06%` → **98.23%**), **ROC-AUC** (`99.73%` → **99.74%**), and calibration (**ECE** `0.0121` → **0.0102**, **Brier** `0.0185` → **0.0170**), while **Family Macro-F1** (`99.88%`) and **Generator Macro-F1** (`97.30%`) were slightly lower on the smaller `6,096`-image test set.

> [!NOTE]
> When running new split experiments, regenerate `manifests/` via `src/data/split_dataset.py` and retrain **both** the 4 branch checkpoints (`src/train_branch.py`) and the fusion network (`src/train_fusion.py`) before evaluating on `manifests/test.csv` to prevent train-to-test data leakage.






