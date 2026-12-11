# Cross-Generation Family Detection & Generalization Gap Analysis

## Key Performance Results Table (MSE Presentation Ready)

| Training Detector | Test Dataset Family | Evaluation Type | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GANDetector** | GAN Test Set | Same-Domain | **97.45** | **96.61** | **98.35** | **97.47** | **99.69** |
| **GANDetector** | Diffusion Test Set | Cross-Domain | 50.54 | 69.44 | 1.85 | 3.61 | 70.46 |
| **DiffusionDetector** | Diffusion Test Set | Same-Domain | **99.07** | **99.40** | **98.74** | **99.07** | **99.94** |
| **DiffusionDetector** | GAN Test Set | Cross-Domain | 58.00 | 61.70 | 42.20 | 50.12 | 61.06 |

---

## Generalization Gap Summary

- **GANDetector Cross-Domain Degradation (GAN $\to$ Diffusion)**:
  - Accuracy Drop: **$\Delta = +46.91\%$** (from 97.45% down to 50.54%)
  - F1-Score Drop: **$\Delta = +93.86\%$** (from 97.47% down to 3.61%)

- **DiffusionDetector Cross-Domain Degradation (Diffusion $\to$ GAN)**:
  - Accuracy Drop: **$\Delta = +41.07\%$** (from 99.07% down to 58.00%)
  - F1-Score Drop: **$\Delta = +48.95\%$** (from 99.07% down to 50.12%)

## Scientific Conclusion for MSE
The experimental results confirm our central hypothesis:
> *An AI-generated image detector trained on one generation family learns generation-family-specific features (frequency artifacts, structural signatures) and exhibits significant performance degradation when deployed on unseen generative families.*

This establishes clear motivation for developing multi-generator forensic representations in future project phases.
