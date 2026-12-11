# AEFF Robustness Evaluation Report

| Perturbation Condition | Spatial Baseline Acc (%) | AEFF Adaptive Fusion Acc (%) | Delta (Fusion vs Spatial) |
| --- | --- | --- | --- |
| Clean Baseline | 96.0 | 97.67 | +1.67% |
| JPEG Compression Q=90 | 87.0 | 88.33 | +1.33% |
| JPEG Compression Q=70 | 83.0 | 82.67 | -0.33% |
| JPEG Compression Q=50 | 81.33 | 80.0 | -1.33% |
| JPEG Compression Q=30 | 75.0 | 70.33 | -4.67% |
| Gaussian Blur (radius=1.0) | 88.67 | 89.67 | +1.00% |
| Resizing (0.5x down/up) | 85.0 | 84.67 | -0.33% |
| Gaussian Noise (std=0.05) | 80.67 | 81.0 | +0.33% |
