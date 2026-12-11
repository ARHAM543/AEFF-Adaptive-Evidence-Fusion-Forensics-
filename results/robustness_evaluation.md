# AEFF Robustness Evaluation Report

| Perturbation Condition | Spatial Baseline Acc (%) | AEFF Adaptive Fusion Acc (%) | Delta (Fusion vs Spatial) |
| --- | --- | --- | --- |
| Clean Baseline | 96.0 | 98.67 | +2.67% |
| JPEG Compression Q=90 | 89.33 | 90.67 | +1.33% |
| JPEG Compression Q=70 | 83.0 | 83.67 | +0.67% |
| JPEG Compression Q=50 | 80.33 | 79.0 | -1.33% |
| JPEG Compression Q=30 | 75.0 | 70.67 | -4.33% |
| Gaussian Blur (radius=1.0) | 87.67 | 90.67 | +3.00% |
| Resizing (0.5x down/up) | 83.0 | 86.0 | +3.00% |
| Gaussian Noise (std=0.05) | 82.33 | 83.33 | +1.00% |
