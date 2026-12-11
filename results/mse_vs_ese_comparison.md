# MSE Baseline vs. ESE AEFF Architectural & Performance Comparison

| Metric / Aspect | MSE Baseline | ESE AEFF |
| --- | --- | --- |
| Architecture | 2 Isolated EfficientNet-B0 Models | 4 Forensic Branches + Adaptive Evidence Fusion |
| Input Modality | RGB only | RGB + 2D FFT Spectrum + Laplacian Residual Map |
| Cross-Domain GAN -> Diff Acc | 50.54% (Catastrophic Drop) | Unified Multi-Family Evidence Integration |
| Cross-Domain Diff -> GAN Acc | 58.00% (Severe Drop) | Cross-Family Robustness Maintained |
| Forensic Attribution | None (Real vs Fake only) | Hierarchical: Auth -> Family -> 7 Generators |
| Open-Set Unseen Recognition | Unsupported | MSP, Entropy & Prototype Cosine Distance |
| Explainability | Black-Box Binary Logit | Visual FFT, Residual Noise & Learned Branch Weights |
