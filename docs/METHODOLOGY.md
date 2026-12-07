# Methodology

This repository implements the classical image-processing methods in the
`UIE_Fusion_Baseline (2).ipynb` notebook. It is not a neural-network model.

## Pipeline

1. Red-channel compensation using green-channel statistics.
2. Adjustable Gray World colour correction.
3. LAB luminance enhancement with CLAHE (clip limit 2.0; 8x8 tiles).
4. Unsharp masking using a Gaussian blur with sigma 3.
5. Per-pixel quality weights from Laplacian detail, channel standard deviation
   (a saturation proxy), and exposure preference around mid-gray.
6. Gaussian/Laplacian pyramid fusion and reconstruction.

## Methods

- **Baseline Fusion:** alpha=1.0, Gray World strength=1.0, no denoising,
  sharpening=1.0, five pyramid levels.
- **FusionPlus:** exposes colour compensation, Gray World strength, denoising,
  sharpening and pyramid-level parameters. Default parameters match the
  baseline parameter settings.

## Evaluation protocol

Raw/reference images are paired by identical filename. The matched pairs are
shuffled with seed 2026 and split 80% validation / 20% held-out test. Parameter
search is performed only on up to the first 80 validation pairs. The selected
parameters are evaluated on the test set after tuning.

Metrics: PSNR, SSIM, absolute mean LAB a-channel error, rough output/input
noise-estimate ratio, and runtime per image. The noise statistic is a rough
high-frequency measure and may respond to texture as well as noise.

If reference dimensions differ from raw image dimensions, evaluation resizes
the reference to the raw dimensions using area interpolation. UIEB images are
not included; keep the dataset local and verify redistribution rights before
publishing any dataset files.

Previously discussed metric values are not recalculated by these scripts.
Re-run evaluation on the local dataset before reporting results.
