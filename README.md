# Underwater Image Enhancement Using Multi-Scale Fusion

**An image-processing-based approach for improving underwater image quality using colour correction, contrast enhancement, sharpening, and multi-scale fusion.**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green?logo=opencv)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-blue?logo=numpy)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange?logo=jupyter)
![Dataset](https://img.shields.io/badge/Dataset-UIEB-purple)

---

## 1. Project Overview

Underwater images often suffer from colour distortion, poor visibility, low contrast, and loss of fine details due to light absorption and scattering in water.

This project implements a classical image enhancement framework using Python and OpenCV. It aims to improve underwater image quality through colour compensation, contrast enhancement, sharpening, and multi-scale image fusion.

The project uses the **Underwater Image Enhancement Benchmark (UIEB)** dataset, which provides raw underwater images and corresponding reference images.

The implementation includes two enhancement methods:

1. **Baseline Fusion:** A multi-scale fusion approach using colour correction, CLAHE contrast enhancement, and sharpening.
2. **FusionPlus:** An adjustable version of the baseline method with tunable colour correction, denoising, and sharpening parameters.

## 2. Objectives

- Reduce underwater colour distortion.
- Improve image brightness and local contrast.
- Recover visible image details.
- Preserve structural information.
- Evaluate enhancement quality using PSNR and SSIM.
- Compare baseline fusion with the modified FusionPlus method.
- Optimize enhancement parameters using a separate validation dataset.

## 3. Dataset

**Dataset:** Underwater Image Enhancement Benchmark (UIEB)

The dataset is organized into three categories:

| Directory | Description |
|---|---|
| `raw-890` | Original underwater images |
| `reference-890` | Corresponding reference enhanced images |
| `challenging-60` | Challenging underwater images |

The notebook uses filename matching to associate raw images with their corresponding reference images.

### Dataset Split

The matched image pairs are shuffled using a fixed random seed (`2026`) and divided into:

| Subset | Percentage | Number of pairs |
|---|---:|---:|
| Validation | 80% | 712 |
| Testing | 20% | 178 |
| Total | 100% | 890 |

The validation set is used for parameter optimization, while the held-out test set is reserved for final evaluation.

*Note: These counts assume all 890 raw/reference pairs are successfully matched.*

## 4. Methodology

### 4.1 Baseline Fusion

The baseline method consists of the following stages:

**Step 1: Red-Channel Compensation**

Underwater environments absorb red light more strongly than blue and green light. Red-channel compensation attempts to restore the missing red information using the green-channel statistics.

**Step 2: Gray World Colour Correction**

The Gray World algorithm reduces overall colour imbalance by adjusting the average intensities of the B, G, and R channels.

**Step 3: CLAHE Contrast Enhancement**

Contrast Limited Adaptive Histogram Equalization (CLAHE) enhances local contrast using the luminance channel in LAB colour space.

**Step 4: Image Sharpening**

A Gaussian-blur-based sharpening operation enhances edges and fine image details.

**Step 5: Quality-Based Weight Calculation**

Each enhanced image receives a pixel-wise quality weight based on:

- Laplacian detail
- Colour saturation
- Exposure quality

**Step 6: Multi-Scale Image Fusion**

Gaussian and Laplacian pyramids are used to combine the enhanced images at multiple spatial scales.

The result is reconstructed to produce the final enhanced underwater image.

### 4.2 FusionPlus

FusionPlus extends the baseline algorithm by introducing adjustable parameters.

| Parameter | Purpose |
|---|---|
| `alpha` | Controls red-channel compensation strength |
| `strength` | Controls Gray World correction strength |
| `dn` | Controls denoising strength |
| `sharp` | Controls sharpening intensity |
| `levels` | Controls the number of pyramid levels |

The default settings are designed to reproduce the baseline fusion method.

### 4.3 Parameter Optimization

The notebook performs a two-stage search using validation images only.

**Stage 1: Colour Correction**

- Red compensation: `1.0`, `0.7`, `0.4`
- Gray World strength: `1.0`, `0.7`, `0.4`

**Stage 2: Denoising and Sharpening**

- Denoising strength: `0`, `3`, `6`
- Sharpening strength: `1.0`, `0.6`

Configurations are ranked using combined PSNR and SSIM rankings.

The selected configuration is then evaluated on the held-out test set.

## 5. Evaluation Metrics

### Peak Signal-to-Noise Ratio (PSNR)

PSNR measures the reconstruction quality of an enhanced image relative to its reference image. A higher value generally indicates lower pixel-level reconstruction error.

### Structural Similarity Index Measure (SSIM)

SSIM evaluates structural similarity between the enhanced image and its reference. Values closer to 1 indicate greater structural similarity.

The notebook also calculates:

- Red-green colour error
- Noise ratio
- Average processing time per image

## 6. Technologies Used

| Technology | Application |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and enhancement |
| NumPy | Numerical computations |
| Matplotlib | Image visualization |
| Pandas | Result analysis |
| Scikit-image | PSNR and SSIM evaluation |
| Google Colab | Development and execution environment |

## 7. Repository Structure

```text
Underwater-Image-Enhancement/
│
├── UIE_Fusion_Baseline.ipynb
│
├── README.md
│
├── results/
│   ├── enhanced_images/
│   ├── comparison_images/
│   └── evaluation_results.csv
│
├── docs/
│   ├── methodology.md
│   ├── algorithm.md
│   └── experimental_results.md
│
└── requirements.txt
```

*The results and documentation folders are suggested organizational structures; create them when adding the corresponding files.*

## 8. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Underwater-Image-Enhancement.git
```

### Step 2: Install Dependencies

```bash
pip install numpy opencv-python matplotlib pandas scikit-image
```

### Step 3: Download the UIEB Dataset

Download the UIEB dataset and arrange the raw and reference
