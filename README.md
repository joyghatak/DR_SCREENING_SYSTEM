# AI Diabetic Retinopathy Screening Prototype

A local Streamlit research and demonstration application exploring diabetic-retinopathy image grading, image-quality assessment, lesion and vessel segmentation, anatomical landmark localization, and explainability.

> **Research and educational use only.** This software is not a medical device, has not been established as clinically validated by this repository documentation, and must not be used to diagnose, triage, or make treatment decisions. Outputs require independent review by qualified clinicians. Do not upload identifiable patient data to public demos.

---

## 🚀 Quickstart

### 1. Environment Setup (Windows)

```powershell
# Navigate to application directory
cd "dr_screening_app"

# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Application

```powershell
streamlit run app.py
```

The application will launch on `http://localhost:8501`.

---

## 📁 Project Architecture & Folder Structure

```
ZENDERWARRIOR/
├── dr_screening_app/                     <-- Complete local Streamlit application
│   ├── app.py                            <-- Main Streamlit dashboard UI
│   ├── requirements.txt                  <-- Locked dependency specifications
│   ├── test_validation.py                <-- Automated end-to-end test suite
│   ├── README.md                         <-- Complete documentation & execution guide
│   └── src/                              <-- Modular source package
│       ├── __init__.py                   <-- Package initialization
│       ├── architectures.py              <-- Reconstructed PyTorch model definitions
│       ├── model_loader.py               <-- Dynamic checkpoint discovery & ModelRegistry
│       ├── preprocessing.py              <-- Normalization, CLAHE enhancement, IQA heuristics
│       ├── pipeline.py                   <-- Multi-stage screening orchestrator
│       ├── gradcam.py                    <-- True Gradient-weighted Class Activation Mapping
│       └── reporting.py                  <-- Markdown & JSON clinical report generator
│
├── DR_Screening_System-20260912T104225Z-001/
│   └── DR_Screening_System/
│       ├── checkpoints/                  <-- Discovered checkpoints
│       │   ├── best_effnet_b0_dr_model.pth (DR Grading)
│       │   ├── best_lesion_model.pth     (Custom 4-class lesion UNet)
│       │   ├── best_vessel_model.pth     (Custom 1-class vessel UNet)
│       │   └── best_localization_model.pth (OD/Fovea coordinate regressor)
│       ├── config.json                   <-- System thresholds & configs
│       ├── class_mapping.json            <-- 5 DR grades mapping
│       ├── calibration_temperature.json  <-- Temperature scaling & ECE metrics
│       └── metrics.json                  <-- Validation evaluation scores
│
├── SIH2026_DR_Screening_System-20260912T104227Z-001/
│   └── SIH2026_DR_Screening_System/
│       └── output/models/
│           ├── quality_model.pt          (Image quality ResNet18 classifier)
│           ├── lesion_seg_MA.pt          (UNet++ Microaneurysms)
│           ├── lesion_seg_HE.pt          (UNet++ Haemorrhages)
│           ├── lesion_seg_EX.pt          (UNet++ Hard Exudates)
│           ├── lesion_seg_SE.pt          (UNet++ Soft Exudates)
│           └── vessel_segmentation_model.pt (UNet++ Retinal vessels)
│
└── localization_model.pt                 (ResNet18-based OD/Fovea localizer)
```

---

## 🧠 Checkpoint & Model Mapping

| Pipeline Task | Discovered Checkpoint | Exact Model Architecture | Input Size | Output |
|---|---|---|---|---|
| **DR Grading** | `best_effnet_b0_dr_model.pth` | `torchvision.models.efficientnet_b0` (classifier Linear: 1280 → 5) | 224 × 224 | 5 classes (0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: PDR) |
| **Image Quality Assessment** | `quality_model.pt` | `torchvision.models.resnet18` (fc Linear: 512 → 3) | 224 × 224 | 3 classes (0: Good, 1: Borderline, 2: Ungradable) |
| **Lesion: Microaneurysms (MA)** | `lesion_seg_MA.pt` | `smp.UnetPlusPlus(encoder="timm-efficientnet-b0")` | 256 × 256 | 1-channel binary lesion mask |
| **Lesion: Haemorrhages (HE)** | `lesion_seg_HE.pt` | `smp.UnetPlusPlus(encoder="timm-efficientnet-b0")` | 256 × 256 | 1-channel binary lesion mask |
| **Lesion: Hard Exudates (EX)** | `lesion_seg_EX.pt` | `smp.UnetPlusPlus(encoder="timm-efficientnet-b0")` | 256 × 256 | 1-channel binary lesion mask |
| **Lesion: Soft Exudates (SE)** | `lesion_seg_SE.pt` | `smp.UnetPlusPlus(encoder="timm-efficientnet-b0")` | 256 × 256 | 1-channel binary lesion mask |
| **Lesion: Multi-class (Custom)** | `best_lesion_model.pth` | Lightweight Depthwise Separable UNet `(24, 48, 96, 192)` | 256 × 256 | 4 classes (MA, HE, EX, SE) |
| **Vessel Segmentation (SMP)** | `vessel_segmentation_model.pt` | `smp.UnetPlusPlus(encoder="timm-efficientnet-b0")` | 256 × 256 | 1-channel binary vessel mask |
| **Vessel Segmentation (Custom)** | `best_vessel_model.pth` | Lightweight Depthwise Separable UNet `(16, 32, 64, 128)` | 256 × 256 | 1-channel binary vessel mask |
| **Landmark Localization (ResNet)** | `localization_model.pt` | `ResNet18` backbone + `Sequential(Dropout, Linear(512, 4), Sigmoid)` | 224 × 224 | 4 normalized coordinates: `(od_x, od_y, fovea_x, fovea_y)` |
| **Landmark Localization (Small)** | `best_localization_model.pth` | Lightweight Depthwise CNN + `Sequential(Flatten, Dropout, Linear(128, 4), Sigmoid)` | 224 × 224 | 4 normalized coordinates: `(od_x, od_y, fovea_x, fovea_y)` |

---

## 🎯 Calibration Details

- **Method**: Temperature Scaling applied to raw model logits.
- **Parameters** (from `calibration_temperature.json`):
  - Optimal Temperature ($T$): `0.7968497276306152`
  - Uncalibrated ECE: `0.05388`
  - Calibrated ECE: `0.03207` (40.5% calibration error reduction)
- **Mathematical Formula**:
  $$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

---

## 🔬 Grad-CAM Implementation

- **Target Model**: Production EfficientNet-B0 (`best_effnet_b0_dr_model.pth`)
- **Target Layer**: `features.8` (the final BatchNorm2d + SiLU layer of EfficientNet-B0 stem, $7 \times 7$ feature maps at 1280 channels)
- **Gradient Tracking**: Input tensor requires gradients (`requires_grad_(True)`), target output logit backward pass creates backpropagated gradients, followed by global average pooling over spatial dimensions to weight activation maps.
- **Overlay**: Normalized ReLU activation heatmap rendered with `cv2.COLORMAP_JET` and alpha-blended with the original retinal photograph.

---

## 🧪 Validation Test Suite

Run the automated test suite at any time:

```powershell
python test_validation.py
```

Checks performed:
1. All module imports
2. Recursive workspace and checkpoint discovery
3. Model instantiation with zero missing/unexpected keys
4. Forward pass tensor shape consistency across all 11 models
5. Grad-CAM gradient generation and overlay creation
6. Full end-to-end pipeline run on sample input
7. Markdown and JSON report generation
