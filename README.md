# AI Diabetic Retinopathy Screening System

**A modular Streamlit research prototype for retinal image grading, image-quality assessment, lesion and vessel analysis, landmark localisation, and Grad-CAM visualisation.**

> **Research and educational use only.** This repository is not a medical device and is not validated for diagnosis, triage, or treatment decisions. Do not use its outputs to guide patient care. Use only appropriately de-identified images and require independent review by qualified eye-care professionals.

## Project overview

The application analyses a single RGB fundus photograph through a staged screening pipeline. The main application entry point is `app.py`; reusable model, preprocessing, inference, visualisation, and reporting code is under `src/`.

| Area | Implementation in this repository |
|---|---|
| Interface | Streamlit |
| Main grading model | Torchvision EfficientNet-B0, five output classes |
| Image quality model | Torchvision ResNet18, three output classes; heuristic quality checks are also present |
| Lesion segmentation | Custom lightweight U-Net and optional SMP U-Net++ checkpoints |
| Vessel segmentation | Custom lightweight U-Net and optional SMP U-Net++ checkpoint |
| Landmark localisation | Lightweight CNN and optional ResNet18-based localiser |
| Explainability | Grad-CAM on EfficientNet-B0 |
| Calibration | Temperature scaling using a saved calibration configuration |
| Reports | Markdown and JSON report generation |
| Device | CUDA when available, otherwise CPU |

## Screening workflow

```text
RGB fundus photograph
        |
        v
Image quality assessment
(heuristics + optional ResNet18)
        |
        v
Conditional image enhancement
        |
        v
EfficientNet-B0 grading (5 classes)
        |
        v
Temperature-scaled probabilities
        |
        +-------------------------------+
        |                               |
        v                               v
Referable-DR risk summary        Grad-CAM explanation
        |                               |
        +---------------+---------------+
                        |
                        v
       Optional lesion / vessel segmentation
       and optic-disc / fovea localisation
                        |
                        v
              Markdown / JSON report
```

The pipeline is implemented in `src/pipeline.py`. The application calls `screen_fundus_image()` and loads model weights through `ModelRegistry` in `src/model_loader.py`.

## Grading classes

The configured five-class order is:

1. No DR
2. Mild NPDR
3. Moderate NPDR
4. Severe NPDR
5. Proliferative DR

The current pipeline marks grades at index 2 or above as referable DR (`REFERABLE_THRESHOLD = 2`). This is an implementation setting, not a clinical recommendation.

## Recorded evaluation

The committed `config/metrics.json` contains validation and independent-dataset evaluation records. These results differ substantially by dataset and should not be collapsed into one headline accuracy.

### Grading results

| Evaluation | Images | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Validation | 502 | 74.30% | 67.24% | 0.6313 |
| IDRiD independent test | 103 | 43.69% | 52.20% | 0.4198 |

For the referable-DR binary grouping, the recorded validation sensitivity is 84.02% and specificity is 96.82%. On the independent IDRiD test record, sensitivity is 79.69% and specificity is 76.92%.

### Other recorded results

- Calibration configuration: temperature 0.79685; ECE 0.08386 before and 0.03191 after calibration, as recorded in `config/calibration_temperature.json`.
- Vessel segmentation record: Dice 0.2334 and IoU 0.1335.
- The metrics file records no lesion-segmentation or localisation metrics (`null`).

**Interpretation:** the independent IDRiD result indicates weak generalisation of the five-class grading model on that recorded test set. The calibration figures do not establish clinical reliability. The vessel segmentation score is also limited. These results should remain visible rather than being replaced by stronger validation-only figures.

## Repository structure

```text
DR_SCREENING_SYSTEM/
├── app.py
├── requirements.txt
├── test_validation.py
├── README.md
├── src/
│   ├── architectures.py
│   ├── model_loader.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   ├── gradcam.py
│   └── reporting.py
├── checkpoints/
│   ├── best_effnet_b0_dr_model.pth
│   ├── quality_model.pt
│   ├── best_lesion_model.pth
│   ├── best_vessel_model.pth
│   ├── best_localization_model.pth
│   ├── localization_model.pt
│   ├── vessel_segmentation_model.pt
│   └── lesion_seg_MA.pt / lesion_seg_HE.pt /
│       lesion_seg_EX.pt / lesion_seg_SE.pt
└── config/
    ├── config.json
    ├── class_mapping.json
    ├── class_weights.json
    ├── calibration_temperature.json
    └── metrics.json
```

The checkpoint directory contains multiple alternative model variants. Optional modules are loaded lazily by the registry; availability depends on the checkpoint files and installed dependencies.

## Requirements

The current `requirements.txt` specifies:

- Streamlit
- PyTorch and torchvision
- OpenCV (headless)
- NumPy and Pillow
- segmentation-models-pytorch
- Plotly, pandas, and timm

Python 3.10+ is a reasonable environment target; the repository does not currently pin a complete lockfile or exact tested Python version.

## Installation

Clone the repository:

```bash
git clone https://github.com/joyghatak/DR_SCREENING_SYSTEM.git
cd DR_SCREENING_SYSTEM
```

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install PyTorch/torchvision using the build appropriate for your CPU or CUDA environment from the [official PyTorch installer](https://pytorch.org/get-started/locally/), then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

## Run the application

From the repository root:

```bash
streamlit run app.py
```

Streamlit prints the local URL, usually `http://localhost:8501`.

The model registry searches the workspace for checkpoint and configuration files. Keep the committed `checkpoints/` and `config/` directories in their current relative layout.

## Validation tests

The repository includes `test_validation.py`. Run it from the repository root:

```bash
python test_validation.py
```

The test module documents checks for imports, checkpoint discovery, model construction, forward-pass shapes, Grad-CAM, pipeline execution, and report generation. A successful test run should be recorded with the environment used; this README does not claim that the tests were executed as part of this documentation update.

## Visual documentation

The repository currently has no clearly identified committed Streamlit screenshots in its tracked root structure. Add genuine application screenshots under a dedicated `docs/images/` directory when available. Do not substitute synthetic interface images or imply that metric plots are screenshots of the app.

## Limitations and responsible use

- The independent IDRiD test accuracy and macro F1 are substantially below the validation results.
- Metrics for lesion segmentation and landmark localisation are not present in the committed metrics JSON.
- Vessel segmentation metrics are low in the recorded evaluation.
- The code contains several optional checkpoints and model variants; their availability is not proof that every model is used in every run.
- Image quality heuristics and model predictions can fail on images outside the training distribution.
- Grad-CAM is a visualisation of model gradients, not an explanation of clinical causality.
- Temperature scaling changes probability calibration; it does not fix incorrect predictions or establish clinical calibration across hospitals.
- External validation across cameras, populations, and acquisition conditions is not established by the recorded results.
- This application accepts images; it does not replace full ophthalmic examination or clinical context.

## Dataset and attribution

The configuration references APTOS 2019, an IDRiD retinal dataset, and DRIVE for retinal vessel work. Dataset access, licences, and required citations remain governed by their respective providers. Review the original dataset terms before redistribution or commercial use.

## License

No top-level `LICENSE` file was present in the inspected repository. Add a licence only after confirming rights to the source code, checkpoints, and third-party datasets.
