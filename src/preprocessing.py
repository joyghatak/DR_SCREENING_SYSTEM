"""
Preprocessing functions for the DR Screening System.

Each model's preprocessing is matched to the training configuration.
- Grading (EfficientNet-B0): 224×224, ImageNet normalization
- Quality (ResNet18): 224×224, ImageNet normalization
- Segmentation (UNet++/custom): 256×256, ImageNet normalization
- Localization: 224×224, ImageNet normalization
"""
import cv2
import numpy as np
import torch
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalization constants
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to numpy RGB array."""
    return np.array(image.convert("RGB"))


def preprocess_classification(image: np.ndarray, size: int = 224) -> torch.Tensor:
    """
    Preprocessing for classification models (grading + quality).
    Resize → float32 [0,1] → ImageNet normalize → CHW → batch.
    """
    img = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(DEVICE)


def preprocess_segmentation(image: np.ndarray, size: int = 256) -> torch.Tensor:
    """
    Preprocessing for segmentation models (lesion + vessel).
    Resize → float32 [0,1] → ImageNet normalize → CHW → batch.
    """
    img = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(DEVICE)


def preprocess_localization(image: np.ndarray, size: int = 224) -> torch.Tensor:
    """Preprocessing for localization models. Same as classification."""
    return preprocess_classification(image, size)


# ─────────────────────────────────────────────────────────────
# Image quality enhancement (CLAHE + denoising)
# ─────────────────────────────────────────────────────────────

def enhance_fundus_image(image: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE and denoising enhancement to a fundus image.
    Operates on the green channel (most informative for retinal structures).
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0]

    # CLAHE on luminance
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    lab[:, :, 0] = l_enhanced

    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Mild denoising
    enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 5, 5, 7, 21)

    return enhanced


# ─────────────────────────────────────────────────────────────
# Image quality heuristic assessment
# ─────────────────────────────────────────────────────────────

def assess_quality_heuristic(image: np.ndarray, config: dict) -> dict:
    """
    Heuristic quality checks based on config thresholds:
    - sharpness (Laplacian variance)
    - brightness
    - FOV ratio
    """
    thresholds = config.get("iqa_thresholds", {})
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Sharpness via Laplacian variance
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Mean brightness
    brightness = float(gray.mean())

    # FOV ratio (approximate: fraction of non-black pixels)
    _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    fov_ratio = float(mask.sum()) / (255.0 * mask.size)

    # Clipping fraction
    clip_hi = (gray > 250).sum() / gray.size
    clip_lo = (gray < 5).sum() / gray.size
    clip_frac = float(clip_hi + clip_lo)

    # Decision
    sharp_good = thresholds.get("sharpness_min_good", 60.0)
    sharp_ok = thresholds.get("sharpness_min_acceptable", 25.0)
    bright_lo = thresholds.get("brightness_low", 40.0)
    bright_hi = thresholds.get("brightness_high", 210.0)
    min_fov = thresholds.get("min_fov_ratio", 0.25)
    max_clip = thresholds.get("clip_fraction_max", 0.05)

    issues = []
    if sharpness < sharp_ok:
        issues.append("very_blurry")
    elif sharpness < sharp_good:
        issues.append("slightly_blurry")
    if brightness < bright_lo:
        issues.append("too_dark")
    if brightness > bright_hi:
        issues.append("too_bright")
    if fov_ratio < min_fov:
        issues.append("low_fov")
    if clip_frac > max_clip:
        issues.append("clipping")

    if not issues:
        status = "GOOD"
    elif "very_blurry" in issues or "low_fov" in issues:
        status = "UNGRADABLE"
    else:
        status = "BORDERLINE"

    return {
        "status": status,
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "fov_ratio": round(fov_ratio, 4),
        "clip_fraction": round(clip_frac, 4),
        "issues": issues,
    }
