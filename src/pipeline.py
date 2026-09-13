"""
Central screening pipeline for the DR Screening System.

Coordinates all modules: quality → enhancement → grading → calibration →
referable DR → segmentation → localization → vessels → Grad-CAM → report.
"""
import time
import logging
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional

from .preprocessing import (
    preprocess_classification,
    preprocess_segmentation,
    preprocess_localization,
    enhance_fundus_image,
    assess_quality_heuristic,
)
from .gradcam import GradCAM, generate_gradcam_overlay
from .reporting import generate_report_dict

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
QUALITY_NAMES = ["Good", "Borderline", "Ungradable"]
LESION_NAMES = ["MA", "HE", "EX", "SE"]
REFERABLE_THRESHOLD = 2  # Grade >= 2 is referable


def screen_fundus_image(
    image: np.ndarray,
    registry,
    image_name: str = "uploaded_image",
) -> Dict[str, Any]:
    """
    Run the complete screening pipeline on a fundus image.

    Args:
        image: RGB uint8 numpy array (H, W, 3)
        registry: ModelRegistry instance with loaded models
        image_name: Name for reporting

    Returns:
        Dictionary with all screening results
    """
    result = {
        "image_name": image_name,
        "original_image": image,
        "enhanced_image": None,
        "quality": None,
        "grading": None,
        "calibration": None,
        "lesion": None,
        "localization": None,
        "vessel": None,
        "gradcam_heatmap": None,
        "gradcam_overlay": None,
        "gradcam_status": "not_attempted",
        "report": None,
        "timings": {},
        "errors": [],
    }

    config = registry.config

    # ─────────────────────────────────────────────────────
    # 1. QUALITY ASSESSMENT
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    try:
        quality = assess_quality_heuristic(image, config)

        # Also run neural quality model if available
        quality_model = registry.get_model("quality")
        if quality_model is not None:
            tensor = preprocess_classification(image, 224)
            with torch.inference_mode():
                logits = quality_model(tensor)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            quality["neural_prediction"] = int(probs.argmax())
            quality["neural_probs"] = {
                QUALITY_NAMES[i]: float(probs[i]) for i in range(len(QUALITY_NAMES))
            }
            # Use neural prediction to refine status
            pred_idx = int(probs.argmax())
            quality["neural_status"] = QUALITY_NAMES[pred_idx]

        result["quality"] = quality
    except Exception as e:
        result["quality"] = {"status": "UNKNOWN", "error": str(e)}
        result["errors"].append(f"Quality assessment: {e}")
    result["timings"]["quality"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 2. ENHANCEMENT (if borderline quality)
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    enhancement_applied = False
    screening_image = image.copy()

    quality_status = result["quality"].get("status", "GOOD")
    if quality_status == "BORDERLINE":
        try:
            screening_image = enhance_fundus_image(image)
            result["enhanced_image"] = screening_image
            enhancement_applied = True
        except Exception as e:
            result["errors"].append(f"Enhancement: {e}")
    elif quality_status == "UNGRADABLE":
        # Still try enhancement, but flag it
        try:
            screening_image = enhance_fundus_image(image)
            result["enhanced_image"] = screening_image
            enhancement_applied = True
        except Exception as e:
            result["errors"].append(f"Enhancement: {e}")

    result["timings"]["enhancement"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 3. DR GRADING
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    grading_model = registry.get_model("grading")
    grading_result = {}

    if grading_model is not None:
        try:
            tensor = preprocess_classification(screening_image, 224)
            with torch.inference_mode():
                logits = grading_model(tensor)
                probs = F.softmax(logits, dim=1)

            probs_np = probs.cpu().numpy()[0]
            logits_np = logits.cpu().numpy()[0]
            grade = int(probs_np.argmax())
            raw_confidence = float(probs_np.max())

            grading_result = {
                "grade": grade,
                "grade_name": CLASS_NAMES[grade],
                "raw_confidence": raw_confidence,
                "probabilities": {
                    CLASS_NAMES[i]: float(probs_np[i]) for i in range(len(CLASS_NAMES))
                },
                "logits": logits_np.tolist(),
                "referable_dr": grade >= REFERABLE_THRESHOLD,
                "referable_probability": float(probs_np[REFERABLE_THRESHOLD:].sum()),
            }
        except Exception as e:
            grading_result = {"error": str(e)}
            result["errors"].append(f"Grading: {e}")
    else:
        grading_result = {"error": "Grading model not available"}
        result["errors"].append("Grading model not available")

    result["grading"] = grading_result
    result["timings"]["grading"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 4. CALIBRATION
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    calibration_result = {"applied": False}

    cal_data = registry.calibration
    if cal_data and "temperature" in cal_data and "logits" in grading_result:
        try:
            temperature = cal_data["temperature"]
            logits_tensor = torch.tensor([grading_result["logits"]], dtype=torch.float32)
            calibrated_probs = F.softmax(logits_tensor / temperature, dim=1).numpy()[0]

            calibrated_grade = int(calibrated_probs.argmax())
            calibration_result = {
                "applied": True,
                "temperature": temperature,
                "raw_ece": cal_data.get("raw_ece"),
                "calibrated_ece": cal_data.get("calibrated_ece"),
                "calibrated_confidence": float(calibrated_probs.max()),
                "calibrated_probabilities": {
                    CLASS_NAMES[i]: float(calibrated_probs[i])
                    for i in range(len(CLASS_NAMES))
                },
                "calibrated_grade": calibrated_grade,
                "calibrated_grade_name": CLASS_NAMES[calibrated_grade],
            }
        except Exception as e:
            calibration_result["error"] = str(e)
            result["errors"].append(f"Calibration: {e}")

    result["calibration"] = calibration_result
    result["timings"]["calibration"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 5. LESION SEGMENTATION (SMP UNet++ per-lesion)
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    lesion_result = {}

    for lesion in LESION_NAMES:
        key = f"lesion_smp_{lesion}"
        model = registry.get_model(key)
        if model is not None:
            try:
                tensor = preprocess_segmentation(screening_image, 256)
                with torch.inference_mode():
                    pred = model(tensor)
                    mask = torch.sigmoid(pred).cpu().numpy()[0, 0]

                lesion_result[lesion] = {
                    "mask": mask,
                    "burden": float(mask.mean()),
                    "detected": bool(mask.max() > 0.5),
                    "max_activation": float(mask.max()),
                }
            except Exception as e:
                lesion_result[lesion] = {"error": str(e)}
                result["errors"].append(f"Lesion {lesion}: {e}")

    if lesion_result:
        result["lesion"] = lesion_result
    result["timings"]["lesion_segmentation"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 6. LOCALIZATION (OD + Fovea)
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    # Prefer ResNet18 localizer if available, fall back to lightweight
    loc_model = registry.get_model("localization_resnet")
    if loc_model is None:
        loc_model = registry.get_model("localization_small")

    if loc_model is not None:
        try:
            tensor = preprocess_localization(screening_image, 224)
            with torch.inference_mode():
                coords = loc_model(tensor).cpu().numpy()[0]

            h, w = image.shape[:2]
            result["localization"] = {
                "od_x": float(coords[0] * w),
                "od_y": float(coords[1] * h),
                "fovea_x": float(coords[2] * w),
                "fovea_y": float(coords[3] * h),
                "normalized": coords.tolist(),
            }
        except Exception as e:
            result["errors"].append(f"Localization: {e}")

    result["timings"]["localization"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 7. VESSEL SEGMENTATION
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    vessel_model = registry.get_model("vessel_smp")
    if vessel_model is None:
        vessel_model = registry.get_model("vessel_custom")

    if vessel_model is not None:
        try:
            tensor = preprocess_segmentation(screening_image, 256)
            with torch.inference_mode():
                pred = vessel_model(tensor)
                mask = torch.sigmoid(pred).cpu().numpy()[0, 0]

            result["vessel"] = {
                "mask": mask,
                "vessel_fraction": float((mask > 0.5).mean()),
                "mean_activation": float(mask.mean()),
            }
        except Exception as e:
            result["errors"].append(f"Vessel segmentation: {e}")

    result["timings"]["vessel"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 8. GRAD-CAM
    # ─────────────────────────────────────────────────────
    t0 = time.time()
    if grading_model is not None and "grade" in grading_result:
        try:
            gradcam = GradCAM(grading_model, target_layer_name="features.8")
            tensor = preprocess_classification(screening_image, 224)
            heatmap, pred_class = gradcam.generate(
                tensor, target_class=grading_result["grade"]
            )
            gradcam.cleanup()

            result["gradcam_heatmap"] = heatmap
            result["gradcam_overlay"] = generate_gradcam_overlay(
                screening_image, heatmap, alpha=0.4
            )
            result["gradcam_status"] = "generated"
        except Exception as e:
            result["gradcam_status"] = f"error: {e}"
            result["errors"].append(f"Grad-CAM: {e}")
    else:
        result["gradcam_status"] = "grading_model_unavailable"

    result["timings"]["gradcam"] = round(time.time() - t0, 3)

    # ─────────────────────────────────────────────────────
    # 9. REPORT
    # ─────────────────────────────────────────────────────
    # Prepare lesion summary for report (without numpy masks)
    lesion_summary = None
    if result["lesion"]:
        lesion_summary = {}
        for k, v in result["lesion"].items():
            if isinstance(v, dict) and "error" not in v:
                lesion_summary[k] = round(v.get("burden", 0.0), 6)
            elif isinstance(v, dict):
                lesion_summary[k] = v.get("error", "N/A")

    loc_summary = None
    if result["localization"]:
        loc_summary = {
            k: v for k, v in result["localization"].items() if k != "normalized"
        }

    vessel_summary = None
    if result["vessel"]:
        vessel_summary = {
            "vessel_fraction": result["vessel"].get("vessel_fraction", 0.0)
        }

    result["report"] = generate_report_dict(
        image_name=image_name,
        quality_result=result.get("quality", {}),
        grading_result=grading_result,
        calibration_result=calibration_result,
        lesion_result=lesion_summary,
        localization_result=loc_summary,
        vessel_result=vessel_summary,
        gradcam_status=result["gradcam_status"],
    )

    return result
