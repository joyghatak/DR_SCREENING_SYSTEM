"""
Model loader and registry for the DR Screening System.

Discovers, loads, and manages all model checkpoints.
Uses lazy loading for optional models to conserve GPU memory.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Any

import torch
import torch.nn as nn

try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False

from .architectures import (
    build_grading_model,
    build_quality_model,
    LightweightUNet,
    LightweightLocalizationNet,
    build_resnet18_localizer,
)

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────
# Path discovery
# ─────────────────────────────────────────────────────────────

def discover_workspace(project_root: Path) -> Dict[str, Path]:
    """
    Discover all relevant checkpoint and config paths in the workspace.
    Searches multiple common locations automatically.
    """
    paths = {}

    # Search directories
    search_dirs = [project_root]
    for subdir in project_root.rglob("*"):
        if subdir.is_dir():
            search_dirs.append(subdir)

    # Find all checkpoint files
    checkpoint_files = {}
    for ext in ("*.pt", "*.pth", "*.ckpt"):
        for f in project_root.rglob(ext):
            checkpoint_files[f.name] = f

    # Map known checkpoints
    checkpoint_map = {
        "grading": ["best_effnet_b0_dr_model.pth"],
        "quality": ["quality_model.pt"],
        "lesion_custom": ["best_lesion_model.pth"],
        "vessel_custom": ["best_vessel_model.pth"],
        "localization_small": ["best_localization_model.pth"],
        "localization_resnet": ["localization_model.pt"],
        "lesion_smp_MA": ["lesion_seg_MA.pt"],
        "lesion_smp_HE": ["lesion_seg_HE.pt"],
        "lesion_smp_EX": ["lesion_seg_EX.pt"],
        "lesion_smp_SE": ["lesion_seg_SE.pt"],
        "vessel_smp": ["vessel_segmentation_model.pt"],
    }

    for key, filenames in checkpoint_map.items():
        for fn in filenames:
            if fn in checkpoint_files:
                paths[key] = checkpoint_files[fn]
                break

    # Find config files
    for f in project_root.rglob("config.json"):
        paths["config"] = f
        break
    for f in project_root.rglob("class_mapping.json"):
        paths["class_mapping"] = f
        break
    for f in project_root.rglob("class_weights.json"):
        paths["class_weights"] = f
        break
    for f in project_root.rglob("calibration_temperature.json"):
        paths["calibration"] = f
        break
    for f in project_root.rglob("metrics.json"):
        if "metrics" in str(f.parent):
            paths["metrics"] = f
            break

    return paths


# ─────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────

def _load_checkpoint(path: Path) -> dict:
    """Load a checkpoint file and return the full checkpoint dict or state_dict."""
    cp = torch.load(str(path), map_location=DEVICE, weights_only=False)
    return cp


def load_grading_model(path: Path) -> nn.Module:
    model = build_grading_model(num_classes=5)
    cp = _load_checkpoint(path)
    sd = cp["model_state_dict"] if "model_state_dict" in cp else cp
    model.load_state_dict(sd, strict=True)
    model.to(DEVICE).eval()
    return model


def load_quality_model(path: Path) -> nn.Module:
    model = build_quality_model(num_classes=3)
    cp = _load_checkpoint(path)
    sd = cp["model_state_dict"] if isinstance(cp, dict) and "model_state_dict" in cp else cp
    model.load_state_dict(sd, strict=True)
    model.to(DEVICE).eval()
    return model


def load_lesion_custom_model(path: Path) -> nn.Module:
    model = LightweightUNet(in_channels=3, out_classes=4, channels=(24, 48, 96, 192))
    cp = _load_checkpoint(path)
    sd = cp["model_state_dict"] if "model_state_dict" in cp else cp
    model.load_state_dict(sd, strict=True)
    model.to(DEVICE).eval()
    return model


def load_vessel_custom_model(path: Path) -> nn.Module:
    model = LightweightUNet(in_channels=3, out_classes=1, channels=(16, 32, 64, 128))
    cp = _load_checkpoint(path)
    sd = cp["model_state_dict"] if "model_state_dict" in cp else cp
    model.load_state_dict(sd, strict=True)
    model.to(DEVICE).eval()
    return model


def load_localization_small_model(path: Path) -> nn.Module:
    model = LightweightLocalizationNet(num_outputs=4)
    cp = _load_checkpoint(path)
    sd = cp["model_state_dict"] if "model_state_dict" in cp else cp
    model.load_state_dict(sd, strict=True)
    model.to(DEVICE).eval()
    return model


def load_localization_resnet_model(path: Path) -> nn.Module:
    model = build_resnet18_localizer(num_outputs=4)
    cp = _load_checkpoint(path)
    sd = cp["model_state_dict"] if isinstance(cp, dict) and "model_state_dict" in cp else cp
    model.load_state_dict(sd, strict=True)
    model.to(DEVICE).eval()
    return model


def load_smp_segmentation_model(path: Path) -> nn.Module:
    if not SMP_AVAILABLE:
        raise ImportError("segmentation_models_pytorch not installed")
    model = smp.UnetPlusPlus(
        encoder_name="timm-efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    cp = _load_checkpoint(path)
    sd = cp["model_state_dict"] if isinstance(cp, dict) and "model_state_dict" in cp else cp
    model.load_state_dict(sd, strict=True)
    model.to(DEVICE).eval()
    return model


def load_calibration(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────────────────────

class ModelRegistry:
    """
    Central registry that discovers, tracks, and lazy-loads all models.
    """

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.paths = discover_workspace(project_root)
        self.models: Dict[str, Optional[nn.Module]] = {}
        self.status: Dict[str, str] = {}
        self.config: Dict[str, Any] = {}
        self.calibration: Dict[str, Any] = {}

        # Load config
        if "config" in self.paths:
            self.config = load_config(self.paths["config"])

        # Load calibration
        if "calibration" in self.paths:
            self.calibration = load_calibration(self.paths["calibration"])

        # Initialize status
        model_keys = [
            "grading", "quality",
            "lesion_smp_MA", "lesion_smp_HE", "lesion_smp_EX", "lesion_smp_SE",
            "vessel_smp", "vessel_custom",
            "localization_small", "localization_resnet",
            "lesion_custom",
        ]
        for key in model_keys:
            if key in self.paths:
                self.status[key] = "discovered"
            else:
                self.status[key] = "not_found"

    def load_required_models(self):
        """Load the essential models for screening."""
        # Grading model (required)
        if "grading" in self.paths:
            try:
                self.models["grading"] = load_grading_model(self.paths["grading"])
                self.status["grading"] = "loaded"
                logger.info("Grading model loaded successfully")
            except Exception as e:
                self.status["grading"] = f"error: {e}"
                logger.error(f"Failed to load grading model: {e}")

        # Quality model (required)
        if "quality" in self.paths:
            try:
                self.models["quality"] = load_quality_model(self.paths["quality"])
                self.status["quality"] = "loaded"
                logger.info("Quality model loaded successfully")
            except Exception as e:
                self.status["quality"] = f"error: {e}"
                logger.error(f"Failed to load quality model: {e}")

    def load_optional_model(self, key: str) -> Optional[nn.Module]:
        """Lazy-load an optional model by key."""
        if key in self.models:
            return self.models[key]

        if key not in self.paths:
            return None

        loaders = {
            "lesion_smp_MA": load_smp_segmentation_model,
            "lesion_smp_HE": load_smp_segmentation_model,
            "lesion_smp_EX": load_smp_segmentation_model,
            "lesion_smp_SE": load_smp_segmentation_model,
            "vessel_smp": load_smp_segmentation_model,
            "vessel_custom": load_vessel_custom_model,
            "localization_small": load_localization_small_model,
            "localization_resnet": load_localization_resnet_model,
            "lesion_custom": load_lesion_custom_model,
        }

        if key in loaders:
            try:
                self.models[key] = loaders[key](self.paths[key])
                self.status[key] = "loaded"
                return self.models[key]
            except Exception as e:
                self.status[key] = f"error: {e}"
                logger.error(f"Failed to load {key}: {e}")
                return None
        return None

    def get_model(self, key: str) -> Optional[nn.Module]:
        """Get a model, loading it if necessary."""
        if key in self.models:
            return self.models[key]
        return self.load_optional_model(key)

    def get_status_table(self) -> list:
        """Return status information for all known models."""
        rows = []
        display_names = {
            "grading": "DR Grading (EfficientNet-B0, 5-class)",
            "quality": "Image Quality (ResNet18, 3-class)",
            "lesion_smp_MA": "Lesion Seg: Microaneurysms (UNet++)",
            "lesion_smp_HE": "Lesion Seg: Haemorrhages (UNet++)",
            "lesion_smp_EX": "Lesion Seg: Hard Exudates (UNet++)",
            "lesion_smp_SE": "Lesion Seg: Soft Exudates (UNet++)",
            "vessel_smp": "Vessel Segmentation (UNet++)",
            "vessel_custom": "Vessel Segmentation (Lightweight)",
            "localization_small": "OD/Fovea Localization (Lightweight)",
            "localization_resnet": "OD/Fovea Localization (ResNet18)",
            "lesion_custom": "Lesion Segmentation (Lightweight, 4-class)",
        }
        for key in display_names:
            status = self.status.get(key, "not_found")
            path = str(self.paths.get(key, "N/A"))
            rows.append({
                "Model": display_names[key],
                "Status": status,
                "Path": path,
            })
        return rows
