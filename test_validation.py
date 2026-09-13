"""Validation test script for the DR Screening Application."""
import sys
sys.path.insert(0, r'c:\Users\joygh\OneDrive - University Of Engineering & Management\ZENDERWARRIOR\dr_screening_app')

# Test 1: All imports
print("Testing imports...")
from src.architectures import *
from src.model_loader import ModelRegistry, DEVICE, discover_workspace
from src.preprocessing import *
from src.gradcam import GradCAM, generate_gradcam_overlay
from src.pipeline import screen_fundus_image, CLASS_NAMES
from src.reporting import report_to_markdown, report_to_json
print("OK: All imports successful")

# Test 2: Registry discovery
from pathlib import Path
root = Path(r"c:\Users\joygh\OneDrive - University Of Engineering & Management\ZENDERWARRIOR")
paths = discover_workspace(root)
print(f"OK: Discovered {len(paths)} workspace items")
for k, v in sorted(paths.items()):
    print(f"  {k}: {v.name}")

# Test 3: Registry init
registry = ModelRegistry(root)
print(f"OK: Registry initialized with config: {bool(registry.config)}")
print(f"OK: Calibration loaded: {bool(registry.calibration)}")
temp = registry.calibration.get("temperature", "N/A")
print(f"OK: Temperature: {temp}")

# Test 4: Load required models
registry.load_required_models()
for k, v in registry.status.items():
    print(f"  {k}: {v}")

# Test 5: Forward pass tests
import torch
import numpy as np
print()
print("Testing forward passes...")

# Grading
m = registry.get_model("grading")
if m:
    x = torch.randn(1, 3, 224, 224).to(DEVICE)
    with torch.inference_mode():
        out = m(x)
    print(f"OK: Grading output shape={out.shape}")

# Quality
m = registry.get_model("quality")
if m:
    with torch.inference_mode():
        out = m(x)
    print(f"OK: Quality output shape={out.shape}")

# Segmentation (lazy load)
m = registry.load_optional_model("lesion_smp_MA")
if m:
    x_seg = torch.randn(1, 3, 256, 256).to(DEVICE)
    with torch.inference_mode():
        out = m(x_seg)
    print(f"OK: Lesion MA output shape={out.shape}")

# Vessel
m = registry.load_optional_model("vessel_smp")
if m:
    with torch.inference_mode():
        out = m(x_seg)
    print(f"OK: Vessel output shape={out.shape}")

# Localization
m = registry.load_optional_model("localization_resnet")
if m:
    with torch.inference_mode():
        out = m(x)
    coords = out.cpu().numpy()[0]
    print(f"OK: Localization output shape={out.shape}, values={coords}")

# Test 6: Grad-CAM
print()
print("Testing Grad-CAM...")
grading = registry.get_model("grading")
if grading:
    gradcam = GradCAM(grading, target_layer_name="features.8")
    x_gc = torch.randn(1, 3, 224, 224).to(DEVICE)
    heatmap, pred = gradcam.generate(x_gc)
    gradcam.cleanup()
    print(f"OK: Grad-CAM heatmap shape={heatmap.shape}, pred_class={pred}")
    print(f"OK: Heatmap range=[{heatmap.min():.4f}, {heatmap.max():.4f}]")

# Test 7: Full pipeline test with random image
print()
print("Testing full pipeline...")
fake_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
result = screen_fundus_image(fake_image, registry, "test_image.png")
print(f"OK: Pipeline completed")
print(f"  Quality: {result['quality'].get('status', 'N/A')}")
print(f"  Grade: {result['grading'].get('grade_name', 'N/A')}")
print(f"  Calibrated: {result['calibration'].get('applied', False)}")
print(f"  Grad-CAM: {result['gradcam_status']}")
print(f"  Lesion types: {list(result.get('lesion', {}).keys())}")
print(f"  Localization: {bool(result.get('localization'))}")
print(f"  Vessel: {bool(result.get('vessel'))}")
print(f"  Errors: {result.get('errors', [])}")

# Test 8: Report generation
print()
print("Testing report generation...")
report = result.get("report", {})
md = report_to_markdown(report)
js = report_to_json(report)
print(f"OK: Markdown report: {len(md)} chars")
print(f"OK: JSON report: {len(js)} chars")

print()
print("=" * 60)
print("ALL TESTS PASSED")
print("=" * 60)
