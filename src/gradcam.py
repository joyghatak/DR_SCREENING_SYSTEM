"""
Grad-CAM implementation for the DR Screening System.

Works with the actual EfficientNet-B0 grading model.
Target layer: features.8 (final convolutional block, before classifier).
Requires gradients — does NOT use torch.inference_mode().
"""
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from typing import Optional, Tuple


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for EfficientNet-B0.
    
    The target layer is `model.features[8]` — the final BatchNorm+SiLU
    of the EfficientNet-B0 stem, producing a 7×7 feature map at 1280 channels.
    """

    def __init__(self, model: torch.nn.Module, target_layer_name: str = "features.8"):
        self.model = model
        self.model.eval()
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._hooks = []

        # Resolve the target layer
        layer = model
        for part in target_layer_name.split("."):
            if part.isdigit():
                layer = layer[int(part)]
            else:
                layer = getattr(layer, part)

        self._hooks.append(
            layer.register_forward_hook(self._save_activation)
        )
        self._hooks.append(
            layer.register_full_backward_hook(self._save_gradient)
        )

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Preprocessed input (1, 3, H, W)
            target_class: Class index to generate CAM for. If None, uses argmax.

        Returns:
            (heatmap, predicted_class): heatmap is H×W float32 in [0, 1]
        """
        self.model.zero_grad()
        input_tensor.requires_grad_(True)

        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)

        if self.activations is None or self.gradients is None:
            self.cleanup()
            return np.zeros((7, 7), dtype=np.float32), target_class

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.astype(np.float32), target_class

    def cleanup(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


def generate_gradcam_overlay(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on the original image.

    Args:
        original_image: RGB uint8 image
        heatmap: Float32 heatmap in [0, 1], any size
        alpha: Blending factor
        colormap: OpenCV colormap

    Returns:
        RGB uint8 overlay image
    """
    h, w = original_image.shape[:2]

    # Resize heatmap to image size
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    # Apply colormap
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = (
        alpha * colored.astype(np.float32) +
        (1 - alpha) * original_image.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    return overlay
