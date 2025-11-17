"""Grad-CAM visualization for Task1 ResNet50 + MetaEmbedding model.

This script loads the same model architecture as train.py (using configs/task1.yaml)
 and a checkpoint (default: checkpoints/task1/best_model.pth), then generates
 Grad-CAM heatmaps for a given image.

Usage example (from project root):

    python tools/task1_gradcam.py \
        --config configs/task1.yaml \
        --checkpoint checkpoints/task1/best_model.pth \
        --image data/raw/validationset/images/0_3944.jpg \
        --output-dir gradcam_task1

"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from tools.train import build_model, load_config  # type: ignore


class GradCAM:
    """Generic Grad-CAM for a given model and target layer name."""

    def __init__(self, model: torch.nn.Module, target_layer: str):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self._register_hooks()

    def _register_hooks(self) -> None:
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break

        if target_module is None:
            available = [name for name, _ in self.model.named_modules()]
            raise ValueError(
                f"Target layer '{self.target_layer}' not found. "
                f"Available example layers include: {available[:20]} ..."
            )

        def forward_hook(module, inputs, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_module.register_forward_hook(forward_hook)
        # For newer PyTorch versions use register_full_backward_hook
        if hasattr(target_module, "register_full_backward_hook"):
            target_module.register_full_backward_hook(backward_hook)
        else:
            target_module.register_backward_hook(backward_hook)  # type: ignore

    def generate_cam(self, input_tensor: torch.Tensor, class_idx=None):
        """Generate Grad-CAM for a single input image tensor (1 x C x H x W).

        """
        self.model.eval()

        output = self.model(input_tensor)

        # Handle MetaEmbedding head outputs
        if isinstance(output, dict):
            if "logits" in output:
                logits = output["logits"]
            else:
                # Fallback to first tensor value
                logits = next(v for v in output.values() if isinstance(v, torch.Tensor))
        else:
            logits = output

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward(retain_graph=True)

        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]

        # Global average pooling of gradients -> weights
        weights = gradients.mean(dim=(1, 2))  # [C]

        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for c, w in enumerate(weights):
            cam += w * activations[c]

        cam = F.relu(cam)
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        cam_np = cam.detach().cpu().numpy()

        return cam_np, class_idx, float(score.detach().cpu())


def preprocess_image(image_path: Path, image_size: int):
    """Load and preprocess image to match training pipeline."""
    img = Image.open(image_path).convert("RGB")

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    tensor = transform(img).unsqueeze(0)  # 1 x C x H x W
    img_np = np.array(img)
    return tensor, img_np


def overlay_cam_on_image(image_np: np.ndarray, cam: np.ndarray, alpha: float = 0.5):
    """Overlay CAM heatmap on the original image (both in HxWx3 RGB)."""
    h, w = image_np.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    if image_np.max() <= 1:
        base = (image_np * 255).astype(np.uint8)
    else:
        base = image_np.astype(np.uint8)

    overlay = (1 - alpha) * base + alpha * heatmap
    overlay = overlay.astype(np.uint8)

    return overlay, heatmap


def parse_args():
    parser = argparse.ArgumentParser(description="Grad-CAM for Task1 best model.")
    parser.add_argument("--config", default="configs/task1.yaml", help="Path to config file.")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/task1/best_model.pth",
        help="Path to model checkpoint.",
    )
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument(
        "--output-dir",
        default="gradcam_task1",
        help="Directory to save Grad-CAM visualizations.",
    )
    parser.add_argument(
        "--target-layer",
        default="backbone.7",
        help="Target layer name for Grad-CAM (e.g., 'backbone.7' for ResNet50 layer4).",
    )
    parser.add_argument(
        "--class-idx",
        type=int,
        default=None,
        help="Target class index; if omitted, uses predicted class.",
    )
    return parser.parse_args()


def load_task1_model(config_path: str, checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    config = load_config(config_path)
    model = build_model(config, task_type="classification")
    model.to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)

    state_dict = None
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in ckpt:
                state_dict = ckpt[key]
                break
    if state_dict is None and isinstance(ckpt, dict):
        state_dict = ckpt

    if state_dict is None:
        raise RuntimeError("Could not find model state_dict in checkpoint.")

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def main():
    args = parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load config to get image size
    cfg = load_config(args.config)
    image_size = int(cfg["dataset"].get("image_size", 224))

    # Load model
    print("Loading Task1 model...")
    model = load_task1_model(args.config, args.checkpoint, device)

    # Prepare Grad-CAM
    gradcam = GradCAM(model, target_layer=args.target_layer)

    # Preprocess image
    input_tensor, image_np = preprocess_image(image_path, image_size)
    input_tensor = input_tensor.to(device)

    # Generate CAM
    cam, class_idx, score = gradcam.generate_cam(input_tensor, class_idx=args.class_idx)
    print(f"Target class index: {class_idx}, score (logit): {score:.4f}")

    overlay, heatmap = overlay_cam_on_image(image_np, cam, alpha=0.5)

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_name = image_path.stem
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)

    overlay_path = output_dir / f"{base_name}_overlay.jpg"
    heatmap_path = output_dir / f"{base_name}_heatmap.jpg"

    cv2.imwrite(str(overlay_path), overlay_bgr)
    cv2.imwrite(str(heatmap_path), heatmap_bgr)

    print(f"Saved overlay to: {overlay_path}")
    print(f"Saved heatmap to: {heatmap_path}")


if __name__ == "__main__":
    main()
