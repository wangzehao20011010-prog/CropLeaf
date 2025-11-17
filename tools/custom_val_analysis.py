"""Custom validation analysis for Task1.

Steps:
1. Run inference on the custom validation set (data/raw/validationset/custom_val_annotations.json).
2. Save per-sample predictions (image_id, true_label, pred_label, confidence, correct).
3. Automatically select misclassified samples and generate Grad-CAM visualizations.

Outputs (by default):
- logs/task1/custom_val_analysis/custom_val_predictions.json
- logs/task1/custom_val_analysis/metrics.json
- logs/task1/custom_val_analysis/gradcam_misclassified/*.jpg

Usage example (from project root):

    python tools/custom_val_analysis.py \
        --config configs/task1.yaml \
        --checkpoint checkpoints/task1/best_model.pth \
        --val-json data/raw/validationset/custom_val_annotations.json \
        --data-root data/raw/validationset/images \
        --output-dir logs/task1/custom_val_analysis \
        --max-samples 50

"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Add project root to path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from tools.task1_gradcam import (  # type: ignore
    GradCAM,
    load_task1_model,
    preprocess_image,
    overlay_cam_on_image,
)
from tools.train import load_config  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Custom validation analysis with Grad-CAM.")
    parser.add_argument("--config", default="configs/task1.yaml", help="Path to config file.")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/task1/best_model.pth",
        help="Path to best model checkpoint.",
    )
    parser.add_argument(
        "--val-json",
        default="data/raw/validationset/custom_val_annotations.json",
        help="Custom validation annotations JSON.",
    )
    parser.add_argument(
        "--data-root",
        default="data/raw/validationset/images",
        help="Root directory where validation images are stored.",
    )
    parser.add_argument(
        "--output-dir",
        default="logs/task1/custom_val_analysis",
        help="Directory to save predictions, metrics, and Grad-CAM images.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Maximum number of misclassified samples to visualize with Grad-CAM.",
    )
    parser.add_argument(
        "--target-layer",
        default="backbone.7",
        help="Target layer name for Grad-CAM (e.g., 'backbone.7' for ResNet50 layer4).",
    )
    return parser.parse_args()


def run_inference(
    config_path: str,
    checkpoint_path: str,
    val_items: List[Dict],
    data_root: Path,
    device: torch.device,
) -> Dict:
    """Run inference on all validation samples and collect predictions.

    Returns a dict with:
        - predictions: list of per-sample dicts
        - metrics: aggregate metrics
    """
    cfg = load_config(config_path)
    image_size = int(cfg["dataset"].get("image_size", 224))

    print("Loading Task1 model for inference...")
    model = load_task1_model(config_path, checkpoint_path, device)

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_confidences: List[float] = []
    pred_records: List[Dict] = []

    model.eval()

    with torch.no_grad():
        for idx, item in enumerate(val_items):
            image_id = item["image_id"]
            true_label = int(item["disease_class"])
            img_path = data_root / image_id

            if not img_path.exists():
                print(f"[WARN] Image not found, skipping: {img_path}")
                continue

            input_tensor, _ = preprocess_image(img_path, image_size)
            input_tensor = input_tensor.to(device)

            outputs = model(input_tensor)
            if isinstance(outputs, dict):
                if "logits" in outputs:
                    logits = outputs["logits"]
                else:
                    # Fallback to first tensor value
                    logits = next(v for v in outputs.values() if isinstance(v, torch.Tensor))
            else:
                logits = outputs

            probs = torch.softmax(logits, dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            confidence = float(probs[0, pred_idx].item())

            all_preds.append(pred_idx)
            all_targets.append(true_label)
            all_confidences.append(confidence)

            pred_records.append(
                {
                    "image_id": image_id,
                    "true_label": true_label,
                    "pred_label": pred_idx,
                    "confidence": confidence,
                    "correct": pred_idx == true_label,
                }
            )

            if (idx + 1) % 200 == 0:
                print(f"Processed {idx + 1}/{len(val_items)} images...")

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    report_str = classification_report(y_true, y_pred, digits=4)

    metrics = {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "num_samples": int(len(all_targets)),
        "report": report_str,
    }

    print("\n===== Custom Validation Metrics (recomputed) =====")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {f1_macro:.4f}")

    return {"predictions": pred_records, "metrics": metrics}


def generate_gradcam_for_misclassified(
    model: torch.nn.Module,
    val_items: List[Dict],
    predictions: List[Dict],
    data_root: Path,
    device: torch.device,
    output_dir: Path,
    target_layer: str,
    max_samples: int,
    image_size: int,
) -> List[Dict]:
    """Generate Grad-CAM overlays for misclassified samples.

    Returns a list of records for which Grad-CAM images were generated.
    """
    misclassified = [p for p in predictions if not p.get("correct", False)]
    if not misclassified:
        print("No misclassified samples found. Skipping Grad-CAM generation.")
        return []

    if max_samples > 0 and len(misclassified) > max_samples:
        misclassified = misclassified[:max_samples]

    print(f"Generating Grad-CAM for {len(misclassified)} misclassified samples...")

    gradcam = GradCAM(model, target_layer=target_layer)

    gc_dir = output_dir / "gradcam_misclassified"
    gc_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []

    for idx, rec in enumerate(misclassified):
        image_id = rec["image_id"]
        true_label = rec["true_label"]
        pred_label = rec["pred_label"]
        confidence = rec["confidence"]

        img_path = data_root / image_id
        if not img_path.exists():
            print(f"[WARN] Image not found for Grad-CAM, skipping: {img_path}")
            continue

        input_tensor, image_np = preprocess_image(img_path, image_size)
        input_tensor = input_tensor.to(device)

        cam, class_idx, score = gradcam.generate_cam(input_tensor, class_idx=pred_label)

        overlay, heatmap = overlay_cam_on_image(image_np, cam, alpha=0.5)

        stem = Path(image_id).stem
        overlay_name = f"{stem}_true{true_label}_pred{pred_label}_overlay.jpg"
        heatmap_name = f"{stem}_true{true_label}_pred{pred_label}_heatmap.jpg"

        overlay_path = gc_dir / overlay_name
        heatmap_path = gc_dir / heatmap_name

        # Save using OpenCV (expects BGR)
        import cv2

        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)

        cv2.imwrite(str(overlay_path), overlay_bgr)
        cv2.imwrite(str(heatmap_path), heatmap_bgr)

        records.append(
            {
                "image_id": image_id,
                "true_label": true_label,
                "pred_label": pred_label,
                "confidence": confidence,
                "gradcam_overlay": str(overlay_path),
                "gradcam_heatmap": str(heatmap_path),
            }
        )

        if (idx + 1) % 20 == 0:
            print(f"Grad-CAM generated for {idx + 1}/{len(misclassified)} samples...")

    print("Grad-CAM generation finished.")
    return records


def main() -> None:
    args = parse_args()

    val_path = Path(args.val_json)
    if not val_path.exists():
        raise FileNotFoundError(f"Validation JSON not found: {val_path}")

    with val_path.open("r", encoding="utf-8") as f:
        val_items: List[Dict] = json.load(f)

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # First pass: run inference and save predictions/metrics
    inference_results = run_inference(
        args.config,
        args.checkpoint,
        val_items,
        data_root,
        device,
    )

    predictions = inference_results["predictions"]
    metrics = inference_results["metrics"]

    # Save predictions and metrics
    preds_path = output_dir / "custom_val_predictions.json"
    metrics_path = output_dir / "metrics.json"

    with preds_path.open("w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Saved per-sample predictions to: {preds_path}")
    print(f"Saved metrics to: {metrics_path}")

    # Load config again to get image size for Grad-CAM
    cfg = load_config(args.config)
    image_size = int(cfg["dataset"].get("image_size", 224))

    # Reload model for Grad-CAM (ensures same weights, but could reuse)
    model = load_task1_model(args.config, args.checkpoint, device)

    gradcam_records = generate_gradcam_for_misclassified(
        model,
        val_items,
        predictions,
        data_root,
        device,
        output_dir,
        target_layer=args.target_layer,
        max_samples=args.max_samples,
        image_size=image_size,
    )

    if gradcam_records:
        gc_index_path = output_dir / "gradcam_misclassified_index.json"
        with gc_index_path.open("w", encoding="utf-8") as f:
            json.dump(gradcam_records, f, ensure_ascii=False, indent=2)
        print(f"Saved Grad-CAM index to: {gc_index_path}")
    else:
        print("No Grad-CAM images generated (no misclassified samples or max_samples=0).")


if __name__ == "__main__":
    main()
