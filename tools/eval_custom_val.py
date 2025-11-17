"""Evaluate best_model.pth on custom validation set.

Assumes:
- Best checkpoint: checkpoints/task1/best_model.pth
- Config: configs/task1.yaml
- Custom val annotations: data/raw/validationset/custom_val_annotations.json

This script builds a standalone Dataset/DataLoader for the custom val set
and uses the same model-building code as train.py to ensure consistency.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report
import torchvision.transforms as transforms

import yaml
import sys

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from tools.train import build_model, load_config  # type: ignore


class SimpleValDataset(torch.utils.data.Dataset):
    """Dataset for custom validation set.

    Expects a list of dicts: {"image_id": str, "disease_class": int}
    and a root directory containing the images.
    """

    def __init__(self, items, data_root, transform=None):
        self.items = items
        self.data_root = Path(data_root)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img_path = self.data_root / it["image_id"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # fallback: black image
            print(f"Failed to load {img_path}: {e}")
            image = Image.new("RGB", (512, 512), (0, 0, 0))

        if self.transform is not None:
            image = self.transform(image)

        label = int(it["disease_class"])
        return image, label


def build_val_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate best model on custom validation set.")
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
        default="data/cleaned",
        help="Root directory where validation images were copied to.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    return parser.parse_args()


def load_checkpoint_model(config_path: str, checkpoint_path: str, device: torch.device):
    config = load_config(config_path)
    model = build_model(config, task_type="classification")
    model.to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)

    # train.py stores under 'model_state_dict'
    state_dict_key_candidates = [
        "model_state_dict",
        "state_dict",
    ]
    state_dict = None
    for k in state_dict_key_candidates:
        if isinstance(ckpt, dict) and k in ckpt:
            state_dict = ckpt[k]
            break
    if state_dict is None:
        # fallback: maybe the whole ckpt is a state_dict
        if isinstance(ckpt, dict):
            state_dict = ckpt
        else:
            raise RuntimeError("Cannot find model state_dict in checkpoint.")

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def evaluate(model, dataloader, device: torch.device):
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            if isinstance(outputs, dict) and "logits" in outputs:
                logits = outputs["logits"]
            else:
                logits = outputs

            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = accuracy_score(all_targets, all_preds)
    f1_macro = f1_score(all_targets, all_preds, average="macro")
    report = classification_report(all_targets, all_preds, digits=4)

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "report": report,
    }


def main():
    args = parse_args()

    # Load custom val annotations
    val_path = Path(args.val_json)
    if not val_path.exists():
        raise FileNotFoundError(f"Validation JSON not found: {val_path}")
    with val_path.open("r", encoding="utf-8") as f:
        val_items = json.load(f)

    # Load config to get image size
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    image_size = cfg["dataset"].get("image_size", 224)

    transform = build_val_transform(image_size)
    dataset = SimpleValDataset(val_items, data_root=args.data_root, transform=transform)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_checkpoint_model(args.config, args.checkpoint, device)

    results = evaluate(model, dataloader, device)

    print("\n===== Custom Validation Results =====")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['f1_macro']:.4f}")
    print("\nClassification Report:\n")
    print(results["report"])


if __name__ == "__main__":
    main()
