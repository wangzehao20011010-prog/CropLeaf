"""Evaluate Task2 10-shot models on official validation set (61-class classification).

- 读取 data/raw/validationset/custom_val_annotations.json
- 加载若干个 Task2 的 best_model.pth（默认 fold1/2/3）
- 在官方 validation 集上计算每个 fold 的 Accuracy / Macro F1
- 支持三折 softmax 概率平均后的集成评估
- 同时导出提交用 CSV：file,label
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
import torchvision.transforms as transforms
import yaml
import sys

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from tools.train import build_model, load_config  # type: ignore


class ValDataset(torch.utils.data.Dataset):
    """官方 validation 集数据集

    期待的标注格式: [{"image_id": str, "disease_class": int}, ...]
    图片路径: data_root / image_id
    """

    def __init__(self, items: List[Dict], data_root: str, transform=None):
        self.items = items
        self.data_root = Path(data_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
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
    parser = argparse.ArgumentParser(description="Evaluate Task2 10-shot models on official val set")
    parser.add_argument(
        "--val-json",
        default="data/raw/validationset/custom_val_annotations.json",
        help="官方 validation 标注 JSON 路径",
    )
    parser.add_argument(
        "--data-root",
        default="data/cleaned",
        help="validation 图片所在根目录 (通常是 data/cleaned)",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "configs/task2_10shot_fold1.yaml",
            "configs/task2_10shot_fold2.yaml",
            "configs/task2_10shot_fold3.yaml",
        ],
        help="Task2 各 fold 的配置文件列表",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="评估 batch 大小"
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation_results/task2_10shot",
        help="评估结果与 csv 输出目录",
    )
    return parser.parse_args()


def load_val_items(val_json: str) -> List[Dict]:
    path = Path(val_json)
    if not path.exists():
        raise FileNotFoundError(f"Validation JSON not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        raise ValueError(f"Validation JSON must be a list, got {type(items)}")
    return items


def load_model_from_checkpoint(config_path: str, checkpoint_path: str, device: torch.device) -> nn.Module:
    config = load_config(config_path)
    model = build_model(config, task_type="classification")
    model.to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)

    state_dict = None
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def evaluate_fold(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回: (preds, probs, targets)"""
    all_probs: List[np.ndarray] = []
    all_preds: List[int] = []
    all_targets: List[int] = []

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            if isinstance(outputs, dict) and "logits" in outputs:
                logits = outputs["logits"]
            else:
                logits = outputs

            probs = softmax(logits).cpu().numpy()  # [B, C]
            preds = np.argmax(probs, axis=1)

            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

    all_probs_arr = np.concatenate(all_probs, axis=0)
    all_preds_arr = np.array(all_preds, dtype=np.int64)
    all_targets_arr = np.array(all_targets, dtype=np.int64)

    assert all_probs_arr.shape[1] == num_classes, "num_classes mismatch in probabilities"

    return all_preds_arr, all_probs_arr, all_targets_arr


def save_csv(image_ids: List[str], preds: np.ndarray, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("file,label\n")
        for img_id, p in zip(image_ids, preds.tolist()):
            f.write(f"{img_id},{p}\n")


def main():
    args = parse_args()

    # 1. 读取官方 validation 标注
    val_items = load_val_items(args.val_json)
    image_ids = [it["image_id"] for it in val_items]

    # 2. 用第一个 config 获取 image_size / num_classes
    with open(args.configs[0], "r", encoding="utf-8") as f:
        cfg0 = yaml.safe_load(f)
    image_size = cfg0["dataset"].get("image_size", 224)
    num_classes = cfg0["model"]["num_classes"]

    # 3. 构建 DataLoader（不 shuffle，保证顺序与 image_ids 对齐）
    transform = build_val_transform(image_size)
    dataset = ValDataset(val_items, data_root=args.data_root, transform=transform)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_fold_probs: List[np.ndarray] = []
    all_targets_ref: np.ndarray = None  # type: ignore

    results = []

    # 4. 依次评估每个 fold
    for idx, cfg_path in enumerate(args.configs, start=1):
        config = load_config(cfg_path)
        ckpt_dir = config["checkpoint"]["save_dir"]
        ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
        if not os.path.exists(ckpt_path):
            print(f"⚠️  Fold {idx}: checkpoint not found: {ckpt_path}, 跳过该 fold")
            continue

        print(f"\n===== Evaluating Fold {idx} =====")
        print(f"Config: {cfg_path}")
        print(f"Checkpoint: {ckpt_path}")

        model = load_model_from_checkpoint(cfg_path, ckpt_path, device)

        preds, probs, targets = evaluate_fold(model, dataloader, device, num_classes)
        acc = accuracy_score(targets, preds)
        f1_macro = f1_score(targets, preds, average="macro")

        print(f"Fold {idx} - Accuracy: {acc:.4f}, Macro F1: {f1_macro:.4f}")
        results.append({"fold": idx, "accuracy": acc, "f1_macro": f1_macro})

        all_fold_probs.append(probs)
        if all_targets_ref is None:
            all_targets_ref = targets
        else:
            assert np.array_equal(
                all_targets_ref, targets
            ), "Targets mismatch between folds (order must be identical)"

        # 保存该 fold 的 csv
        out_dir = Path(args.output_dir)
        csv_path = out_dir / f"task2_10shot_fold{idx}.csv"
        save_csv(image_ids, preds, csv_path)
        print(f"Fold {idx} predictions saved to: {csv_path}")

    # 5. 三折 softmax 集成
    if len(all_fold_probs) >= 2:
        print("\n===== Ensemble (mean softmax over folds) =====")
        prob_stack = np.stack(all_fold_probs, axis=0)  # [F, N, C]
        mean_probs = prob_stack.mean(axis=0)  # [N, C]
        ens_preds = np.argmax(mean_probs, axis=1)

        ens_acc = accuracy_score(all_targets_ref, ens_preds)
        ens_f1 = f1_score(all_targets_ref, ens_preds, average="macro")

        print(f"Ensemble - Accuracy: {ens_acc:.4f}, Macro F1: {ens_f1:.4f}")

        out_dir = Path(args.output_dir)
        csv_path = out_dir / "task2_10shot_ensemble.csv"
        save_csv(image_ids, ens_preds, csv_path)
        print(f"Ensemble predictions saved to: {csv_path}")

    # 6. 保存简单的 metrics json
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"folds": results}, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
