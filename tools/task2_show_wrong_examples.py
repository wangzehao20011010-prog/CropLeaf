"""Show misclassified examples for Task2 10-shot classification.

This script will:
- Read official validation annotations (ground-truth labels)
- Read a prediction CSV (e.g. ensemble results from task2_eval_val.py)
- Find samples where prediction != ground truth
- Randomly select a subset of misclassified samples
- Plot them in a grid with image + GT label + Pred label + a short explanation

Usage example (ensemble results):

    python tools/task2_show_wrong_examples.py \
        --val-json data/raw/validationset/custom_val_annotations.json \
        --data-root data/raw/validationset/images \
        --pred-csv evaluation_results/task2_10shot/task2_10shot_ensemble.csv \
        --num-examples 12

It will save an image like:
    evaluation_results/task2_10shot/plots/wrong_examples.png
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show misclassified examples for Task2 (image + GT + Pred + brief explanation)."
    )
    parser.add_argument(
        "--val-json",
        type=str,
        default="data/raw/validationset/custom_val_annotations.json",
        help="Path to official validation annotations JSON.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/raw/validationset/images",
        help="Root directory of validation images.",
    )
    parser.add_argument(
        "--pred-csv",
        type=str,
        default="evaluation_results/task2_10shot/task2_10shot_ensemble.csv",
        help="Prediction CSV file (file,label) produced by task2_eval_val.py.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=12,
        help="Number of misclassified examples to visualize.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="evaluation_results/task2_10shot/plots/wrong_examples.png",
        help="Path to save the resulting grid image.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2025,
        help="Random seed for sampling examples.",
    )
    return parser.parse_args()


def load_val_labels(val_json: str) -> Tuple[List[str], np.ndarray]:
    """Load ground truth labels from official validation JSON.

    Returns:
        image_ids: list of image file names
        labels: numpy array of shape [N]
    """
    path = Path(val_json)
    if not path.exists():
        raise FileNotFoundError(f"Validation JSON not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        items = json.load(f)

    if not isinstance(items, list):
        raise ValueError(f"Validation JSON must be a list, got {type(items)}")

    image_ids = [str(it["image_id"]) for it in items]
    labels = np.array([int(it["disease_class"]) for it in items], dtype=np.int64)
    return image_ids, labels


def load_predictions(pred_csv: str) -> Dict[str, int]:
    """Load predictions from CSV into a dict: image_id -> predicted_label.

    CSV format is expected to be: file,label (with header).
    """
    path = Path(pred_csv)
    if not path.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {path}")

    pred_map: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            img_id, label_str = row[0], row[1]
            try:
                pred_map[img_id] = int(label_str)
            except ValueError:
                continue
    return pred_map


def explain_confusion(gt: int, pred: int) -> str:
    """Return a brief heuristic explanation string for why GT and Pred might be confused.

    Since we don't have semantic names here, we give generic but reasonable reasons.
    """
    if gt == pred:
        return "预测正确"
    diff = abs(gt - pred)
    if diff <= 2:
        return "类别编号相近，病斑形态或纹理可能相似"
    elif diff <= 10:
        return "可能受光照、拍摄角度或背景影响，导致特征相近"
    else:
        return "病斑区域不明显或噪声较多，模型更依赖整体颜色/形状，造成混淆"


def sample_wrong_examples(
    image_ids: List[str],
    y_true: np.ndarray,
    pred_map: Dict[str, int],
    num_examples: int,
    seed: int,
) -> List[Tuple[str, int, int, str]]:
    """Return a list of (image_id, gt_label, pred_label, explanation) for misclassified samples."""

    wrong_items: List[Tuple[str, int, int, str]] = []
    for img_id, gt in zip(image_ids, y_true):
        if img_id not in pred_map:
            continue
        pred = pred_map[img_id]
        if pred != gt:
            reason = explain_confusion(int(gt), int(pred))
            wrong_items.append((img_id, int(gt), int(pred), reason))

    if not wrong_items:
        raise RuntimeError("No misclassified samples found. Check your prediction CSV.")

    random.seed(seed)
    if len(wrong_items) <= num_examples:
        selected = wrong_items
    else:
        selected = random.sample(wrong_items, num_examples)

    return selected


def plot_examples(
    examples: List[Tuple[str, int, int, str]],
    data_root: str,
    output_path: str,
) -> None:
    """Plot selected examples in a grid and save to file."""

    data_root_path = Path(data_root)
    num = len(examples)

    # Decide grid size (try to make it roughly square)
    cols = min(4, num)
    rows = math.ceil(num / cols)

    fig_width = 4 * cols
    fig_height = 4 * rows
    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height))

    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])

    for idx, (img_id, gt, pred, reason) in enumerate(examples):
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]

        img_path = data_root_path / img_id
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Failed to load {img_path}: {e}")
            # fallback: blank image
            img = Image.new("RGB", (256, 256), (255, 255, 255))

        ax.imshow(img)
        ax.axis("off")
        # 三行标题：文件名 / GT & Pred / 混淆说明
        ax.set_title(f"{img_id}\nGT={gt}, Pred={pred}\n{reason}", fontsize=7)

    # Hide any unused axes
    total_axes = rows * cols
    if total_axes > num:
        for k in range(num, total_axes):
            r = k // cols
            c = k % cols
            axes[r, c].axis("off")

    plt.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved misclassified examples grid to: {out_path}")


def main() -> None:
    args = parse_args()

    # 1. Load ground truth labels
    image_ids, y_true = load_val_labels(args.val_json)
    print(f"Loaded {len(y_true)} validation samples from: {args.val_json}")

    # 2. Load predictions map
    pred_map = load_predictions(args.pred_csv)
    print(f"Loaded predictions for {len(pred_map)} images from: {args.pred_csv}")

    # 3. Sample misclassified examples
    examples = sample_wrong_examples(
        image_ids=image_ids,
        y_true=y_true,
        pred_map=pred_map,
        num_examples=args.num_examples,
        seed=args.seed,
    )
    print(f"Selected {len(examples)} misclassified examples.")

    # 4. Plot and save
    plot_examples(examples, data_root=args.data_root, output_path=args.output_path)


if __name__ == "__main__":
    main()
