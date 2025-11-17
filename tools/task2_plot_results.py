"""Visualize Task2 10-shot classification results.

This script reads:
- Official validation annotations (ground truth labels)
- A prediction CSV (e.g. ensemble results from task2_eval_val.py)

Then it computes:
- Confusion matrix
- Per-class F1 scores

And saves:
- confusion_matrix.png
- per_class_f1.png

Usage example (ensemble results):

    python tools/task2_plot_results.py \
        --val-json data/raw/validationset/custom_val_annotations.json \
        --pred-csv evaluation_results/task2_10shot/task2_10shot_ensemble.csv
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize Task2 10-shot classification results (confusion matrix & per-class F1)."
    )
    parser.add_argument(
        "--val-json",
        type=str,
        default="data/raw/validationset/custom_val_annotations.json",
        help="Path to official validation annotations JSON.",
    )
    parser.add_argument(
        "--pred-csv",
        type=str,
        default="evaluation_results/task2_10shot/task2_10shot_ensemble.csv",
        help="Prediction CSV file (file,label) produced by task2_eval_val.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results/task2_10shot/plots",
        help="Directory to save visualization images.",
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


def load_predictions(pred_csv: str, image_ids: List[str]) -> np.ndarray:
    """Load predictions from CSV and align them with given image_ids.

    The CSV is expected to have header 'file,label'. We build a mapping
    from file -> label, then construct predictions in the same order as
    the provided image_ids.
    """
    path = Path(pred_csv)
    if not path.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {path}")

    pred_map: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        # Expect header: file,label
        for row in reader:
            if len(row) < 2:
                continue
            img_id, label_str = row[0], row[1]
            try:
                pred_map[img_id] = int(label_str)
            except ValueError:
                continue

    preds: List[int] = []
    missing: List[str] = []
    for img_id in image_ids:
        if img_id in pred_map:
            preds.append(pred_map[img_id])
        else:
            missing.append(img_id)

    if missing:
        raise RuntimeError(
            f"{len(missing)} image_ids from val_json not found in pred_csv. "
            f"Example missing: {missing[:5]}"
        )

    return np.array(preds, dtype=np.int64)


def plot_confusion_matrix(
    cm: np.ndarray, output_path: Path, title: str = "Confusion Matrix"
) -> None:
    """Plot and save confusion matrix image.

    Note: with 61 classes, the matrix will be dense; we mainly use this as
    a qualitative visualization (which classes are most confused).
    """
    num_classes = cm.shape[0]
    fig_size = 8 + num_classes / 15.0  # scale figure size a bit with class count
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    # To avoid overcrowding, only show ticks sparsely if many classes
    if num_classes <= 20:
        tick_positions = np.arange(num_classes)
    else:
        step = max(1, num_classes // 10)
        tick_positions = np.arange(0, num_classes, step)

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(tick_positions, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(tick_positions, fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_per_class_f1(
    per_class_f1: np.ndarray,
    output_path: Path,
    title: str = "Per-class F1 scores",
) -> None:
    """Plot and save per-class F1 bar chart.

    Bars are sorted by F1 score (ascending) for better readability.
    """
    num_classes = per_class_f1.shape[0]
    indices = np.arange(num_classes)
    # Sort classes by F1
    order = np.argsort(per_class_f1)
    sorted_f1 = per_class_f1[order]

    fig_width = 8 + num_classes / 10.0
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    # use a valid matplotlib color name
    ax.bar(np.arange(num_classes), sorted_f1, color="tab:blue")

    ax.set_title(title)
    ax.set_xlabel("Class index (sorted by F1)")
    ax.set_ylabel("F1 score")

    # Mark x-ticks sparsely
    if num_classes <= 20:
        xticks = np.arange(num_classes)
    else:
        step = max(1, num_classes // 10)
        xticks = np.arange(0, num_classes, step)

    ax.set_xticks(xticks)
    ax.set_xticklabels(order[xticks], rotation=45, ha="right", fontsize=8)

    ax.set_ylim(0.0, 1.0)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    # 1. Load ground truth labels
    image_ids, y_true = load_val_labels(args.val_json)
    print(f"Loaded {len(y_true)} validation samples from: {args.val_json}")

    # 2. Load predictions and align with ground truth
    y_pred = load_predictions(args.pred_csv, image_ids)
    print(f"Loaded predictions from: {args.pred_csv}")

    if y_pred.shape[0] != y_true.shape[0]:
        raise RuntimeError(
            f"Prediction length ({y_pred.shape[0]}) does not match ground truth length ({y_true.shape[0]})."
        )

    # 3. Compute metrics
    num_classes = int(max(y_true.max(), y_pred.max()) + 1)
    labels = np.arange(num_classes)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=labels)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"Macro F1 (recomputed): {macro_f1:.4f}")

    # 4. Plot and save
    output_dir = Path(args.output_dir)
    cm_path = output_dir / "confusion_matrix.png"
    f1_path = output_dir / "per_class_f1.png"

    print(f"Saving confusion matrix to: {cm_path}")
    plot_confusion_matrix(cm, cm_path, title="Task2 Confusion Matrix")

    print(f"Saving per-class F1 plot to: {f1_path}")
    plot_per_class_f1(per_class_f1, f1_path, title="Task2 Per-class F1 scores")

    print("Done.")


if __name__ == "__main__":
    main()
