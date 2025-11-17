"""Utility to integrate official validation set into the Task1 pipeline.

Steps:
1. Copy images from data/raw/validationset/images to data/cleaned.
2. Append their annotations into data/split/task1_split.json (val part).

This script is idempotent: existing files and split entries will be skipped.
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy validation images and update Task1 split file."
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw/validationset",
        help="Root directory of the raw validation set (contains images/ and annotations).",
    )
    parser.add_argument(
        "--annotations",
        default="data/raw/validationset/AgriculturalDisease_validation_annotations.json",
        help="Path to validation annotations JSON.",
    )
    parser.add_argument(
        "--data-root",
        default="data/cleaned",
        help="Dataset root used by the training config (configs/task1.yaml).",
    )
    parser.add_argument(
        "--split-file",
        default="data/split/task1_split.json",
        help="JSON split file to update (must contain 'train' and 'val').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview actions without copying files or modifying JSON.",
    )
    return parser.parse_args()


def load_annotations(path: Path) -> List[Dict]:
    """Load validation annotations as a list of dicts.

    Expected format: [{"disease_class": int, "image_id": str}, ...]
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Annotation file must be a list, got {type(data)}")
    for item in data:
        if "image_id" not in item or "disease_class" not in item:
            raise ValueError("Each annotation must contain 'image_id' and 'disease_class'.")
    return data


def copy_images(
    annotations: List[Dict], src_images_root: Path, dst_root: Path, dry_run: bool
) -> Dict:
    """Copy images from src_images_root to dst_root according to annotations.

    Images are expected at: src_images_root / image_id
    They will be copied to: dst_root / image_id
    """
    stats = {"copied": 0, "skipped": 0, "missing": []}

    for item in annotations:
        image_rel = Path(item["image_id"])  # keep possible subdirectories
        src_path = src_images_root / image_rel
        dst_path = dst_root / image_rel

        if not src_path.exists():
            stats["missing"].append(image_rel.as_posix())
            continue

        if dst_path.exists():
            stats["skipped"] += 1
            continue

        if not dry_run:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)

        stats["copied"] += 1

    return stats


def backup_split(split_path: Path) -> Path:
    """Create a backup of the split file next to the original."""
    base = split_path.with_suffix(split_path.suffix + ".bak")
    backup = base
    idx = 1
    while backup.exists():
        backup = split_path.with_suffix(split_path.suffix + f".bak{idx}")
        idx += 1
    shutil.copy2(split_path, backup)
    return backup


def update_split_file(
    split_path: Path,
    annotations: List[Dict],
    dry_run: bool,
) -> Tuple[int, int]:
    """Append validation annotations to the 'val' part of the split file.

    If some of these images are present in 'train', they will be removed from 'train'.

    Returns (num_new_val, num_removed_from_train).
    """
    with split_path.open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    train_entries = list(split_data.get("train", []))
    val_entries = list(split_data.get("val", []))

    train_ids = {e["image_id"] for e in train_entries}
    val_ids = {e["image_id"] for e in val_entries}

    new_val_entries: List[Dict] = []
    removed_from_train = 0

    for item in annotations:
        image_id = Path(item["image_id"]).as_posix()

        if image_id in val_ids:
            # already in val, skip
            continue

        if image_id in train_ids:
            # remove from train to avoid leakage
            train_entries = [e for e in train_entries if e["image_id"] != image_id]
            train_ids.remove(image_id)
            removed_from_train += 1

        new_val_entries.append(
            {"image_id": image_id, "disease_class": item["disease_class"]}
        )

    if dry_run:
        return len(new_val_entries), removed_from_train

    val_entries.extend(new_val_entries)
    split_data["train"] = train_entries
    split_data["val"] = val_entries

    backup = backup_split(split_path)
    print(f"Backup of split file saved to: {backup}")

    with split_path.open("w", encoding="utf-8") as f:
        json.dump(split_data, f, ensure_ascii=False, indent=2)

    return len(new_val_entries), removed_from_train


def main() -> None:
    args = parse_args()

    raw_dir = Path(args.raw_dir)
    src_images_root = raw_dir / "images"
    annotations_path = Path(args.annotations)
    data_root = Path(args.data_root)
    split_path = Path(args.split_file)

    if not src_images_root.exists():
        raise FileNotFoundError(f"Validation images directory not found: {src_images_root}")
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotations_path}")
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    annotations = load_annotations(annotations_path)
    print(f"Loaded {len(annotations)} validation annotations.")

    copy_stats = copy_images(annotations, src_images_root, data_root, args.dry_run)
    print(
        "Copy summary - copied: {copied}, skipped(existing): {skipped}, missing: {missing}".format(
            copied=copy_stats["copied"],
            skipped=copy_stats["skipped"],
            missing=len(copy_stats["missing"]),
        )
    )
    if copy_stats["missing"]:
        print("Missing files (first 5):", copy_stats["missing"][:5])

    added_val, removed_train = update_split_file(split_path, annotations, args.dry_run)
    print(
        "Split summary - new val entries: {val}, removed from train: {train}".format(
            val=added_val,
            train=removed_train,
        )
    )

    if args.dry_run:
        print("Dry run only. No files were actually copied or modified.")
    else:
        print("Validation integration finished.")


if __name__ == "__main__":
    main()
