"""Generate a custom validation JSON from validation images.

This script does NOT use the official validation annotations JSON.
Instead, it infers the class label from the filename prefix, e.g.:
    0_3944.jpg -> disease_class = 0
    9_22086.jpg -> disease_class = 9

Only files whose names start with "<int>_" are used. Others are skipped.
The generated JSON can be used with CropDiseaseDataset for evaluation.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate custom validation JSON from image filename prefixes."
    )
    parser.add_argument(
        "--images-dir",
        default="data/raw/validationset/images",
        help="Directory containing validation images.",
    )
    parser.add_argument(
        "--output",
        default="data/raw/validationset/custom_val_annotations.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def build_annotations(images_dir: Path) -> List[Dict]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG", ".PNG"}
    items: List[Dict] = []
    skipped_no_prefix = 0

    for p in sorted(images_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix not in exts:
            continue

        name = p.name
        # Expect format like "<class>_something.ext"
        parts = name.split("_", 1)
        if len(parts) < 2:
            skipped_no_prefix += 1
            continue
        prefix = parts[0]
        try:
            cls = int(prefix)
        except ValueError:
            skipped_no_prefix += 1
            continue

        items.append({"image_id": name, "disease_class": cls})

    print(f"Total files scanned: {len(list(images_dir.iterdir()))}")
    print(f"Valid samples used: {len(items)}")
    print(f"Skipped files (no valid '<int>_' prefix): {skipped_no_prefix}")
    return items


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    output_path = Path(args.output)

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    annotations = build_annotations(images_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"Custom validation annotations saved to: {output_path}")


if __name__ == "__main__":
    main()
