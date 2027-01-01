"""Export the annotated dataset in YOLO format."""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import pandas as pd
import yaml
from tqdm.auto import tqdm

from .config import CLASS_NAMES, SEED, SPLIT_NAMES
from .data import build_annotation_table
from .preprocessing import load_image, preprocess_image
from .splitting import split_by_document


def box_to_yolo_line(class_id: int, x: float, y: float, w: float, h: float) -> str:
    """Convert a top-left ``(x, y, w, h)`` box to a YOLO label line.

    ``class_id`` is the 1-based source id. Output uses 0-based ids and
    centre coordinates. Raises ``ValueError`` for boxes outside the image.
    """
    if not 0 <= class_id - 1 < len(CLASS_NAMES):
        raise ValueError(f"class id {class_id} is out of range")
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError(f"box origin ({x:.4f}, {y:.4f}) is outside the image")
    if not (0 < w <= 1 and 0 < h <= 1):
        raise ValueError(f"box size ({w:.4f}, {h:.4f}) is invalid")
    if x + w > 1.000001 or y + h > 1.000001:
        raise ValueError("box extends beyond the image")

    x_center = x + w / 2
    y_center = y + h / 2
    return f"{class_id - 1} {x_center:.8f} {y_center:.8f} {w:.8f} {h:.8f}"


def build_yolo_dataset(
    data_dir: Path,
    output_dir: Path,
    seed: int = SEED,
) -> dict:
    """Preprocess every image, write YOLO labels and return a report dict.

    Output layout::

        output_dir/
          images/{train,val,test}/*.png
          labels/{train,val,test}/*.txt
          dataset_split.csv
          errors.csv
          data.yaml     (only written when there are no errors)
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    annotations = build_annotation_table(data_dir)
    files = split_by_document(
        annotations[["file_name", "block_id", "image_id"]].drop_duplicates(),
        seed=seed,
    )

    # Start from a clean state so stale files from earlier runs cannot leak in.
    for folder in ("images", "labels"):
        shutil.rmtree(output_dir / folder, ignore_errors=True)
    for split in SPLIT_NAMES:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    boxes_by_file = {name: group for name, group in annotations.groupby("file_name")}
    errors: list[dict] = []

    for row in tqdm(files.itertuples(index=False), total=len(files), desc="Exporting"):
        try:
            image = load_image(data_dir / "images" / row.file_name)
            mask = preprocess_image(image)

            lines = [
                box_to_yolo_line(box.category_id, box.x, box.y, box.w, box.h)
                for box in boxes_by_file[row.file_name].itertuples(index=False)
            ]

            stem = f"doc_{row.block_id}_{row.image_id}"
            image_path = output_dir / "images" / row.split / f"{stem}.png"
            label_path = output_dir / "labels" / row.split / f"{stem}.txt"

            if not cv2.imwrite(str(image_path), mask):
                raise IOError(f"could not write {image_path}")
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as exc:  # keep going, report at the end
            errors.append({"file_name": row.file_name, "error": str(exc)})

    files.to_csv(output_dir / "dataset_split.csv", index=False)
    pd.DataFrame(errors, columns=["file_name", "error"]).to_csv(
        output_dir / "errors.csv", index=False
    )

    if not errors:
        data_yaml = {
            "path": str(output_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(CLASS_NAMES),
            "names": list(CLASS_NAMES),
        }
        (output_dir / "data.yaml").write_text(
            yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
        )

    return {
        "images_exported": int(len(files) - len(errors)),
        "images_failed": len(errors),
        "boxes_total": int(len(annotations)),
        "split_counts": files["split"].value_counts().to_dict(),
        "output_dir": str(output_dir),
    }
