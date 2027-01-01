"""Exploratory summary of the dataset, saved to ``outputs/``.

Produces small tables (CSV/JSON) and figures (PNG) that document the data
the model was trained on.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import CLASS_NAMES, OUTPUTS_DIR, SEED, SPLIT_NAMES  # noqa: E402
from .data import build_annotation_table, read_annotation_tables  # noqa: E402
from .preprocessing import load_image, preprocess_image  # noqa: E402
from .splitting import split_by_document  # noqa: E402

FIGURE_DPI = 120


def _draw_boxes(image_bgr: np.ndarray, boxes: pd.DataFrame) -> np.ndarray:
    """Draw normalised boxes (x, y, w, h) on a copy of the image."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    for box in boxes.itertuples(index=False):
        x1, y1 = int(box.x * width), int(box.y * height)
        x2, y2 = int((box.x + box.w) * width), int((box.y + box.h) * height)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 0, 0), max(2, width // 400))
        label = CLASS_NAMES[box.category_id - 1]
        cv2.putText(canvas, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, width / 2500), (255, 0, 0), 2)
    return canvas


def run_eda(data_dir: Path, outputs_dir: Path = OUTPUTS_DIR, seed: int = SEED) -> dict:
    """Compute dataset statistics and write tables and figures."""
    data_dir = Path(data_dir)
    figures = outputs_dir / "figures"
    tables = outputs_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    raw = read_annotation_tables(data_dir)
    annotations = build_annotation_table(data_dir)
    files = split_by_document(
        annotations[["file_name", "block_id", "image_id"]].drop_duplicates(), seed=seed
    )
    annotations = annotations.merge(
        files[["file_name", "split"]], on="file_name", how="left", validate="many_to_one"
    )
    annotations["class"] = annotations["category_id"].map(lambda i: CLASS_NAMES[i - 1])

    # Tables -----------------------------------------------------------------
    split_table = (
        annotations.groupby("split")
        .agg(images=("file_name", "nunique"), boxes=("file_name", "size"))
        .reindex(list(SPLIT_NAMES))
    )
    split_table.to_csv(tables / "split_summary.csv")

    class_table = pd.crosstab(annotations["class"], annotations["split"])
    class_table = class_table.reindex(index=list(CLASS_NAMES), columns=list(SPLIT_NAMES))
    class_table["total"] = class_table.sum(axis=1)
    class_table.to_csv(tables / "class_distribution.csv")

    size_table = (
        annotations.assign(area_pct=annotations["w"] * annotations["h"] * 100)
        .groupby("class")
        .agg(
            count=("class", "size"),
            w_median=("w", "median"),
            h_median=("h", "median"),
            area_pct_median=("area_pct", "median"),
            area_pct_p95=("area_pct", lambda s: s.quantile(0.95)),
        )
        .reindex(list(CLASS_NAMES))
    )
    size_table.round(4).to_csv(tables / "box_size_by_class.csv")

    # Figures ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    class_table[list(SPLIT_NAMES)].plot(kind="bar", stacked=True, ax=ax, rot=0)
    ax.set_title("Bounding boxes per class and split")
    ax.set_ylabel("boxes")
    fig.tight_layout()
    fig.savefig(figures / "class_distribution.png", dpi=FIGURE_DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in CLASS_NAMES:
        subset = annotations[annotations["class"] == name]
        ax.scatter(subset["w"], subset["h"], s=6, alpha=0.4, label=name)
    ax.set_xlabel("box width (fraction of image)")
    ax.set_ylabel("box height (fraction of image)")
    ax.set_title("Box size by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "box_sizes.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # Example: one annotated page and its preprocessed mask.
    sample_file = files.loc[files["split"] == "train", "file_name"].iloc[0]
    sample_boxes = annotations[annotations["file_name"] == sample_file]
    image = load_image(data_dir / "images" / sample_file)
    mask = preprocess_image(image)

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    axes[0].imshow(cv2.cvtColor(_draw_boxes(image, sample_boxes), cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Ground truth: {sample_file}", fontsize=9)
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Preprocessed mask (model input)", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(figures / "sample_annotation_and_mask.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # Summary ----------------------------------------------------------------
    summary = {
        "raw_annotation_rows": int(len(raw)),
        "duplicate_annotation_rows_removed": int(len(raw) - len(annotations)),
        "unique_boxes": int(len(annotations)),
        "images": int(len(files)),
        "boxes_per_image": {
            "mean": round(float(annotations.groupby("file_name").size().mean()), 2),
            "max": int(annotations.groupby("file_name").size().max()),
        },
        "split_images": files["split"].value_counts().reindex(list(SPLIT_NAMES)).to_dict(),
        "documents": int(files["document"].nunique()),
        "file_extensions": files["file_name"].str.extract(r"(\.[^.]+)$")[0]
        .str.lower().value_counts().to_dict(),
        "class_boxes": annotations["class"].value_counts().reindex(list(CLASS_NAMES)).to_dict(),
    }
    (outputs_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=int), encoding="utf-8"
    )
    return summary
