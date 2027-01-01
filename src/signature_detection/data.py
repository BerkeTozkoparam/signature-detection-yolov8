"""Loading and joining the raw annotation tables.

The source dataset ships three CSV files:

* ``image_ids.csv``: one row per image (``id``, ``file_name``, ``width``, ``height``).
* ``train.csv`` / ``test.csv``: one row per bounding box (``image_id``, ``bbox``,
  ``category_id``).

The ``id`` columns restart from 1 in the middle of ``image_ids.csv`` (two
numbering blocks are concatenated), so ``image_id`` is only unique inside a
block. Each row therefore gets a ``block_id`` that increases whenever ``id``
decreases, and images are joined on ``(block_id, image_id)``.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from .config import CLASS_NAMES


def assign_block_ids(table: pd.DataFrame, id_col: str = "id") -> pd.Series:
    """Return a block number that increases each time ``id_col`` decreases."""
    return (table[id_col].diff() < 0).cumsum().astype(int)


def load_categories(data_dir: Path) -> tuple[str, ...]:
    """Read ``categories.csv`` and check that it matches ``CLASS_NAMES``."""
    categories = pd.read_csv(Path(data_dir) / "categories.csv").sort_values("id")
    names = tuple(categories["name"])
    if names != CLASS_NAMES:
        raise ValueError(
            f"categories.csv has classes {names}, expected {CLASS_NAMES}. "
            "Update CLASS_NAMES in config.py before continuing."
        )
    return names


def load_image_table(data_dir: Path) -> pd.DataFrame:
    """Load ``image_ids.csv`` and attach a ``block_id`` to every image."""
    table = pd.read_csv(Path(data_dir) / "image_ids.csv")
    table["block_id"] = assign_block_ids(table)
    table = table.rename(columns={"id": "image_id"})
    return table[["block_id", "image_id", "file_name", "width", "height"]]


def read_annotation_tables(data_dir: Path) -> pd.DataFrame:
    """Concatenate the raw train and test annotation rows (duplicates kept)."""
    frames = []
    for name in ("train", "test"):
        table = pd.read_csv(Path(data_dir) / f"{name}.csv")
        table["block_id"] = assign_block_ids(table)
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def load_raw_annotations(data_dir: Path) -> pd.DataFrame:
    """Return train and test annotations with exact duplicates removed.

    The two files overlap: some boxes appear in both. Removing the exact
    duplicates keeps every box once. Splitting is done later by file, so
    a box never ends up in two splits.
    """
    return read_annotation_tables(data_dir).drop_duplicates().reset_index(drop=True)


def parse_bbox(annotations: pd.DataFrame) -> pd.DataFrame:
    """Expand the ``bbox`` string ``"[x, y, w, h]"`` into normalised columns.

    Coordinates are top-left corner plus size, relative to the image size.
    """
    annotations = annotations.copy()
    boxes = annotations["bbox"].apply(ast.literal_eval)
    annotations[["x", "y", "w", "h"]] = pd.DataFrame(boxes.tolist(), index=annotations.index)
    return annotations.drop(columns="bbox")


def build_annotation_table(data_dir: Path) -> pd.DataFrame:
    """Return one row per unique bounding box, joined with its image.

    Raises ``ValueError`` if any annotation cannot be matched to an image.
    """
    data_dir = Path(data_dir)
    load_categories(data_dir)

    images = load_image_table(data_dir)
    annotations = parse_bbox(load_raw_annotations(data_dir)).rename(
        columns={"id": "annotation_id"}
    )

    merged = annotations.merge(
        images,
        on=["block_id", "image_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} annotations have no matching image")
    return merged.drop(columns="_merge")
