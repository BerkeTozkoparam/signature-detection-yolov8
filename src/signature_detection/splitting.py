"""Train / validation / test splitting grouped by source document.

Pages that belong to the same document must stay in the same split. Otherwise
the model would see one page in training and a sibling page in testing, which
inflates the validation and test scores.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import SEED

# GSA file names carry a contract id right after the "gsa_" prefix, e.g.
# "gsa_LAL50113-Lease-_Z-03.png" -> "LAL50113". Pages of one contract share it.
GSA_PREFIX = re.compile(r"(?i)^gsa_[- ]*([a-z]+\d+)")
PAGE_SUFFIX = re.compile(r"-page\d+(_\d+)?$")
EXTENSION = re.compile(r"\.[^.]+$")


def document_key(file_name: str) -> str:
    """Return the document identifier for an image file name."""
    match = GSA_PREFIX.match(file_name)
    if match:
        return match.group(1)
    stem = EXTENSION.sub("", file_name)
    return PAGE_SUFFIX.sub("", stem)


def split_by_document(files: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Assign each file to ``train`` (80%), ``val`` (10%) or ``test`` (10%).

    ``files`` must have a ``file_name`` column and one row per image. The
    returned frame has ``document`` and ``split`` columns added.
    """
    if not files["file_name"].is_unique:
        raise ValueError("file_name must be unique before splitting")

    files = files.reset_index(drop=True).copy()
    files["document"] = files["file_name"].map(document_key)

    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, temp_idx = next(outer.split(files, groups=files["document"]))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(
        inner.split(files.iloc[temp_idx], groups=files.iloc[temp_idx]["document"])
    )

    split = np.empty(len(files), dtype=object)
    split[train_idx] = "train"
    split[temp_idx[val_rel]] = "val"
    split[temp_idx[test_rel]] = "test"
    files["split"] = split

    if (files.groupby("document")["split"].nunique() > 1).any():
        raise RuntimeError("A document was assigned to more than one split")
    return files
