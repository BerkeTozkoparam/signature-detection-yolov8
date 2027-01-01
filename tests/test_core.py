"""Unit tests for the data, splitting, preprocessing and label-export logic."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signature_detection.data import assign_block_ids
from signature_detection.dataset import box_to_yolo_line
from signature_detection.preprocessing import preprocess_image
from signature_detection.splitting import document_key, split_by_document

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
requires_data = pytest.mark.skipif(
    not (DATA_DIR / "image_ids.csv").exists(), reason="raw dataset not available"
)


# --- block ids -------------------------------------------------------------

def test_block_ids_increase_when_id_restarts():
    table = pd.DataFrame({"id": [1, 2, 3, 1, 2, 1]})
    assert assign_block_ids(table).tolist() == [0, 0, 0, 1, 1, 2]


# --- YOLO label conversion -------------------------------------------------

def test_box_to_yolo_converts_to_zero_based_centre_format():
    # Source id 2 ("initials") becomes YOLO class 1.
    line = box_to_yolo_line(2, x=0.1, y=0.2, w=0.4, h=0.2)
    cls, xc, yc, w, h = line.split()
    assert cls == "1"
    assert float(xc) == pytest.approx(0.3)
    assert float(yc) == pytest.approx(0.3)
    assert float(w) == pytest.approx(0.4)
    assert float(h) == pytest.approx(0.2)


@pytest.mark.parametrize(
    "args",
    [
        (5, 0.1, 0.1, 0.1, 0.1),   # class id out of range
        (1, 1.2, 0.1, 0.1, 0.1),   # origin outside image
        (1, 0.1, 0.1, 0.0, 0.1),   # zero width
        (1, 0.9, 0.1, 0.2, 0.1),   # runs past the right edge
    ],
)
def test_box_to_yolo_rejects_invalid_boxes(args):
    with pytest.raises(ValueError):
        box_to_yolo_line(*args)


# --- document grouping and splitting ---------------------------------------

def test_gsa_files_share_a_document_key():
    assert document_key("gsa_LAL50113-Lease-_Z-03.png") == document_key("gsa_LAL50113-SLA-1.png")


def test_page_suffix_is_stripped_for_other_files():
    assert document_key("contract-page2_1.png") == "contract"
    assert document_key("nist_r0647_01.png") == "nist_r0647_01"


def test_split_never_puts_one_document_in_two_splits():
    rng = np.random.default_rng(0)
    docs = [f"doc{i}" for i in range(60)]
    names = [f"{d}-page{p}.png" for d in docs for p in range(rng.integers(1, 6))]
    files = pd.DataFrame({"file_name": names, "block_id": 0, "image_id": range(len(names))})

    result = split_by_document(files, seed=42)

    assert set(result["split"]) == {"train", "val", "test"}
    assert (result.groupby("document")["split"].nunique() == 1).all()
    assert len(result) == len(names)


def test_split_rejects_duplicate_file_names():
    files = pd.DataFrame({"file_name": ["a.png", "a.png"], "block_id": 0, "image_id": [1, 2]})
    with pytest.raises(ValueError):
        split_by_document(files)


# --- preprocessing ---------------------------------------------------------

def test_preprocess_returns_binary_mask_and_removes_long_horizontal_lines():
    image = np.full((200, 300, 3), 255, np.uint8)
    image[50, 20:280] = 0          # a long printed rule: should be removed
    image[100:120, 100:110] = 0    # a small ink blob: should survive

    mask = preprocess_image(image)

    assert mask.shape == (200, 300)
    assert set(np.unique(mask)) <= {0, 255}
    assert mask[50, 20:280].sum() == 0
    assert mask[100:120, 100:110].sum() > 0


# --- integration with the real dataset (skipped when data is absent) -------

@requires_data
def test_real_annotations_join_every_box_to_an_image():
    from signature_detection.data import build_annotation_table

    df = build_annotation_table(DATA_DIR)
    assert len(df) == 8022
    assert df["file_name"].nunique() == 2765
