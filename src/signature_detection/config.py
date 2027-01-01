"""Project-wide constants and default paths."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Class ids in the source data are 1-based; YOLO expects 0-based ids.
CLASS_NAMES: tuple[str, ...] = ("signature", "initials", "redaction", "date")

SEED = 42
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RUNS_DIR = PROJECT_ROOT / "runs"

# Preprocessing kernels (see preprocessing.py).
BLUR_KERNEL = (5, 5)
HORIZONTAL_LINE_KERNEL = (60, 1)
NOISE_KERNEL = (2, 2)

# Training hyper-parameters. Augmentation values are the ones used for the
# best model in the original notebook.
TRAIN_DEFAULTS = dict(
    weights="yolov8s.pt",
    epochs=50,
    imgsz=640,
    batch=16,
    workers=4,
    run_name="yolov8_sign_augmented",
)

AUGMENTATION = dict(
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=15.0,
    translate=0.15,
    scale=0.5,
    shear=2.0,
    perspective=0.001,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.15,
)
