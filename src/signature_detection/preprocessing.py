"""Image loading and the binary preprocessing used for the detector.

The pipeline isolates ink strokes from a scanned document:

1. Grayscale and Gaussian blur.
2. Otsu threshold (ink becomes white on black).
3. Remove long horizontal lines (printed rules and form borders).
4. Remove small speckles with a morphological opening.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageOps

from .config import BLUR_KERNEL, HORIZONTAL_LINE_KERNEL, NOISE_KERNEL

pillow_heif.register_heif_opener()

HEIF_SUFFIXES = {".heic", ".heif"}


def load_image(path: str | Path) -> np.ndarray:
    """Read an image as a BGR ``uint8`` array. HEIC/HEIF is supported."""
    path = Path(path)
    if path.suffix.lower() in HEIF_SUFFIXES:
        with Image.open(path) as pil_image:
            # Apply the EXIF orientation so phone photos are not rotated.
            rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """Return a single-channel binary mask (0 or 255) of the ink strokes."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, HORIZONTAL_LINE_KERNEL)
    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, line_kernel)
    without_lines = cv2.subtract(binary, horizontal_lines)

    noise_kernel = np.ones(NOISE_KERNEL, np.uint8)
    return cv2.morphologyEx(without_lines, cv2.MORPH_OPEN, noise_kernel)


def to_model_input(mask: np.ndarray) -> np.ndarray:
    """Convert a single-channel mask to the 3-channel input YOLO expects."""
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
