"""Run a trained detector on a single document image."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_NAMES
from .preprocessing import load_image, preprocess_image, to_model_input
from .train import default_device


class SignatureDetector:
    """Wraps a YOLO checkpoint with the same preprocessing used in training.

    Args:
        weights: Path to a trained ``best.pt`` checkpoint.
        conf: Minimum confidence for a detection to be kept.
        device: Inference device, e.g. ``"mps"``, ``"cpu"`` or ``"0"``.
        preprocess: Apply the binary mask before inference. The training
            images were preprocessed, so ``True`` matches training conditions.
    """

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.25,
        device: str | None = None,
        preprocess: bool = True,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.conf = conf
        self.device = device or default_device()
        self.preprocess = preprocess

    def predict(self, image_path: str | Path):
        """Return ``(image_bgr, result)`` for one image file."""
        image = load_image(image_path)
        model_input = (
            to_model_input(preprocess_image(image)) if self.preprocess else image
        )
        result = self.model.predict(
            source=model_input,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )[0]
        return image, result

    @staticmethod
    def to_dataframe(result) -> pd.DataFrame:
        """Return detections as a table with class names and pixel boxes."""
        rows = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            rows.append(
                {
                    "class": CLASS_NAMES[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
        return pd.DataFrame(rows, columns=["class", "confidence", "x1", "y1", "x2", "y2"])

    @staticmethod
    def annotate(result) -> np.ndarray:
        """Return the image with detections drawn on it (BGR)."""
        return result.plot()
