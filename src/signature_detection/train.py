"""Train the YOLOv8 detector and evaluate it on the held-out test split."""
from __future__ import annotations

import json
from pathlib import Path

from .config import AUGMENTATION, CLASS_NAMES, OUTPUTS_DIR, RUNS_DIR, SEED, TRAIN_DEFAULTS


def default_device() -> str:
    """Pick the best available accelerator: CUDA, then Apple MPS, then CPU."""
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(
    data_yaml: Path,
    weights: str = TRAIN_DEFAULTS["weights"],
    epochs: int = TRAIN_DEFAULTS["epochs"],
    imgsz: int = TRAIN_DEFAULTS["imgsz"],
    batch: int = TRAIN_DEFAULTS["batch"],
    workers: int = TRAIN_DEFAULTS["workers"],
    device: str | None = None,
    run_name: str = TRAIN_DEFAULTS["run_name"],
    project: Path = RUNS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict:
    """Train, then validate the best checkpoint on the test split.

    Writes the test metrics to ``outputs_dir/metrics_test.json``.
    """
    from ultralytics import YOLO

    device = device or default_device()
    model = YOLO(weights)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        project=str(project),
        name=run_name,
        seed=SEED,
        plots=True,
        **AUGMENTATION,
    )

    save_dir = Path(model.trainer.save_dir)
    best = YOLO(save_dir / "weights" / "best.pt")
    metrics = best.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        device=device,
        project=str(project),
        name=f"{run_name}_test",
        plots=True,
    )

    summary = {
        "run_dir": str(save_dir),
        "device": device,
        "epochs": epochs,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class_mAP50-95": {
            name: float(value) for name, value in zip(CLASS_NAMES, metrics.box.maps)
        },
    }

    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "metrics_test.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
