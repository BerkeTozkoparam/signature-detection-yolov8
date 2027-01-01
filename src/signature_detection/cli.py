"""Command-line interface: ``signature-detection {eda,build,train,predict}``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_PROCESSED_DIR,
    OUTPUTS_DIR,
    RUNS_DIR,
    SEED,
    TRAIN_DEFAULTS,
)


def _cmd_eda(args: argparse.Namespace) -> None:
    from .eda import run_eda

    summary = run_eda(args.data_dir, args.outputs_dir, seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=int))


def _cmd_build(args: argparse.Namespace) -> None:
    from .dataset import build_yolo_dataset

    report = build_yolo_dataset(args.data_dir, args.output_dir, seed=args.seed)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=int))
    if report["images_failed"]:
        raise SystemExit(f"{report['images_failed']} images failed; see errors.csv")


def _cmd_train(args: argparse.Namespace) -> None:
    from .train import train

    summary = train(
        data_yaml=args.data_yaml,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        run_name=args.run_name,
        project=args.project,
        outputs_dir=args.outputs_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _cmd_predict(args: argparse.Namespace) -> None:
    import cv2

    from .predict import SignatureDetector

    detector = SignatureDetector(
        args.weights, conf=args.conf, device=args.device, preprocess=args.preprocess
    )
    image, result = detector.predict(args.image)
    detections = detector.to_dataframe(result)
    print(detections.to_string(index=False) if len(detections) else "No detections.")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), detector.annotate(result))
        print(f"Saved annotated image to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="signature-detection", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("eda", help="Compute dataset statistics and figures")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    p.add_argument("--seed", type=int, default=SEED)
    p.set_defaults(func=_cmd_eda)

    p = sub.add_parser("build", help="Export the YOLO dataset")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    p.add_argument("--seed", type=int, default=SEED)
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("train", help="Train YOLOv8 and evaluate on the test split")
    p.add_argument("--data-yaml", type=Path, default=DEFAULT_PROCESSED_DIR / "data.yaml")
    p.add_argument("--weights", default=TRAIN_DEFAULTS["weights"])
    p.add_argument("--epochs", type=int, default=TRAIN_DEFAULTS["epochs"])
    p.add_argument("--imgsz", type=int, default=TRAIN_DEFAULTS["imgsz"])
    p.add_argument("--batch", type=int, default=TRAIN_DEFAULTS["batch"])
    p.add_argument("--workers", type=int, default=TRAIN_DEFAULTS["workers"])
    p.add_argument("--device", default=None, help="mps, cpu or a CUDA index such as 0")
    p.add_argument("--run-name", default=TRAIN_DEFAULTS["run_name"])
    p.add_argument("--project", type=Path, default=RUNS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("predict", help="Detect signatures on one image")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--no-preprocess",
        dest="preprocess",
        action="store_false",
        help="Run on the raw image instead of the binary mask",
    )
    p.add_argument("--output", type=Path, default=None, help="Where to save the annotated image")
    p.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
