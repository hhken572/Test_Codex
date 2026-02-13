import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO classification model.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to dataset root.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n-cls.pt",
        help="Pretrained cls model checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--project", type=str, default="runs/classify")
    parser.add_argument("--name", type=str, default="train")
    parser.add_argument("--device", type=str, default=None, help="ex: 0, cpu")
    return parser.parse_args()


def validate_dataset(data_root: Path):
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    train_dir = data_root / "train"
    val_dir = data_root / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected dataset structure: {data_root}/train/<class> and {data_root}/val/<class>"
        )


def main():
    args = parse_args()
    validate_dataset(args.data_root)

    model = YOLO(args.model)
    train_kwargs = dict(
        data=str(args.data_root),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )
    if args.device is not None:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
