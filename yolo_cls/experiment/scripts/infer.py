import argparse
from pathlib import Path

from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Infer single image or a folder of images.")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model.")
    parser.add_argument("--source", type=Path, required=True, help="Image path or folder path.")
    parser.add_argument("--imgsz", type=int, default=224)
    return parser.parse_args()


def collect_sources(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        files = [p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        return sorted(files)
    raise FileNotFoundError(f"Source not found: {source}")


def main():
    args = parse_args()
    items = collect_sources(args.source)
    if not items:
        print(f"No images found in: {args.source}")
        return

    model = YOLO(args.model)
    results = model.predict(source=[str(x) for x in items], imgsz=args.imgsz, verbose=False)

    for img_path, result in zip(items, results):
        if result.probs is None:
            print(f"{img_path.name}: no classification result")
            continue
        top1_idx = int(result.probs.top1)
        top1_name = result.names[top1_idx]
        top1_conf = float(result.probs.top1conf)
        print(f"{img_path.name}: {top1_name} ({top1_conf:.4f})")


if __name__ == "__main__":
    main()
