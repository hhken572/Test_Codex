import argparse
import time
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture images from USB camera and save into dataset folders."
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root path.")
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val"],
        help="Initial split folder.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        required=True,
        help="Class names. Example: --classes class_a class_b",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index.")
    return parser.parse_args()


def ensure_folders(data_root: Path, classes: list[str]):
    for split in ("train", "val"):
        for cls_name in classes:
            (data_root / split / cls_name).mkdir(parents=True, exist_ok=True)


def next_file_path(folder: Path) -> Path:
    timestamp = int(time.time() * 1000)
    return folder / f"img_{timestamp}.jpg"


def draw_hud(frame, split: str, cls_name: str, saved_count: int):
    lines = [
        f"split: {split}",
        f"class: {cls_name}",
        f"saved: {saved_count}",
        "keys: s=save, n=next class, p=prev class, t=train, v=val, q=quit",
    ]
    y = 30
    for line in lines:
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        y += 30


def main():
    args = parse_args()
    classes = args.classes
    ensure_folders(args.data_root, classes)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera_index}")

    current_split = args.split
    class_idx = 0
    saved_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Cannot read frame from camera.")
            break

        current_class = classes[class_idx]
        draw_hud(frame, current_split, current_class, saved_count)
        cv2.imshow("USB Capture - YOLO CLS", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("n"):
            class_idx = (class_idx + 1) % len(classes)
        elif key == ord("p"):
            class_idx = (class_idx - 1) % len(classes)
        elif key == ord("t"):
            current_split = "train"
        elif key == ord("v"):
            current_split = "val"
        elif key == ord("s"):
            save_folder = args.data_root / current_split / current_class
            out_path = next_file_path(save_folder)
            cv2.imwrite(str(out_path), frame)
            saved_count += 1
            print(f"Saved: {out_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
