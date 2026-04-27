from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a generic 2D perspective-distorted YOLO dataset split.")
    parser.add_argument("--input", required=True, help="Input split directory containing images/ and labels/.")
    parser.add_argument("--output", required=True, help="Output split directory to create.")
    parser.add_argument("--mode", choices=["pitch", "yaw"], default="pitch")
    parser.add_argument("--strength", type=float, default=0.12, help="Perspective offset ratio in [0, 0.3].")
    return parser.parse_args()


def transform_matrix(width: int, height: int, mode: str, strength: float) -> np.ndarray:
    offset_x = width * strength
    offset_y = height * strength
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    if mode == "pitch":
        dst = np.float32([[offset_x, offset_y], [width - offset_x, 0], [width, height], [0, height]])
    else:
        dst = np.float32([[offset_x, 0], [width, offset_y], [width - offset_x, height], [0, height - offset_y]])
    return cv2.getPerspectiveTransform(src, dst)


def warp_image(image_path: Path, output_path: Path, mode: str, strength: float) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]
    matrix = transform_matrix(width, height, mode, strength)
    warped = cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), warped)


def copy_label(label_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if label_path.exists():
        shutil.copy2(label_path, output_path)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    image_dir = input_dir / "images"
    label_dir = input_dir / "labels"

    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    strength = max(0.0, min(args.strength, 0.3))
    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        warp_image(image_path, output_dir / "images" / image_path.name, args.mode, strength)
        label_name = image_path.with_suffix(".txt").name
        copy_label(label_dir / label_name, output_dir / "labels" / label_name)


if __name__ == "__main__":
    main()
