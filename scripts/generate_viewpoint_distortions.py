#!/usr/bin/env python3
"""Generate multi-severity pitch/yaw perspective datasets for ACVM.

The script reads a YOLO image/label split and writes distorted images plus
perspective-transformed bounding boxes. It does not modify the original
Roboflow data.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_SEVERITIES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
DEFAULT_VIEWS = ("pitch", "yaw")


@dataclass(frozen=True)
class YoloBox:
    cls: str
    x: float
    y: float
    w: float
    h: float


@dataclass
class DistortionStats:
    split: str
    view: str
    severity: float
    images: int = 0
    boxes_in: int = 0
    boxes_out: int = 0
    missing_labels: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pitch/yaw perspective-distorted YOLO datasets."
    )
    parser.add_argument("--source-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("data_distorted_acvm"))
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        help="Dataset splits under source-root to distort.",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=DEFAULT_VIEWS,
        default=list(DEFAULT_VIEWS),
    )
    parser.add_argument(
        "--severities",
        nargs="+",
        type=float,
        default=list(DEFAULT_SEVERITIES),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per split/view/severity image limit for smoke tests.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def severity_token(severity: float) -> str:
    return f"s{int(round(severity * 100)):03d}"


def dataset_name(split: str, view: str, severity: float) -> str:
    return f"{split}_{view}_{severity_token(severity)}"


def parse_label_file(label_path: Path) -> tuple[list[YoloBox], list[str]]:
    boxes: list[YoloBox] = []
    notes: list[str] = []
    if not label_path.exists():
        return boxes, ["missing_label"]

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            notes.append(f"bad_field_count:{line_number}")
            continue
        try:
            cls = str(int(float(parts[0])))
            x, y, w, h = (float(value) for value in parts[1:])
        except ValueError:
            notes.append(f"non_numeric:{line_number}")
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            notes.append(f"bad_bbox:{line_number}")
            continue
        boxes.append(YoloBox(cls=cls, x=x, y=y, w=w, h=h))
    return boxes, notes


def build_perspective_matrix(width: int, height: int, view: str, severity: float) -> np.ndarray:
    import cv2
    import numpy as np

    severity = max(0.0, min(float(severity), 0.45))
    w = float(width - 1)
    h = float(height - 1)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])

    if view == "pitch":
        inset_x = w * severity
        drop_y = h * severity * 0.45
        dst = np.float32([[inset_x, drop_y], [w - inset_x, drop_y], [w, h], [0, h]])
    elif view == "yaw":
        inset_x = w * severity * 0.45
        inset_y = h * severity
        dst = np.float32([[inset_x, inset_y], [w, 0], [w, h], [inset_x, h - inset_y]])
    else:
        raise ValueError(f"unsupported view: {view}")

    return cv2.getPerspectiveTransform(src, dst)


def transform_box(
    box: YoloBox,
    matrix: np.ndarray,
    width: int,
    height: int,
    min_box_px: float = 2.0,
) -> YoloBox | None:
    import cv2
    import numpy as np

    x1 = (box.x - box.w / 2) * width
    y1 = (box.y - box.h / 2) * height
    x2 = (box.x + box.w / 2) * width
    y2 = (box.y + box.h / 2) * height
    points = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
    transformed = cv2.perspectiveTransform(points, matrix)[0]

    tx1 = float(np.clip(np.min(transformed[:, 0]), 0, width - 1))
    ty1 = float(np.clip(np.min(transformed[:, 1]), 0, height - 1))
    tx2 = float(np.clip(np.max(transformed[:, 0]), 0, width - 1))
    ty2 = float(np.clip(np.max(transformed[:, 1]), 0, height - 1))

    box_w = tx2 - tx1
    box_h = ty2 - ty1
    if box_w < min_box_px or box_h < min_box_px:
        return None

    return YoloBox(
        cls=box.cls,
        x=((tx1 + tx2) / 2) / width,
        y=((ty1 + ty2) / 2) / height,
        w=box_w / width,
        h=box_h / height,
    )


def format_yolo_box(box: YoloBox) -> str:
    values = [box.x, box.y, box.w, box.h]
    if not all(0 <= value <= 1 for value in values[:2]) or not all(
        0 < value <= 1 for value in values[2:]
    ):
        raise ValueError(f"transformed bbox out of range: {box}")
    return f"{box.cls} {box.x:.6f} {box.y:.6f} {box.w:.6f} {box.h:.6f}"


def reset_dataset_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists. Pass --overwrite to rebuild it.")
        shutil.rmtree(path)
    (path / "images").mkdir(parents=True, exist_ok=True)
    (path / "labels").mkdir(parents=True, exist_ok=True)


def write_dataset_yaml(path: Path, title: str) -> None:
    lines = [
        f"# {title}",
        f"path: {path.resolve().as_posix()}",
        "train: images",
        "val: images",
        "test: images",
        "",
        "nc: 1",
        "names:",
        "  0: Fall-Detected",
        "",
    ]
    (path / "data.yaml").write_text("\n".join(lines), encoding="utf-8")


def image_paths_for_split(source_root: Path, split: str) -> list[Path]:
    image_dir = source_root / split / "images"
    paths = [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return paths


def distort_dataset(
    *,
    source_root: Path,
    output_root: Path,
    split: str,
    view: str,
    severity: float,
    limit: int | None,
    overwrite: bool,
) -> DistortionStats:
    import cv2

    name = dataset_name(split, view, severity)
    out_dir = output_root / name
    reset_dataset_dir(out_dir, overwrite)

    image_paths = image_paths_for_split(source_root, split)
    if limit is not None:
        image_paths = image_paths[:limit]

    stats = DistortionStats(split=split, view=view, severity=severity)
    manifest_rows: list[dict[str, str]] = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV could not read image: {image_path}")
        height, width = image.shape[:2]
        matrix = build_perspective_matrix(width, height, view, severity)
        distorted = cv2.warpPerspective(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        label_path = source_root / split / "labels" / f"{image_path.stem}.txt"
        boxes, notes = parse_label_file(label_path)
        if "missing_label" in notes:
            stats.missing_labels += 1

        transformed_boxes = [
            transformed
            for box in boxes
            if (transformed := transform_box(box, matrix, width, height)) is not None
        ]

        out_image = out_dir / "images" / image_path.name
        out_label = out_dir / "labels" / f"{image_path.stem}.txt"
        if not cv2.imwrite(str(out_image), distorted):
            raise ValueError(f"OpenCV could not write image: {out_image}")
        out_label.write_text(
            "\n".join(format_yolo_box(box) for box in transformed_boxes)
            + ("\n" if transformed_boxes else ""),
            encoding="utf-8",
        )

        stats.images += 1
        stats.boxes_in += len(boxes)
        stats.boxes_out += len(transformed_boxes)
        manifest_rows.append(
            {
                "split": split,
                "view": view,
                "severity": f"{severity:.2f}",
                "source_image": str(image_path),
                "output_image": str(out_image),
                "boxes_in": str(len(boxes)),
                "boxes_out": str(len(transformed_boxes)),
                "notes": ";".join(notes),
            }
        )

    write_dataset_yaml(out_dir, f"{split} {view} viewpoint severity {severity:.2f}")
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "view",
                "severity",
                "source_image",
                "output_image",
                "boxes_in",
                "boxes_out",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    return stats


def write_summary(output_root: Path, stats_rows: list[DistortionStats]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "view",
                "severity",
                "images",
                "boxes_in",
                "boxes_out",
                "missing_labels",
            ],
        )
        writer.writeheader()
        for stats in stats_rows:
            writer.writerow(
                {
                    "split": stats.split,
                    "view": stats.view,
                    "severity": f"{stats.severity:.2f}",
                    "images": stats.images,
                    "boxes_in": stats.boxes_in,
                    "boxes_out": stats.boxes_out,
                    "missing_labels": stats.missing_labels,
                }
            )


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()

    if not source_root.exists():
        raise FileNotFoundError(source_root)
    for severity in args.severities:
        if not (0 <= severity <= 0.45):
            raise ValueError("severity values must be in [0, 0.45]")

    stats_rows: list[DistortionStats] = []
    for split in args.splits:
        for view in args.views:
            for severity in args.severities:
                stats = distort_dataset(
                    source_root=source_root,
                    output_root=output_root,
                    split=split,
                    view=view,
                    severity=severity,
                    limit=args.limit,
                    overwrite=args.overwrite,
                )
                stats_rows.append(stats)
                print(
                    f"{dataset_name(split, view, severity)}: "
                    f"{stats.images} images, {stats.boxes_out}/{stats.boxes_in} boxes"
                )

    write_summary(output_root, stats_rows)
    print(f"Wrote distorted datasets under {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
