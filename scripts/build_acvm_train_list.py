#!/usr/bin/env python3
"""Build YOLO train-list files for ACVM stages."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_VIEWS = ("pitch", "yaw")


@dataclass(frozen=True)
class TrainListSummary:
    output: Path
    clean_count: int
    distorted_count: int
    total_count: int
    requested_distorted_fraction: float
    actual_distorted_fraction: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an ACVM YOLO train list.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--distorted-root", type=Path, default=Path("data_distorted_acvm"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--distorted-fraction",
        type=float,
        required=True,
        help="Final distorted image fraction, e.g. 0.15 means 15%%.",
    )
    parser.add_argument("--views", nargs="+", choices=DEFAULT_VIEWS, default=list(DEFAULT_VIEWS))
    parser.add_argument("--severities", nargs="+", type=float, required=True)
    parser.add_argument("--seed", type=int, default=20260430)
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional clean image cap for smoke tests.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional JSON summary output path.",
    )
    return parser.parse_args()


def severity_token(severity: float) -> str:
    return f"s{int(round(severity * 100)):03d}"


def dataset_name(split: str, view: str, severity: float) -> str:
    return f"{split}_{view}_{severity_token(severity)}"


def image_paths(image_dir: Path) -> list[Path]:
    if not image_dir.exists():
        raise FileNotFoundError(image_dir)
    return [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def label_path_for_image(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def validate_yolo_pair(image_path: Path) -> None:
    label_path = label_path_for_image(image_path)
    if not label_path.exists():
        raise FileNotFoundError(f"missing label for {image_path}: {label_path}")
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO fields")
        cls, x, y, w, h = parts
        int(float(cls))
        x, y, w, h = (float(value) for value in (x, y, w, h))
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{label_path}:{line_number}: bbox outside [0, 1]")


def collect_clean_paths(data_root: Path, split: str, sample_limit: int | None) -> list[Path]:
    paths = image_paths(data_root / split / "images")
    if sample_limit is not None:
        paths = paths[:sample_limit]
    for path in paths:
        validate_yolo_pair(path)
    return paths


def collect_distorted_paths(
    distorted_root: Path,
    split: str,
    views: list[str],
    severities: list[float],
) -> list[Path]:
    paths: list[Path] = []
    for view in views:
        for severity in severities:
            image_dir = distorted_root / dataset_name(split, view, severity) / "images"
            view_paths = image_paths(image_dir)
            for path in view_paths:
                validate_yolo_pair(path)
            paths.extend(view_paths)
    return sorted(paths)


def build_train_list(
    *,
    data_root: Path,
    distorted_root: Path,
    split: str,
    output: Path,
    distorted_fraction: float,
    views: list[str],
    severities: list[float],
    seed: int,
    sample_limit: int | None,
    metadata: Path | None,
) -> TrainListSummary:
    if not (0 <= distorted_fraction < 1):
        raise ValueError("--distorted-fraction must be in [0, 1)")

    rng = random.Random(seed)
    clean_paths = collect_clean_paths(data_root, split, sample_limit)
    distorted_candidates = collect_distorted_paths(distorted_root, split, views, severities)

    target_distorted_count = round(
        len(clean_paths) * distorted_fraction / max(1e-9, 1 - distorted_fraction)
    )
    target_distorted_count = min(target_distorted_count, len(distorted_candidates))
    selected_distorted = rng.sample(distorted_candidates, target_distorted_count)

    combined = [path.resolve() for path in clean_paths + selected_distorted]
    rng.shuffle(combined)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(str(path) for path in combined) + ("\n" if combined else ""),
        encoding="utf-8",
    )

    summary = TrainListSummary(
        output=output,
        clean_count=len(clean_paths),
        distorted_count=len(selected_distorted),
        total_count=len(combined),
        requested_distorted_fraction=distorted_fraction,
        actual_distorted_fraction=(len(selected_distorted) / len(combined) if combined else 0),
    )

    if metadata is not None:
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(
            json.dumps(
                {
                    "output": str(output),
                    "split": split,
                    "views": views,
                    "severities": [round(value, 4) for value in severities],
                    "seed": seed,
                    "sample_limit": sample_limit,
                    "clean_count": summary.clean_count,
                    "distorted_count": summary.distorted_count,
                    "total_count": summary.total_count,
                    "requested_distorted_fraction": summary.requested_distorted_fraction,
                    "actual_distorted_fraction": summary.actual_distorted_fraction,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return summary


def main() -> int:
    args = parse_args()
    summary = build_train_list(
        data_root=args.data_root.resolve(),
        distorted_root=args.distorted_root.resolve(),
        split=args.split,
        output=args.output.resolve(),
        distorted_fraction=args.distorted_fraction,
        views=list(args.views),
        severities=list(args.severities),
        seed=args.seed,
        sample_limit=args.sample_limit,
        metadata=args.metadata.resolve() if args.metadata else None,
    )
    print(
        f"Wrote {summary.output}: clean={summary.clean_count}, "
        f"distorted={summary.distorted_count}, total={summary.total_count}, "
        f"actual_distorted_fraction={summary.actual_distorted_fraction:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
