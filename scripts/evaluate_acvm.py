#!/usr/bin/env python3
"""Evaluate a YOLO checkpoint on ACVM clean, synthetic, and CAUCAFall tests."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from build_acvm_train_list import severity_token


DEFAULT_SEVERITIES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
DEFAULT_VIEWS = ("pitch", "yaw")


@dataclass(frozen=True)
class EvalRow:
    dataset: str
    view: str
    severity: str
    map50: float
    map50_95: float
    precision: float
    recall: float
    relative_drop_map50: str
    relative_drop_map50_95: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ACVM robustness datasets.")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--distorted-root", type=Path, default=Path("data_distorted_acvm"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--severities", nargs="+", type=float, default=list(DEFAULT_SEVERITIES))
    parser.add_argument("--views", nargs="+", choices=DEFAULT_VIEWS, default=list(DEFAULT_VIEWS))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def write_eval_yaml(path: Path, images_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {Path.cwd().as_posix()}",
        f"train: {images_dir.resolve().as_posix()}",
        f"val: {images_dir.resolve().as_posix()}",
        f"test: {images_dir.resolve().as_posix()}",
        "",
        "nc: 1",
        "names:",
        "  0: Fall-Detected",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def validate_images_dir(images_dir: Path, allow_missing: bool) -> bool:
    if images_dir.exists():
        return True
    if allow_missing:
        print(f"[WARN] missing dataset, skipped: {images_dir}")
        return False
    raise FileNotFoundError(images_dir)


def evaluate_dataset(
    *,
    weights: Path,
    data_yaml: Path,
    project: Path,
    name: str,
    imgsz: int,
    batch: int,
    workers: int,
) -> tuple[float, float, float, float]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        project=str(project),
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    box = results.box
    return float(box.map50), float(box.map), float(box.mp), float(box.mr)


def relative_drop(clean: float, value: float) -> str:
    if clean <= 0:
        return ""
    return f"{((clean - value) / clean):.6f}"


def add_row(
    rows: list[EvalRow],
    *,
    dataset: str,
    view: str,
    severity: str,
    metrics: tuple[float, float, float, float],
    clean_metrics: tuple[float, float] | None,
) -> None:
    map50, map50_95, precision, recall = metrics
    if clean_metrics is None:
        drop50 = drop5095 = ""
    else:
        drop50 = relative_drop(clean_metrics[0], map50)
        drop5095 = relative_drop(clean_metrics[1], map50_95)
    rows.append(
        EvalRow(
            dataset=dataset,
            view=view,
            severity=severity,
            map50=map50,
            map50_95=map50_95,
            precision=precision,
            recall=recall,
            relative_drop_map50=drop50,
            relative_drop_map50_95=drop5095,
        )
    )


def write_results(output_dir: Path, rows: list[EvalRow]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "view",
                "severity",
                "mAP50",
                "mAP50-95",
                "precision",
                "recall",
                "relative_drop_mAP50",
                "relative_drop_mAP50-95",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "dataset": row.dataset,
                    "view": row.view,
                    "severity": row.severity,
                    "mAP50": f"{row.map50:.6f}",
                    "mAP50-95": f"{row.map50_95:.6f}",
                    "precision": f"{row.precision:.6f}",
                    "recall": f"{row.recall:.6f}",
                    "relative_drop_mAP50": row.relative_drop_map50,
                    "relative_drop_mAP50-95": row.relative_drop_map50_95,
                }
            )

    synthetic_rows = [row for row in rows if row.dataset == "roboflow_synthetic"]
    summary = {
        "robust_mAP50": (
            sum(row.map50 for row in synthetic_rows) / len(synthetic_rows)
            if synthetic_rows
            else None
        ),
        "robust_mAP50_95": (
            sum(row.map50_95 for row in synthetic_rows) / len(synthetic_rows)
            if synthetic_rows
            else None
        ),
        "worst_case_mAP50": min((row.map50 for row in synthetic_rows), default=None),
        "worst_case_mAP50_95": min((row.map50_95 for row in synthetic_rows), default=None),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {results_path}")
    print(f"Wrote {output_dir / 'summary.json'}")


def main() -> int:
    args = parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd()))

    weights = args.weights.resolve()
    if not weights.exists():
        raise FileNotFoundError(weights)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (Path("runs") / "eval" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    )
    yaml_dir = output_dir / "data_yamls"
    val_project = output_dir / "val"
    rows: list[EvalRow] = []

    clean_images = args.data_root.resolve() / "test" / "images"
    validate_images_dir(clean_images, args.allow_missing)
    clean_yaml = yaml_dir / "roboflow_clean_test.yaml"
    write_eval_yaml(clean_yaml, clean_images)
    clean_eval = evaluate_dataset(
        weights=weights,
        data_yaml=clean_yaml,
        project=val_project,
        name="roboflow_clean_test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
    )
    clean_pair = (clean_eval[0], clean_eval[1])
    add_row(
        rows,
        dataset="roboflow_clean",
        view="clean",
        severity="0.00",
        metrics=clean_eval,
        clean_metrics=None,
    )

    for view in args.views:
        for severity in args.severities:
            images_dir = (
                args.distorted_root.resolve()
                / f"test_{view}_{severity_token(severity)}"
                / "images"
            )
            if not validate_images_dir(images_dir, args.allow_missing):
                continue
            eval_yaml = yaml_dir / f"test_{view}_{severity_token(severity)}.yaml"
            write_eval_yaml(eval_yaml, images_dir)
            metrics = evaluate_dataset(
                weights=weights,
                data_yaml=eval_yaml,
                project=val_project,
                name=f"roboflow_{view}_{severity_token(severity)}",
                imgsz=args.imgsz,
                batch=args.batch,
                workers=args.workers,
            )
            add_row(
                rows,
                dataset="roboflow_synthetic",
                view=view,
                severity=f"{severity:.2f}",
                metrics=metrics,
                clean_metrics=clean_pair,
            )

    caucafall_sets = [
        ("caucafall_test_c", args.data_root.resolve() / "caucafall_test_c" / "images"),
        ("caucafall_test_d_hard", args.data_root.resolve() / "caucafall_test_d_hard" / "images"),
    ]
    for name, images_dir in caucafall_sets:
        if not validate_images_dir(images_dir, args.allow_missing):
            continue
        eval_yaml = yaml_dir / f"{name}.yaml"
        write_eval_yaml(eval_yaml, images_dir)
        metrics = evaluate_dataset(
            weights=weights,
            data_yaml=eval_yaml,
            project=val_project,
            name=name,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
        )
        add_row(
            rows,
            dataset=name,
            view="real",
            severity="",
            metrics=metrics,
            clean_metrics=None,
        )

    write_results(output_dir, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
