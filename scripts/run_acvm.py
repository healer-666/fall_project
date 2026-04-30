#!/usr/bin/env python3
"""Run staged ACVM training without modifying Ultralytics internals."""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from build_acvm_train_list import build_train_list, severity_token


ALL_SEVERITIES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
EARLY_SEVERITIES = (0.05, 0.10)
MID_SEVERITIES = (0.05, 0.10, 0.15, 0.20)
HISTORY_COLUMNS = [
    "stage",
    "epoch_range",
    "variant",
    "severity_set",
    "r_t",
    "train_count",
    "clean_mAP",
    "pitch_mAP",
    "yaw_mAP",
    "G_t",
    "D_t",
    "next_r",
    "weights",
    "stage_data_yaml",
    "train_list",
]


@dataclass(frozen=True)
class StagePlan:
    ratio: float
    severities: tuple[float, ...]


@dataclass(frozen=True)
class EvalMetrics:
    map50: float
    map50_95: float
    precision: float
    recall: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ACVM staged YOLO training.")
    parser.add_argument(
        "--variant",
        choices=("acvm", "severity", "adaptive", "fixed"),
        default="acvm",
        help="Training variant for ablations.",
    )
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--distorted-root", type=Path, default=Path("data_distorted_acvm"))
    parser.add_argument("--output-root", type=Path, default=Path("runs") / "acvm")
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage-epochs", type=int, default=5)
    parser.add_argument("--total-epochs", type=int, default=100)
    parser.add_argument("--max-stages", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260430)
    parser.add_argument("--fixed-ratio", type=float, default=0.50)
    parser.add_argument("--initial-adaptive-ratio", type=float, default=0.40)
    parser.add_argument("--r-min", type=float, default=0.15)
    parser.add_argument("--r-max", type=float, default=0.60)
    parser.add_argument("--alpha", type=float, default=0.50)
    parser.add_argument("--beta", type=float, default=0.75)
    parser.add_argument(
        "--clean-baseline-map",
        type=float,
        default=None,
        help="Baseline clean validation mAP50-95. If omitted, first clean val mAP is used.",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Optional clean image cap for smoke/dry runs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate stage lists/configs/history without training or validation.",
    )
    return parser.parse_args()


def stage_plan(
    variant: str,
    stage: int,
    adaptive_ratio: float,
    fixed_ratio: float,
) -> StagePlan:
    if variant == "fixed":
        return StagePlan(ratio=fixed_ratio, severities=ALL_SEVERITIES)
    if variant == "adaptive":
        return StagePlan(ratio=adaptive_ratio, severities=ALL_SEVERITIES)
    if variant == "severity":
        return StagePlan(ratio=fixed_ratio, severities=curriculum_severities(stage))

    if stage <= 4:
        return StagePlan(ratio=0.15, severities=EARLY_SEVERITIES)
    if stage <= 10:
        ratio = 0.25 + (stage - 5) * (0.15 / 5)
        return StagePlan(ratio=ratio, severities=MID_SEVERITIES)
    return StagePlan(ratio=adaptive_ratio, severities=ALL_SEVERITIES)


def curriculum_severities(stage: int) -> tuple[float, ...]:
    if stage <= 4:
        return EARLY_SEVERITIES
    if stage <= 10:
        return MID_SEVERITIES
    return ALL_SEVERITIES


def is_adaptive_stage(variant: str, stage: int) -> bool:
    if variant == "adaptive":
        return True
    return variant == "acvm" and stage >= 11


def clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def write_yolo_yaml(path: Path, *, train: Path, val: Path, test: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {Path.cwd().as_posix()}",
        f"train: {train.resolve().as_posix()}",
        f"val: {val.resolve().as_posix()}",
    ]
    if test is not None:
        lines.append(f"test: {test.resolve().as_posix()}")
    lines.extend(["", "nc: 1", "names:", "  0: Fall-Detected", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_eval_yaml(path: Path, images_dir: Path) -> None:
    write_yolo_yaml(path, train=images_dir, val=images_dir, test=images_dir)


def validate_dataset_dir(images_dir: Path) -> None:
    if not images_dir.exists():
        raise FileNotFoundError(
            f"{images_dir} does not exist. Generate distortions with "
            "scripts/generate_viewpoint_distortions.py first."
        )


def evaluate_model(model_path: Path, data_yaml: Path, output_dir: Path, name: str, args: argparse.Namespace) -> EvalMetrics:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    results = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=str(output_dir),
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    box = results.box
    return EvalMetrics(
        map50=float(box.map50),
        map50_95=float(box.map),
        precision=float(box.mp),
        recall=float(box.mr),
    )


def train_stage(model_path: Path, stage_yaml: Path, train_output_dir: Path, stage_name: str, args: argparse.Namespace) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    model.train(
        data=str(stage_yaml),
        imgsz=args.imgsz,
        epochs=args.stage_epochs,
        batch=args.batch,
        workers=args.workers,
        project=str(train_output_dir),
        name=stage_name,
        exist_ok=True,
    )
    save_dir = Path(model.trainer.save_dir)
    last_weight = save_dir / "weights" / "last.pt"
    if not last_weight.exists():
        raise FileNotFoundError(last_weight)
    return last_weight


def format_severities(severities: tuple[float, ...]) -> str:
    return ",".join(f"{value:.2f}" for value in severities)


def append_history(history_path: Path, row: dict[str, object]) -> None:
    exists = history_path.exists()
    with history_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in HISTORY_COLUMNS})


def main() -> int:
    args = parse_args()
    project_root = Path.cwd()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root))

    if args.stage_epochs <= 0 or args.total_epochs <= 0:
        raise ValueError("epoch counts must be positive")
    stage_count = (args.total_epochs + args.stage_epochs - 1) // args.stage_epochs
    if args.max_stages is not None:
        stage_count = min(stage_count, args.max_stages)

    run_tag = args.run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_root.resolve() / f"{args.variant}_{run_tag}"
    list_dir = run_dir / "lists"
    yaml_dir = run_dir / "data_yamls"
    eval_yaml_dir = run_dir / "eval_yamls"
    train_output_dir = run_dir / "train"
    val_output_dir = run_dir / "val"
    history_path = run_dir / "acvm_history.csv"
    run_dir.mkdir(parents=True, exist_ok=True)

    data_root = args.data_root.resolve()
    distorted_root = args.distorted_root.resolve()
    model_path = Path(args.model).resolve() if Path(args.model).exists() else Path(args.model)
    current_model = model_path
    adaptive_ratio = args.initial_adaptive_ratio
    clean_baseline_map = args.clean_baseline_map

    clean_val_images = data_root / "valid" / "images"
    clean_test_images = data_root / "test" / "images"
    validate_dataset_dir(clean_val_images)

    for stage in range(1, stage_count + 1):
        plan = stage_plan(args.variant, stage, adaptive_ratio, args.fixed_ratio)
        epoch_start = (stage - 1) * args.stage_epochs + 1
        epoch_end = min(stage * args.stage_epochs, args.total_epochs)
        stage_name = f"stage_{stage:02d}"

        train_list = list_dir / f"{stage_name}_train.txt"
        metadata_path = list_dir / f"{stage_name}_summary.json"
        summary = build_train_list(
            data_root=data_root,
            distorted_root=distorted_root,
            split="train",
            output=train_list,
            distorted_fraction=plan.ratio,
            views=["pitch", "yaw"],
            severities=list(plan.severities),
            seed=args.seed + stage,
            sample_limit=args.sample_limit,
            metadata=metadata_path,
        )

        stage_yaml = yaml_dir / f"{stage_name}.yaml"
        write_yolo_yaml(
            stage_yaml,
            train=train_list,
            val=clean_val_images,
            test=clean_test_images if clean_test_images.exists() else None,
        )

        clean_map = pitch_map = yaw_map = g_t = d_t = None
        weights_after_stage = current_model

        if args.dry_run:
            next_ratio = stage_plan(
                args.variant,
                min(stage + 1, stage_count),
                adaptive_ratio,
                args.fixed_ratio,
            ).ratio
        else:
            weights_after_stage = train_stage(
                current_model,
                stage_yaml,
                train_output_dir,
                stage_name,
                args,
            )
            current_model = weights_after_stage

            clean_yaml = eval_yaml_dir / "valid_clean.yaml"
            write_eval_yaml(clean_yaml, clean_val_images)
            clean_metrics = evaluate_model(
                current_model,
                clean_yaml,
                val_output_dir,
                f"{stage_name}_clean",
                args,
            )

            current_severity = max(plan.severities)
            pitch_images = distorted_root / f"valid_pitch_{severity_token(current_severity)}" / "images"
            yaw_images = distorted_root / f"valid_yaw_{severity_token(current_severity)}" / "images"
            validate_dataset_dir(pitch_images)
            validate_dataset_dir(yaw_images)
            pitch_yaml = eval_yaml_dir / f"valid_pitch_{severity_token(current_severity)}.yaml"
            yaw_yaml = eval_yaml_dir / f"valid_yaw_{severity_token(current_severity)}.yaml"
            write_eval_yaml(pitch_yaml, pitch_images)
            write_eval_yaml(yaw_yaml, yaw_images)
            pitch_metrics = evaluate_model(
                current_model,
                pitch_yaml,
                val_output_dir,
                f"{stage_name}_pitch_{severity_token(current_severity)}",
                args,
            )
            yaw_metrics = evaluate_model(
                current_model,
                yaw_yaml,
                val_output_dir,
                f"{stage_name}_yaw_{severity_token(current_severity)}",
                args,
            )

            clean_map = clean_metrics.map50_95
            pitch_map = pitch_metrics.map50_95
            yaw_map = yaw_metrics.map50_95

            if clean_baseline_map is None:
                clean_baseline_map = clean_map

            if is_adaptive_stage(args.variant, stage):
                g_t = clean_map - ((pitch_map + yaw_map) / 2)
                d_t = max(0.0, clean_baseline_map - clean_map)
                next_ratio = clip(
                    plan.ratio + args.alpha * g_t - args.beta * d_t,
                    args.r_min,
                    args.r_max,
                )
                adaptive_ratio = next_ratio
            else:
                next_ratio = stage_plan(
                    args.variant,
                    min(stage + 1, stage_count),
                    adaptive_ratio,
                    args.fixed_ratio,
                ).ratio

        append_history(
            history_path,
            {
                "stage": stage,
                "epoch_range": f"{epoch_start}-{epoch_end}",
                "variant": args.variant,
                "severity_set": format_severities(plan.severities),
                "r_t": f"{plan.ratio:.6f}",
                "train_count": summary.total_count,
                "clean_mAP": "" if clean_map is None else f"{clean_map:.6f}",
                "pitch_mAP": "" if pitch_map is None else f"{pitch_map:.6f}",
                "yaw_mAP": "" if yaw_map is None else f"{yaw_map:.6f}",
                "G_t": "" if g_t is None else f"{g_t:.6f}",
                "D_t": "" if d_t is None else f"{d_t:.6f}",
                "next_r": f"{next_ratio:.6f}",
                "weights": str(weights_after_stage),
                "stage_data_yaml": str(stage_yaml),
                "train_list": str(train_list),
            },
        )
        print(
            f"{stage_name}: epochs={epoch_start}-{epoch_end}, "
            f"r={plan.ratio:.3f}, severities={format_severities(plan.severities)}, "
            f"train={summary.total_count}, next_r={next_ratio:.3f}"
        )

    print(f"ACVM run metadata written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
