from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a baseline YOLO detector from a YAML config.")
    parser.add_argument("--config", default="configs/example_train.yaml", help="Training config YAML path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    model = YOLO(cfg.get("model", "yolov8n.pt"))
    model.train(
        data=cfg["data"],
        imgsz=int(cfg.get("imgsz", 640)),
        epochs=int(cfg.get("epochs", 100)),
        batch=int(cfg.get("batch", 16)),
        workers=int(cfg.get("workers", 4)),
        project=cfg.get("project", "runs/train"),
        name=cfg.get("name", "fall_yolov8n_baseline"),
    )


if __name__ == "__main__":
    main()
