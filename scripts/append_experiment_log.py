from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import yaml


def format_decimal(value: str) -> str:
    try:
        return f"{float(value):.5f}"
    except Exception:
        return value


def ensure_header(log_path: Path) -> None:
    if not log_path.exists():
        log_path.write_text("# 试验记录\n\n", encoding="utf-8")


def build_entry(
    *,
    mode: str,
    save_dir: Path,
    data_cfg: str,
    model: str,
    imgsz: int,
    epochs: int,
    run_tag: str,
    title: str | None,
    experiment_id: str | None,
    notes: str | None,
) -> str:
    args_path = save_dir / "args.yaml"
    results_path = save_dir / "results.csv"
    weights_dir = save_dir / "weights"

    args_data = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    with results_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    last = rows[-1]

    entry_title = title or ("Smoke Test" if mode == "smoke" else "Full Train")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"## {now} {entry_title}",
        "",
        "| 项目 | 内容 |",
        "| --- | --- |",
        *([f"| 实验编号 | `{experiment_id}` |"] if experiment_id else []),
        f"| 运行标记 | `{run_tag}` |",
        f"| 运行类型 | `{mode}` |",
        f"| 模型 | `{model}` |",
        f"| 数据配置 | `{data_cfg}` |",
        f"| 输入尺寸 | `{imgsz}` |",
        f"| 训练轮数 | `{epochs}` |",
        f"| 输出目录 | `{save_dir.as_posix()}` |",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| Precision | `{format_decimal(last['metrics/precision(B)'])}` |",
        f"| Recall | `{format_decimal(last['metrics/recall(B)'])}` |",
        f"| mAP50 | `{format_decimal(last['metrics/mAP50(B)'])}` |",
        f"| mAP50-95 | `{format_decimal(last['metrics/mAP50-95(B)'])}` |",
        f"| train box loss | `{format_decimal(last['train/box_loss'])}` |",
        f"| val box loss | `{format_decimal(last['val/box_loss'])}` |",
        "",
        "| 关键文件 | 路径 |",
        "| --- | --- |",
        f"| 参数文件 | `{args_path.as_posix()}` |",
        f"| 指标表 | `{results_path.as_posix()}` |",
        f"| 最优权重 | `{(weights_dir / 'best.pt').as_posix()}` |",
        f"| 最终权重 | `{(weights_dir / 'last.pt').as_posix()}` |",
        f"| 保存目录 | `{args_data.get('save_dir', save_dir.as_posix())}` |",
        "",
        "| 结果说明 | 内容 |",
        "| --- | --- |",
        "| 训练状态 | 本次训练已成功完成，指标已自动记录。 |",
        f"| 说明 | {notes or '如果后续多次运行，本文档会按时间顺序持续追加。'} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--data-cfg", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--imgsz", required=True, type=int)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--log-file", default="试验记录.md")
    parser.add_argument("--title")
    parser.add_argument("--experiment-id")
    parser.add_argument("--notes")
    args = parser.parse_args()

    log_path = Path(args.log_file)
    save_dir = Path(args.save_dir)

    ensure_header(log_path)
    entry = build_entry(
        mode=args.mode,
        save_dir=save_dir,
        data_cfg=args.data_cfg,
        model=args.model,
        imgsz=args.imgsz,
        epochs=args.epochs,
        run_tag=args.run_tag,
        title=args.title,
        experiment_id=args.experiment_id,
        notes=args.notes,
    )
    with log_path.open("a", encoding="utf-8") as f:
        f.write(entry)


if __name__ == "__main__":
    main()
