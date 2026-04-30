# View-Distortion Mixed Training for Robust Fall Detection in Surveillance Scenarios

面向居家/监控场景的跌倒检测鲁棒性研究。

## Project Overview

This repository contains a lightweight, public-facing framework for studying fall-detection robustness under non-standard surveillance viewpoints, such as low camera placement, oblique views, and corner-mounted cameras.

The project uses YOLO-family object detectors and controlled view-distortion evaluation to study how viewpoint changes affect image-level fallen-posture detection. The main public conclusion is that mixing clean samples with view-distorted samples can improve robustness on pitch/yaw-like surveillance distortions while preserving clean-set performance.

This public repository intentionally contains only project documentation, reproducible baseline scripts, sanitized example configs, and a concise result summary. It does not contain the original dataset, distorted dataset, model weights, full training logs, paper drafts, or complete experiment records.

## Method

The view-distortion pipeline does not generate true 3D camera viewpoints. It applies controlled 2D perspective transforms as an approximation of common surveillance viewpoint distortions.

The main strategy is mixed training with clean samples and view-distorted samples. In the private experiments, a 1:1 clean/distorted mixture produced the best public headline tradeoff. Heavier distorted mixtures can favor extreme-view robustness but may reduce clean-set performance.

![Method overview](figures/method_overview.png)

## Headline Results

| Setting | Clean mAP50 | Pitch mAP50 | Yaw mAP50 | Extreme-view mAP50 |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n baseline | 0.90201 | 0.82292 | 0.79481 | 0.746 |
| 1:1 mixed view-distortion training | 0.90237 | 0.854 | 0.832 | 0.782 |

These numbers are a public summary only. Full experiment logs, detailed ablations, weights, and unpublished paper materials are intentionally not included.

## Environment

The original experiments used:

| Component | Version |
| --- | --- |
| Python | 3.10.20 |
| PyTorch | 2.7.1+cu118 |
| Ultralytics | 8.4.33 |
| GPU | NVIDIA RTX 3060 Laptop GPU |

Install the lightweight public dependencies with either:

```bash
pip install -r requirements.txt
```

or:

```bash
conda env create -f configs/conda_env.yml
conda activate fall-yolov8
```

## Data

The private experiments used the Roboflow Fall Detection Computer Vision Model dataset, raw-images version, with 4,497 images.

Because of dataset licensing, privacy, and repository size concerns, this repository does not include original images, labels, distorted images, or derived dataset subsets. Download the dataset separately and arrange it according to `configs/example_data.yaml`.

Expected local layout:

```text
data/
  train/images/
  train/labels/
  valid/images/
  valid/labels/
  test/images/
  test/labels/
```

## Basic Usage

Baseline training example:

```bash
python scripts/train_baseline.py --config configs/example_train.yaml
```

Evaluation example:

```bash
python scripts/evaluate.py --weights path/to/model_weights --data configs/example_data.yaml
```

Generate a small distorted dataset for robustness testing:

```bash
python scripts/generate_view_distortion.py --input data/test --output data_distorted/test_pitch --mode pitch
```

The existing shell scripts are kept as convenience wrappers for local development, but the Python scripts above are the recommended public entry points.

## Repository Layout

```text
configs/   Public example configs and environment files.
scripts/   Baseline training, evaluation, and generic view-distortion utilities.
docs/      Sanitized project overview and experiment design notes.
results/   Public headline result summary.
figures/   Synthetic method diagrams only; no dataset images.
```

## ACVM Experimental Workflow

ACVM is implemented as an external training orchestration layer. It does not modify the YOLO network or Ultralytics source code.

Local-only ACVM entry points:

- `scripts/generate_viewpoint_distortions.py`: generate multi-severity pitch/yaw datasets.
- `scripts/build_acvm_train_list.py`: build clean/distorted YOLO train lists for a target ratio.
- `scripts/run_acvm.py`: run staged ACVM training and write `acvm_history.csv`.
- `scripts/evaluate_acvm.py`: evaluate clean, synthetic pitch/yaw, and CAUCAFall test sets in one table.

Recommended local ACVM flow:

```powershell
conda run -n fall-yolov8 python scripts/generate_viewpoint_distortions.py --overwrite
conda run -n fall-yolov8 python scripts/run_acvm.py --dry-run --max-stages 1 --sample-limit 64 --run-tag smoke
conda run -n fall-yolov8 python scripts/run_acvm.py --variant acvm --model yolov8n.pt
conda run -n fall-yolov8 python scripts/evaluate_acvm.py --weights runs/acvm/acvm_<run_tag>/train/stage_20/weights/last.pt
```

Generated datasets, run outputs, model weights, and detailed private results stay local and are ignored by Git.

## Current Status

The project is in the paper-drafting and public-cleanup stage. The main conclusion has been established in private experiments. Planned next steps include multi-seed validation, error-case visualization, speed/complexity analysis, and manuscript writing.

## Notes

This project is more accurately described as image-level fallen-posture detection. It is not a strict video-level fall-event recognition system.

A Siamese consistency-training route was explored privately and archived as a failed ablation. It is not the current main method and full details are not included in this public repository.
