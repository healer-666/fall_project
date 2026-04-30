# Project Overview

## Background

Fall detection in home and surveillance scenarios can degrade when the camera viewpoint differs from typical training images. Low camera placement, oblique camera angles, and corner-mounted views can change the apparent shape and scale of fallen-posture targets.

## Research Question

This project asks whether controlled image-level view distortion can improve the robustness of YOLO-based fall detection under non-standard surveillance viewpoints.

## Method Summary

The project uses controlled 2D perspective transforms to approximate pitch/yaw-like viewpoint distortion. This is a practical image augmentation and evaluation strategy, not a true 3D scene reconstruction method.

The main private experiment compares a clean YOLOv8n baseline with common augmentation, pure distorted training, and mixed clean/distorted training. The public headline result focuses on the 1:1 mixed-training setting because it preserves clean-set performance while improving distorted-view robustness.

## Experiment Design

- E0: YOLOv8n baseline on the clean dataset.
- E1: YOLOv8n with common geometric augmentation.
- E2: Training on view-distorted data only.
- E2': Mixed clean and view-distorted training.
- E3: Evaluation on an extreme-view subset.
- Multi-version sanity check: comparison across several YOLO-family model versions.

Detailed logs, model weights, exact private run directories, full ablation records, and unpublished manuscript materials are not included in this public repository.

## Limitation

The current task formulation is image-level fallen-posture detection. It should not be interpreted as a complete video-level fall-event recognition pipeline.
