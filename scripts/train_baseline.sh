#!/usr/bin/env bash

set -euo pipefail

MODE="${1:-all}"
DATA_CFG="data/fall.yaml"
IMG_SIZE=640
SMOKE_EPOCHS=10
BASELINE_EPOCHS=100
PROJECT_DIR="runs/train"
LOCAL_MODEL="weights/yolov8n.pt"
MODEL_NAME="yolov8n.pt"
YOLO_CONFIG_DIR="${PWD}"

export YOLO_CONFIG_DIR

if [[ -f "${LOCAL_MODEL}" ]]; then
  MODEL_PATH="${LOCAL_MODEL}"
else
  MODEL_PATH="${MODEL_NAME}"
fi

print_banner() {
  echo
  echo "============================================================"
  echo "$1"
  echo "============================================================"
}

run_smoke() {
  print_banner "Step 1/2: 10-epoch smoke test"
  echo "[INFO] model      : ${MODEL_PATH}"
  echo "[INFO] data       : ${DATA_CFG}"
  echo "[INFO] imgsz      : ${IMG_SIZE}"
  echo "[INFO] epochs     : ${SMOKE_EPOCHS}"
  echo "[INFO] save dir   : ${PROJECT_DIR}/fall_yolov8n_smoke"

  yolo task=detect mode=train \
    model="${MODEL_PATH}" \
    data="${DATA_CFG}" \
    imgsz="${IMG_SIZE}" \
    epochs="${SMOKE_EPOCHS}" \
    batch=16 \
    workers=4 \
    project="${PROJECT_DIR}" \
    name="fall_yolov8n_smoke"
}

run_full() {
  print_banner "Step 2/2: formal YOLOv8n baseline training"
  echo "[INFO] model      : ${MODEL_PATH}"
  echo "[INFO] data       : ${DATA_CFG}"
  echo "[INFO] imgsz      : ${IMG_SIZE}"
  echo "[INFO] epochs     : ${BASELINE_EPOCHS}"
  echo "[INFO] save dir   : ${PROJECT_DIR}/fall_yolov8n_baseline"

  yolo task=detect mode=train \
    model="${MODEL_PATH}" \
    data="${DATA_CFG}" \
    imgsz="${IMG_SIZE}" \
    epochs="${BASELINE_EPOCHS}" \
    batch=16 \
    workers=4 \
    project="${PROJECT_DIR}" \
    name="fall_yolov8n_baseline"
}

case "${MODE}" in
  smoke)
    run_smoke
    ;;
  full)
    run_full
    ;;
  all)
    run_smoke
    run_full
    ;;
  *)
    echo "[ERROR] Unsupported mode: ${MODE}"
    echo "[INFO] Usage: bash scripts/train_baseline.sh [smoke|full|all]"
    exit 1
    ;;
esac

print_banner "Training script finished"
echo "[INFO] Outputs are saved under ${PROJECT_DIR}/"
