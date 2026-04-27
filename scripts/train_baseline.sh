#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

MODE="${1:-all}"
DATA_CFG="data/data.yaml"
IMG_SIZE=640
SMOKE_EPOCHS=10
BASELINE_EPOCHS=100
PROJECT_DIR="runs/train"
PROJECT_DIR_ABS="${PROJECT_ROOT}/runs/train"
LOCAL_MODEL="weights/yolov8n.pt"
MODEL_NAME="yolov8n.pt"
YOLO_CONFIG_DIR="${PROJECT_ROOT}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
SMOKE_RUN_NAME="fall_yolov8n_smoke_${RUN_TAG}"
FULL_RUN_NAME="fall_yolov8n_baseline_${RUN_TAG}"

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

print_common_info() {
  echo "[INFO] project root: ${PROJECT_ROOT}"
  echo "[INFO] mode        : ${MODE}"
  echo "[INFO] model       : ${MODEL_PATH}"
  echo "[INFO] data        : ${DATA_CFG}"
  echo "[INFO] imgsz       : ${IMG_SIZE}"
  echo "[INFO] run tag     : ${RUN_TAG}"
}

run_smoke() {
  print_banner "Step 1/2: 10-epoch smoke test"
  print_common_info
  echo "[INFO] epochs      : ${SMOKE_EPOCHS}"
  echo "[INFO] save dir    : ${PROJECT_DIR_ABS}/${SMOKE_RUN_NAME}"
  python scripts/check_runtime_lock.py

  yolo task=detect mode=train \
    model="${MODEL_PATH}" \
    data="${DATA_CFG}" \
    imgsz="${IMG_SIZE}" \
    epochs="${SMOKE_EPOCHS}" \
    batch=16 \
    workers=4 \
    project="${PROJECT_DIR_ABS}" \
    name="${SMOKE_RUN_NAME}"

  python scripts/append_experiment_log.py \
    --mode smoke \
    --save-dir "${PROJECT_DIR_ABS}/${SMOKE_RUN_NAME}" \
    --data-cfg "${DATA_CFG}" \
    --model "${MODEL_PATH}" \
    --imgsz "${IMG_SIZE}" \
    --epochs "${SMOKE_EPOCHS}" \
    --run-tag "${RUN_TAG}"
}

run_full() {
  print_banner "Step 2/2: formal YOLOv8n baseline training"
  print_common_info
  echo "[INFO] epochs      : ${BASELINE_EPOCHS}"
  echo "[INFO] save dir    : ${PROJECT_DIR_ABS}/${FULL_RUN_NAME}"
  python scripts/check_runtime_lock.py

  yolo task=detect mode=train \
    model="${MODEL_PATH}" \
    data="${DATA_CFG}" \
    imgsz="${IMG_SIZE}" \
    epochs="${BASELINE_EPOCHS}" \
    batch=16 \
    workers=4 \
    project="${PROJECT_DIR_ABS}" \
    name="${FULL_RUN_NAME}"

  python scripts/append_experiment_log.py \
    --mode full \
    --save-dir "${PROJECT_DIR_ABS}/${FULL_RUN_NAME}" \
    --data-cfg "${DATA_CFG}" \
    --model "${MODEL_PATH}" \
    --imgsz "${IMG_SIZE}" \
    --epochs "${BASELINE_EPOCHS}" \
    --run-tag "${RUN_TAG}"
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
