#!/usr/bin/env bash
set -e
WEIGHTS=${1:-reports/paveguard_yolov5s_se/weights/best.pt}
python yolov5/export.py --weights "$WEIGHTS" --include onnx --img 640 --batch 1
