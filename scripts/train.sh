#!/usr/bin/env bash
set -e
if [ ! -d "yolov5" ]; then
  echo "Run scripts/setup_yolov5.sh first"; exit 1
fi
python yolov5/train.py \
  --img 640 \
  --batch 16 \
  --epochs 300 \
  --data configs/data.yaml \
  --cfg configs/yolov5s_se.yaml \
  --hyp configs/hyp.yaml \
  --weights yolov5s.pt \
  --project reports \
  --name paveguard_yolov5s_se "$@"
