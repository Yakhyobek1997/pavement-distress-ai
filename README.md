# PaveGuard E2E — Pavement Distress Detection System

**PaveGuard** is a **production-grade, end-to-end computer vision system** for **automated pavement distress detection and quantification**.  
It extends **YOLOv5s** with modern deep learning techniques to achieve **real-time, deployable performance** for smart city infrastructure and transportation safety.

---

## Key Features

-  **Comprehensive Detection** — detects cracks, potholes, rutting, patches, manholes, markings, and more (13 classes).  
-  **Model Enhancements**:  
  - *SE Attention (Squeeze-and-Excitation)*  
  - *Focal Loss* for imbalanced classes  
  - *CIoU Loss* for precise bounding-box regression  
  - *K-means++ Anchors* optimized for road damages  
-  **ASPDI Metric** — Automated Surface Pavement Distress Index, quantifies severity for maintenance prioritization.  
-  **Lightweight & Real-Time** — deployable on **Jetson TX2 / TensorRT** edge devices.  
-  **E2E Pipeline** — dataset prep → augmentation → training → evaluation → serving → monitoring.  
-  **Serving & Demo** — FastAPI REST service + Streamlit dashboard.  
-  **Deployment-Ready** — Dockerfile + docker-compose + CI workflow included.  

---

##  Repository Structure




---

##  Quickstart

### 1. Environment Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt


git clone https://github.com/ultralytics/yolov5.git
pip install -r yolov5/requirements.txt
python scripts/add_se.py   # adds SELayer to yolov5/models/common.py


datasets/Mosquitonet/
  images/train, images/val, images/test
  labels/train, labels/val, labels/test



path: "C:/Users/username/path/to/datasets/Mosquitonet"
train: images/train
val: images/val
test: images/test

names:
  0: crack
  1: alligator_crack
  2: longitudinal_crack
  3: transverse_crack
  4: pothole
  5: patch
  6: manhole
  7: rutting
  8: repaired_area
  9: faded_marking
  10: damaged_marking
  11: bump
  12: other


  python yolov5/train.py \
  --img 640 --batch 16 --epochs 300 \
  --data configs/data.yaml \
  --cfg configs/yolov5s_se.yaml \
  --hyp configs/hyp.yaml \
  --weights yolov5s.pt \
  --project reports --name paveguard_yolov5s_se



  python yolov5/export.py --weights reports/paveguard_yolov5s_se/weights/best.pt --include onnx --img 640 --batch 1


python -m uvicorn src.serving.app:app --host 0.0.0.0 --port 3000 --reload
# Swagger: http://localhost:3000/docs



streamlit run ui/streamlit_app.py
# http://localhost:8501



#  Performance

Precision: 95.5%

Recall: 94.3%

mAP@0.5: 95%

Optimal confidence threshold: 0.4

Validated on:

Mosquitonet (7,099 images / 13 classes)

RDD2022 (public benchmark)

CPRI dataset (cross-dataset generalization)