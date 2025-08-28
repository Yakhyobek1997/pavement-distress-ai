
import io, os, sys, json
from typing import List
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import numpy as np

sys.path.append(os.path.abspath("yolov5"))
from models.common import DetectMultiBackend
from utils.torch_utils import select_device
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes
import torch

from src.models import postprocess

app = FastAPI(title="PaveGuard API", version="1.0.0")

class Detection(BaseModel):
    cls: int
    conf: float
    bbox: List[float]

def load_model(weights="reports/paveguard_yolov5s_se/weights/best.pt", device=""):
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, dnn=False, data="configs/data.yaml", fp16=False)
    model.eval()
    return model, device

_model = None

@app.on_event("startup")
def _startup():
    global _model
    try:
        _model, _ = load_model()
    except Exception as e:
        print("Model not loaded yet:", e)

def infer_pil(img: Image.Image, conf_thres=0.4, iou_thres=0.45, imgsz=640):
    assert _model is not None, "Train model first and place weights under reports/.../best.pt"
    im0 = np.array(img)
    im = letterbox(im0, imgsz, stride=int(_model.stride.max()))[0]
    im = im.transpose((2,0,1))  # HWC->CHW
    im = np.ascontiguousarray(im)
    im = torch.from_numpy(im).to(_model.device).float()/255.0
    if im.ndim == 3: im = im[None]
    pred = _model(im, augment=False, visualize=False)
    pred = non_max_suppression(pred, conf_thres, iou_thres, agnostic=False)
    dets_out = []
    for det in pred:
        if len(det):
            det[:,:4] = scale_boxes(im.shape[2:], det[:,:4], im0.shape[:2]).round()
            for *xyxy, conf, cls in det.tolist():
                dets_out.append({"cls": int(cls), "conf": float(conf),
                                 "bbox": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])]})
    cracks = [d for d in dets_out if d["cls"]==0]
    others = [d for d in dets_out if d["cls"]!=0]
    if cracks:
        cracks = postprocess.merge_collinear_cracks(cracks, iou_thr=0.5, dist_thr=20)
    return others + cracks

@app.post("/predict")
async def predict(file: UploadFile = File(...), conf_thres: float=0.4):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    dets = infer_pil(img, conf_thres=conf_thres)
    return JSONResponse({"detections": dets})
