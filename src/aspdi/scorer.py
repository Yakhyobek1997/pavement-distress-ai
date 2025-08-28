
# Simple ASPDI scoring (demo): combine class weights and bbox sizes to produce a severity index
from typing import List, Dict
import math

CLASS_WEIGHTS = {
    "crack": 1.0,
    "alligator_crack": 1.5,
    "longitudinal_crack": 1.2,
    "transverse_crack": 1.2,
    "pothole": 2.0,
    "patch": 0.8,
    "manhole": 0.0,
    "rutting": 1.6,
    "repaired_area": 0.5,
    "faded_marking": 0.2,
    "damaged_marking": 0.5,
    "bump": 1.0,
    "other": 0.5
}

def bbox_area(b):
    return max(0.0, (b[2]-b[0])*(b[3]-b[1]))

def score(detections: List[Dict], class_names: List[str]):
    s=0.0
    for d in detections:
        cls_id = int(d["cls"]); cls = class_names[cls_id]
        w = CLASS_WEIGHTS.get(cls, 1.0)
        a = bbox_area(d["bbox"])
        conf = float(d["conf"])
        s += w * math.sqrt(a) * conf
    # normalize to 0-100 (arbitrary demo scaling)
    return min(100.0, s / 100.0)
