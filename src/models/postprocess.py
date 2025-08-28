
import numpy as np

def iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    a = (box1[2]-box1[0])*(box1[3]-box1[1])
    b = (box2[2]-box2[0])*(box2[3]-box2[1])
    union = a+b-inter + 1e-9
    return inter/union

def merge_collinear_cracks(dets, iou_thr=0.5, dist_thr=20):
    used = [False]*len(dets)
    merged = []
    for i,a in enumerate(dets):
        if used[i]: continue
        group = [i]
        for j,b in enumerate(dets):
            if i==j or used[j]: continue
            if a['cls']!=b['cls']: continue
            if iou(a['bbox'], b['bbox'])>iou_thr:
                group.append(j); used[j]=True; continue
            ax=(a['bbox'][0]+a['bbox'][2])/2; ay=(a['bbox'][1]+a['bbox'][3])/2
            bx=(b['bbox'][0]+b['bbox'][2])/2; by=(b['bbox'][1]+b['bbox'][3])/2
            if np.hypot(ax-bx, ay-by) < dist_thr:
                group.append(j); used[j]=True
        used[i]=True
        xs=[]; ys=[]; confs=[]
        for g in group:
            x1,y1,x2,y2 = dets[g]['bbox']
            xs += [x1,x2]; ys += [y1,y2]; confs.append(dets[g]['conf'])
        merged.append({"bbox":[min(xs),min(ys),max(xs),max(ys)],
                       "conf": float(np.mean(confs)),
                       "cls": dets[i]['cls']})
    return merged
