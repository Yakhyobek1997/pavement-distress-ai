
import argparse, os, glob, yaml
import numpy as np

def load_labels(root, img_size=640):
    paths = glob.glob(os.path.join(root, "labels/**/*.*"), recursive=True)
    wh = []
    for p in paths:
        with open(p, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, x, y, w, h = map(float, parts[:5])
                    wh.append([w*img_size, h*img_size])
    return np.array(wh, dtype=np.float32)

def iou(a, b):
    a = np.expand_dims(a, 1)
    b = np.expand_dims(b, 0)
    inter = np.minimum(a, b).prod(2)
    union = (a.prod(2) + b.prod(2) - inter)
    return inter / (union + 1e-9)

def kmeans(wh, k=9, iters=100):
    assert len(wh) >= k, "Not enough boxes for k-means"
    rng = np.random.default_rng(42)
    centroids = wh[rng.choice(len(wh), size=k, replace=False)]
    for _ in range(iters):
        sims = iou(centroids, wh)
        assigns = sims.argmax(0)
        new = []
        for i in range(k):
            pts = wh[assigns==i]
            new.append(np.median(pts, axis=0) if len(pts) else centroids[i])
        new = np.array(new)
        if np.allclose(new, centroids): break
        centroids = new
    return centroids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--out", default="configs/anchors.yaml")
    args = ap.parse_args()

    with open(args.data, "r") as f:
        cfg = yaml.safe_load(f)
    root = cfg["path"]
    wh = load_labels(root, img_size=args.img)
    if len(wh)==0:
        raise SystemExit("No labels found under labels/{train,val}.")
    cents = kmeans(wh, k=args.k)
    cents = cents[cents[:,0].argsort()]
    anchors = cents.reshape(3,3,2).round().astype(int).tolist()
    anchors = [[int(w) for w,h in layer for w,h in layer] for layer in anchors]
    with open(args.out, "w") as f:
        yaml.safe_dump({"anchors": anchors}, f)
    print("Saved anchors to", args.out)

if __name__ == "__main__":
    main()
