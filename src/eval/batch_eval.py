
# Batch evaluation: run API on a folder of images and produce a JSON report with ASPDI
import argparse, os, json, glob, requests
from PIL import Image
import io
from src.aspdi.scorer import score as aspdi_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of images")
    ap.add_argument("--api", default="http://localhost:3000/predict")
    ap.add_argument("--names", default="configs/data.yaml")
    ap.add_argument("--out", default="reports/eval_report.json")
    args = ap.parse_args()

    import yaml
    names = yaml.safe_load(open(args.names))["names"]
    if isinstance(names, dict):
        # numeric dict -> list
        names = [names[i] for i in sorted(names.keys())]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = []
    for p in glob.glob(os.path.join(args.images, "*")):
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        buf = io.BytesIO(); img.save(buf, format="PNG"); buf.seek(0)
        r = requests.post(args.api, files={"file": (os.path.basename(p), buf, "image/png")})
        dets = r.json().get("detections", []) if r.ok else []
        aspdi = aspdi_score(dets, names)
        results.append({"image": os.path.basename(p), "detections": dets, "aspdi": aspdi})
        print(p, "ASPDI:", aspdi)

    with open(args.out, "w") as f:
        json.dump({"results": results}, f, indent=2)
    print("Saved", args.out)

if __name__ == "__main__":
    main()
