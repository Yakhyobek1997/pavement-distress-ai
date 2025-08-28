
# Lightweight monitoring: compute class frequency drift and brightness drift between two folders
import argparse, os, cv2, glob, numpy as np, json

def class_freq(dets):
    freq = {}
    for d in dets:
        c=int(d["cls"]); freq[c]=freq.get(c,0)+1
    return freq

def brightness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_json", required=True, help="reference eval_report.json")
    ap.add_argument("--cur_json", required=True, help="current eval_report.json")
    ap.add_argument("--out", default="reports/drift.json")
    args = ap.parse_args()

    ref = json.load(open(args.ref_json))["results"]
    cur = json.load(open(args.cur_json))["results"]

    ref_freq = {}; cur_freq = {}
    for r in ref:
        f = class_freq(r["detections"])
        for k,v in f.items(): ref_freq[k]=ref_freq.get(k,0)+v
    for r in cur:
        f = class_freq(r["detections"])
        for k,v in f.items(): cur_freq[k]=cur_freq.get(k,0)+v

    # chi-square distance
    keys = sorted(set(ref_freq) | set(cur_freq))
    ref_vec = np.array([ref_freq.get(k,0) for k in keys]) + 1e-6
    cur_vec = np.array([cur_freq.get(k,0) for k in keys]) + 1e-6
    drift = float(0.5*np.sum(((ref_vec-cur_vec)**2)/(ref_vec+cur_vec)))

    out = {"class_freq_ref": ref_freq, "class_freq_cur": cur_freq, "chi2_drift": drift}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out,"w"), indent=2)
    print("Saved", args.out, "chi2_drift:", drift)

if __name__ == "__main__":
    main()
