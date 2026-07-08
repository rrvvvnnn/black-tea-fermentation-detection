#!/usr/bin/env python3
"""predict_rknn.py — 传原始[0,255]值, 由RKNN内部做 /255 归一化"""
import sys, argparse, cv2, numpy as np
from rknnlite.api import RKNNLite

def build_tensor(rp, gp, bp, sz=224):
    r = cv2.imread(rp); g = cv2.imread(gp); b = cv2.imread(bp)
    if r is None or g is None or b is None:
        return None
    h, w = r.shape[:2]
    ms = np.zeros((h, w, 3), dtype=np.uint8)
    def ch(img, idx):
        return img[:,:,idx] if img.ndim == 3 else img
    ms[:,:,0] = ch(b, 0)
    ms[:,:,1] = ch(g, 1)
    ms[:,:,2] = ch(r, 2)
    ms = cv2.resize(ms, (sz, sz))
    ms = ms.astype(np.float32)
    ms = ms.transpose(2, 0, 1)
    return ms[np.newaxis, ...]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--r", required=True)
    ap.add_argument("--g", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args()

    inp = build_tensor(a.r, a.g, a.b)
    if inp is None:
        print("[ERR] Cannot read images"); sys.exit(1)

    rk = RKNNLite()
    if rk.load_rknn(a.model) != 0:
        print("[ERR] load_rknn failed"); sys.exit(1)

    ok = 0
    for mask in [0, 3, None]:
        try:
            ret = rk.init_runtime(core_mask=mask) if mask is not None else rk.init_runtime()
        except TypeError:
            ret = rk.init_runtime()
        if ret == 0:
            ok = 1; break
    if not ok:
        print("[ERR] init_runtime failed"); sys.exit(1)

    out = rk.inference(inputs=[inp])
    pct = float(out[0][0][0] * 100.0)

    if pct < 20: s = "FRESH"
    elif pct < 40: s = "LIGHT"
    elif pct < 70: s = "MEDIUM"
    elif pct < 90: s = "HEAVY"
    else: s = "FULLY fermented"

    print("=" * 50)
    print("  RKNN PREDICTION (NPU)")
    print("=" * 50)
    print("  Fermentation:  {:.1f}%".format(pct))
    print("  Status:  {}".format(s))
    print("=" * 50)
    rk.release()
