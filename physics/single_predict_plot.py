#!/usr/bin/env python3
"""
single_predict_plot.py
数学建模风格: 三条拟合曲线 + 新样本标注

用法:
  python single_predict_plot.py --data ~/tea_sampling \
      --r R_xxx.jpg --g G_xxx.jpg --b B_xxx.jpg --output result.png
"""

import os, sys, argparse, re, cv2, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WEIGHTS = {"rg": 0.40, "gv": 0.30, "bg": 0.18, "skew": 0.12}

# ─── helpers (self-contained, no dependency on fermentation_curve_tool.py) ───
def load_labels(csv_path):
    samples = []
    if not os.path.exists(csv_path):
        return samples
    with open(csv_path) as f:
        for line in f.readlines()[1:]:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                try: samples.append((parts[0], float(parts[1]), parts[2] if len(parts) > 2 else ""))
                except: pass
    return samples

def _find(data_dir, fname):
    d = os.path.join(data_dir, fname)
    if os.path.exists(d): return d
    for root, _, files in os.walk(data_dir):
        if fname in files: return os.path.join(root, fname)
    return None

def match_rgb(samples, data_dir):
    groups = {}
    for fname, pct, ts in samples:
        if not fname.startswith("R_"): continue
        suffix = fname[2:]; prefix = suffix.rsplit(".",1)[0]
        rp = _find(data_dir, fname)
        if not rp: continue
        gp = _find(data_dir, "G_"+suffix)
        bp = _find(data_dir, "B_"+suffix)
        if gp and bp: groups[prefix] = {"pct":pct,"ts":ts,"R":rp,"G":gp,"B":bp}
    return list(groups.values())

def compute_features(r_path, g_path, b_path, clip=254):
    imgs = {}
    for ch, path in [("r",r_path),("g",g_path),("b",b_path)]:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: return None
        img[img > clip] = 0
        imgs[ch] = img
    r_m = np.mean(imgs["r"][imgs["r"]>0]) if (imgs["r"]>0).sum()>100 else np.mean(imgs["r"])
    g_m = np.mean(imgs["g"][imgs["g"]>0]) if (imgs["g"]>0).sum()>100 else np.mean(imgs["g"])
    b_m = np.mean(imgs["b"][imgs["b"]>0]) if (imgs["b"]>0).sum()>100 else np.mean(imgs["b"])
    rg = r_m/g_m if g_m>0 else 0
    bg = b_m/g_m if g_m>0 else 0
    rv = imgs["r"][imgs["r"]>0]
    med = np.median(rv) if len(rv)>0 else r_m
    skew = (r_m-med)/max(r_m,1)*100
    return (rg, g_m, bg, skew, r_m, b_m)

def fit_poly(x, y, deg=None):
    x=np.array(x); y=np.array(y)
    deg = deg or min(3, len(x)-1)
    z = np.polyfit(x, y, deg)
    fn = lambda xv: np.polyval(z, xv)
    sigma = np.std(y - fn(x))
    return fn, sigma, z

def predict_single(feats, models):
    rg, gv, bg_val, skew, _, _ = feats
    preds = {}
    for key, val, mkey in [("rg",rg,"rg"),("gv",gv,"gv"),("bg",bg_val,"bg")]:
        fn, sigma, _ = models[mkey]
        cp = fn(val)
        dev = (val-cp)/max(sigma,0.01)
        preds[key] = {"raw":round(val,3),"curve_pred":round(cp,1),
                       "sigma":round(sigma,2),"deviation_sigma":round(dev,2),
                       "weight":WEIGHTS.get(key,0)}
    fusion = sum(preds[k]["curve_pred"]*WEIGHTS[k] for k in ["rg","gv","bg"])
    fusion = np.clip(fusion + np.clip(skew*0.05,-5,5), 0, 100)
    return round(fusion,1), preds, skew

# ─── main ───
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--r", required=True)
    ap.add_argument("--g", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--output", default="./single_result.png")
    args = ap.parse_args()

    # fit all training data
    samples = load_labels(os.path.join(args.data, "labels.csv"))
    matched = match_rgb(samples, args.data)
    results = []
    for g in matched:
        f = compute_features(g["R"], g["G"], g["B"])
        if f: results.append((f, g["pct"], g["ts"]))
    if len(results) < 3:
        print("[ERR] Need >=3 samples"); sys.exit(1)

    xs = np.array([r[1] for r in results])
    fn_rg, sr, _ = fit_poly(xs, [r[0][0] for r in results])
    fn_gv, sg, _ = fit_poly(xs, [r[0][1] for r in results])
    fn_bg, sb, _ = fit_poly(xs, [r[0][2] for r in results])
    models = {"rg":(fn_rg,sr,None),"gv":(fn_gv,sg,None),"bg":(fn_bg,sb,None)}

    # predict new sample
    feats = compute_features(args.r, args.g, args.b)
    if feats is None: print("[ERR] read failed"); sys.exit(1)
    rg, gv, bg_val, skew, r_m, b_m = feats
    fusion, preds, _ = predict_single(feats, models)
    m = re.search(r'p(\d+)', os.path.basename(args.r))
    label = int(m.group(1)) if m else 0

    # ─── plot ───
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    xl = np.linspace(0, 100, 200)
    info = [
        ("R/G Ratio (40%)", fn_rg, sr, rg, "#cc0000"),
        ("G Mean (30%)", fn_gv, sg, gv, "#008800"),
        ("B/G Ratio (18%)", fn_bg, sb, bg_val, "#0044cc"),
    ]
    for idx, (ax, (title, fn, sigma, raw, color)) in enumerate(zip(axes, info)):
        yl = fn(xl)
        ax.plot(xl, yl, color, lw=2, label="fitted")
        ax.fill_between(xl, yl-sigma, yl+sigma, alpha=0.12, color=color)
        ax.scatter(xs, [r[0][idx] for r in results], c="#555", s=12, alpha=0.5, label="training")
        cy = fn(raw)
        ax.scatter([cy], [raw], s=280, c=color, edgecolors="black", lw=2.5, zorder=10, label="THIS SAMPLE")
        ylo, yhi = ax.get_ylim()
        ax.plot([cy, cy], [min(yl), raw], color, lw=1.5, ls="--", alpha=0.5)
        dev = (raw-cy)/max(sigma,0.01)
        ax.annotate("{:.1f}%\nraw {:.3f}\n{:.1f}σ".format(cy, raw, dev),
                    xy=(cy, raw), xytext=(cy+7, raw+(yhi-ylo)*0.07),
                    fontsize=9, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round", facecolor="#111", alpha=0.8))
        ax.set_xlabel("Fermentation %"); ax.set_ylabel(title.split("(")[0])
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="lower right"); ax.grid(True, alpha=0.3)

    fig.suptitle("Prediction: {:.1f}%  |  Label: {}%\nR/G={:.3f}  G={:.1f}  B/G={:.3f}  Skew={:.1f}".format(
        fusion, label, rg, gv, bg_val, skew), fontsize=13, fontweight="bold", color="#ffa500")
    fig.tight_layout(pad=3.5)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print("[OK] Saved {} (prediction={:.1f}%, label={}%)".format(args.output, fusion, label))

if __name__ == "__main__":
    main()
