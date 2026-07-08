#!/usr/bin/env python3
"""predict_physics.py — 板端物理模型推理 + 可视化"""
import os, sys, json, argparse, cv2, numpy as np

def logistic(x, L, k, x0, b):
    return L / (1.0 + np.exp(-k * (x - x0))) + b
def exp_decay(x, A, k, b):
    return A * np.exp(-k * x) + b

def inverse_predict(val, model_type, opt):
    scan = np.linspace(0, 100, 500)
    if model_type == "rg": preds = logistic(scan, *opt)
    elif model_type == "g": preds = exp_decay(scan, *opt)
    else: preds = np.polyval(opt, scan)
    return scan[np.argmin(np.abs(preds - val))]

def extract_features(r_path, g_path, b_path):
    r_img = cv2.imread(r_path)
    g_img = cv2.imread(g_path)
    b_img = cv2.imread(b_path)
    if r_img is None or g_img is None or b_img is None:
        return None
    def ch(img, bgr_idx):
        return img[:,:,bgr_idx] if img.ndim == 3 else img
    r = ch(r_img, 2).astype(np.float64)
    g = ch(g_img, 1).astype(np.float64)
    b = ch(b_img, 0).astype(np.float64)
    rm, gm, bm = r.mean(), g.mean(), b.mean()
    return float(rm/max(gm,1)), float(gm), float(bm/max(gm,1)), float(rm), float(bm)
def predict(model, rg, g, bg):
    if g < 50:
        return -1.0, -1.0, -1.0, -1.0
    p_rg = inverse_predict(rg, "rg", model["rg_params"])
    # Clip G to training range: 156-215.  Beyond this range, G model extrapolates wrong
    g_safe = max(156.0, min(215.0, g))
    p_g  = inverse_predict(g_safe,  "g",  model["g_params"])
    p_bg = inverse_predict(bg, "bg", model["bg_params"])
    wr, wg, wb, bias = model["wr"], model["wg"], model["wb"], model["bias"]
    fusion = p_rg * wr + p_g * wg + p_bg * wb + bias
    fusion = max(0.0, min(100.0, fusion))
    return p_rg, p_g, p_bg, fusion

def plot_result(model, rg, g, bg, r_raw, b_raw, p_rg, p_g, p_bg, fusion, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scan = np.linspace(0, 100, 300)
    curve_rg = logistic(scan, *model["rg_params"])
    curve_g  = exp_decay(scan, *model["g_params"])
    curve_bg = np.polyval(model["bg_params"], scan)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    colors = ["#cc0000", "#008800", "#0044cc"]
    titles = [
        "R/G Ratio (R2={:.3f})".format(model["rg_r2"]),
        "G Channel (R2={:.3f})".format(model["g_r2"]),
        "B/G Ratio (quadratic)",
    ]
    for ax, title, curve, raw_val, pct, clr in zip(axes, titles, [curve_rg,curve_g,curve_bg], [rg,g,bg], [p_rg,p_g,p_bg], colors):
        ax.plot(scan, curve, clr, lw=2, label="fitted")
        if pct >= 0:
            ax.scatter([pct], [raw_val], s=120, c=clr, edgecolors="black", lw=2, zorder=10)
        vmin, vmax = curve.min(), curve.max()
        mrg = max((vmax-vmin)*0.15, 0.01)
        ax.set_ylim(vmin-mrg, vmax+mrg)
        if pct >= 0:
            ax.plot([pct, pct], [vmin, raw_val], clr, lw=1, ls="--", alpha=0.4)
        ax.set_xlabel("Fermentation %"); ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="lower right"); ax.grid(True, alpha=0.3)
    note = "NO TEA" if fusion < 0 else "{:.1f}%".format(fusion)
    fig.text(0.5, 0.01, "Prediction: {}  |  wr={:.3f} wg={:.3f} wb={:.3f}  |  R/G={:.3f} G={:.0f} B/G={:.3f}".format(
        note, model["wr"], model["wg"], model["wb"], rg, g, bg),
        ha="center", fontsize=10, color="#aaa",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#111", alpha=0.6))
    fig.suptitle("Fermentation Prediction: {}".format(note), fontsize=14, fontweight="bold", color="#ffa500")
    fig.tight_layout(pad=4, rect=[0, 0.04, 1, 0.95])
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--r", required=True)
    ap.add_argument("--g", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--output", default="prediction_result.png")
    args = ap.parse_args()
    with open(args.model) as f: m = json.load(f)
    model = {
        "rg_params": [m["rg_logistic"]["L"], m["rg_logistic"]["k"], m["rg_logistic"]["x0"], m["rg_logistic"]["b"]],
        "g_params":  [m["g_exp"]["A"], m["g_exp"]["k"], m["g_exp"]["b"]],
        "bg_params": m["bg_quad"]["coeffs"],
        "rg_r2": m["rg_logistic"]["r2"], "g_r2": m["g_exp"]["r2"],
        "wr": m["fusion"]["wr"], "wg": m["fusion"]["wg"], "wb": m["fusion"]["wb"], "bias": m["fusion"]["bias"],
    }
    feats = extract_features(args.r, args.g, args.b)
    if feats is None: print("ERROR: cannot read images"); sys.exit(1)
    rg, g, bg, r_raw, b_raw = feats
    p_rg, p_g, p_bg, fusion = predict(model, rg, g, bg)
    print("=" * 55)
    print("  Physics Model Prediction")
    print("=" * 55)
    print("  R/G = {:.3f}  G = {:.0f}  B/G = {:.3f}".format(rg, g, bg))
    print("  " + "-" * 40)
    if fusion < 0:
        print("  NO TEA DETECTED (camera blocked or empty tray)")
        print("  FUSED PREDICTION: N/A")
        print("=" * 55)
        return
    print("  R/G ratio  ->  {:.1f}%".format(p_rg))
    print("  G channel  ->  {:.1f}%".format(p_g))
    print("  B/G ratio  ->  {:.1f}%".format(p_bg))
    print("  " + "-" * 40)
    print("  FUSED PREDICTION: {:.1f}%".format(fusion))
    print("=" * 55)
    try:
        plot_result(model, rg, g, bg, r_raw, b_raw, p_rg, p_g, p_bg, fusion, args.output)
        print("\n  Plot saved: {}".format(args.output))
    except Exception as e:
        print("\n  Plot skipped: {}".format(e))

if __name__ == "__main__":
    main()
