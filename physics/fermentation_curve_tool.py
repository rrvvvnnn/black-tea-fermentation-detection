#!/usr/bin/env python3
"""
fermentation_curve_tool.py — PC端发酵度拟合 & 分析工具

功能:
  1. 读取 tea_sampling/ 里所有 R/G/B 照片 + labels.csv
  2. 算三个指标: R/G比, G绝对值, B/G比
  3. 用 logistic + 指数饱和 + 经验曲线拟合三条时间-指标曲线
  4. 对每张照片输出:
     - 三指标的原始值
     - 各自落在拟合曲线上的位置(偏离多少σ)
     - 融合权重及加权预测百分比
     - 终端 ASCII 曲线 + PNG 图表

用法:
  python fermentation_curve_tool.py --data ~/tea_sampling --output ./ferm_result
"""

import os, sys, json, glob, argparse
import numpy as np
import cv2

# 如果没有 matplotlib, 只输出文本
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ============================================================
# 1. 数据加载
# ============================================================
def load_labels(csv_path):
    """
    读取 labels.csv → [(filename, percent, timestamp), ...]
    filename: R_20260708_143021_p65.jpg
    """
    samples = []
    if not os.path.exists(csv_path):
        print("[WARN] labels.csv not found at {}".format(csv_path))
        return samples

    with open(csv_path, "r") as f:
        header = f.readline().strip()
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                fname = parts[0]
                try:
                    pct = float(parts[1])
                except ValueError:
                    continue
                ts = parts[2] if len(parts) >= 3 else ""
                samples.append((fname, pct, ts))
    return samples


def _find_file(data_dir, fname):
    """在 data_dir 及其子目录中查找文件"""
    direct = os.path.join(data_dir, fname)
    if os.path.exists(direct):
        return direct
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f == fname:
                return os.path.join(root, f)
    return None


def match_rgb(samples, data_dir):
    """
    把 R / G / B 三张照片配成一组。
    CSV 里只需要有 R 的条目，G/B 自动从文件系统中搜索。
    """
    groups = {}
    for fname, pct, ts in samples:
        if "_" not in fname or not fname.startswith("R_"):
            continue
        # R_20260708_143021_p65.jpg → suffix = 20260708_143021_p65.jpg
        suffix = fname[2:]  # 去 "R_"
        prefix = suffix.rsplit(".", 1)[0]  # 无后缀: 20260708_143021_p65

        r_path = _find_file(data_dir, fname)
        if r_path is None:
            continue

        g_fname = "G_" + suffix
        b_fname = "B_" + suffix
        g_path = _find_file(data_dir, g_fname)
        b_path = _find_file(data_dir, b_fname)

        if g_path and b_path:
            groups[prefix] = {
                "pct": pct, "ts": ts,
                "R": r_path, "G": g_path, "B": b_path,
            }
        else:
            print(f"  [WARN] missing G/B for {fname}")

    matched = list(groups.values())
    return matched


# ============================================================
# 2. 特征计算
# ============================================================
def compute_features(r_path, g_path, b_path, clip_high=254):
    """
    从三张照片中提取三个指标。
    返回: (rg_ratio, g_mean, bg_ratio, r_hist_skew, r_mean, b_mean)
    """
    r_img = cv2.imread(r_path, cv2.IMREAD_GRAYSCALE)
    g_img = cv2.imread(g_path, cv2.IMREAD_GRAYSCALE)
    b_img = cv2.imread(b_path, cv2.IMREAD_GRAYSCALE)
    if r_img is None or g_img is None or b_img is None:
        return None

    # 去高光 (clip_high)
    for img in [r_img, g_img, b_img]:
        img[img > clip_high] = 0

    # 均值
    r_mask = r_img > 0
    g_mask = g_img > 0
    b_mask = b_img > 0

    r_m = np.mean(r_img[r_mask]) if r_mask.sum() > 100 else np.mean(r_img)
    g_m = np.mean(g_img[g_mask]) if g_mask.sum() > 100 else np.mean(g_img)
    b_m = np.mean(b_img[b_mask]) if b_mask.sum() > 100 else np.mean(b_img)

    # 三个核心指标
    rg = r_m / g_m if g_m > 0 else 0
    gv = g_m
    bg = b_m / g_m if g_m > 0 else 0

    # R 直方图偏析度 (右偏 = 正, 左偏 = 负)
    r_valid = r_img[r_mask]
    median_r = np.median(r_valid)
    mean_r = r_m
    skew = (mean_r - median_r) / max(r_m, 1.0) * 100  # 正值：右边有长尾（多亮像素）

    return (rg, gv, bg, skew, r_m, b_m)


def compute_all_features(matched_groups):
    """遍历所有配对组, 返回 [(features, pct, ts), ...]"""
    results = []
    for g in matched_groups:
        feats = compute_features(g["R"], g["G"], g["B"])
        if feats is None:
            continue
        results.append((feats, g["pct"], g["ts"]))
    return results


# ============================================================
# 3. 曲线拟合
# ============================================================
def fit_logistic(x, y):
    """多项式拟合 (降级替代 scipy logistic)"""
    x = np.array(x); y = np.array(y)
    deg = min(3, len(x) - 1)
    z = np.polyfit(x, y, deg)
    fn = lambda xv: np.polyval(z, xv)
    sigma = np.std(y - fn(x))
    return fn, sigma, z   # (callable, std, coeffs)


def fit_exp_sat(x, y):
    """多项式拟合"""
    x = np.array(x); y = np.array(y)
    deg = min(3, len(x) - 1)
    z = np.polyfit(x, y, deg)
    fn = lambda xv: np.polyval(z, xv)
    sigma = np.std(y - fn(x))
    return fn, sigma, z


def fit_quadratic(x, y):
    """二次多项式"""
    x = np.array(x); y = np.array(y)
    deg = min(2, len(x) - 1)
    z = np.polyfit(x, y, deg)
    fn = lambda xv: np.polyval(z, xv)
    sigma = np.std(y - fn(x))
    return fn, sigma, z


# ============================================================
# 4. 预测 & 报告
# ============================================================
WEIGHTS = {"rg": 0.40, "gv": 0.30, "bg": 0.18, "skew": 0.12}


def predict_single(feats, models):
    """
    feats = (rg, gv, bg, skew, r_m, b_m)
    models = { "rg": (fn, σ), "gv": (fn, σ), "bg": (fn, σ) }
    返回:
      (fusion_pct, preds_dict)
        preds_dict = {
          "rg": {"raw": val, "curve": pred, "sigma": σ, "weight": w}
          ...
        }
    """
    rg, gv, bg_val, skew, _, _ = feats
    preds = {}

    for key, val in [("rg", rg), ("gv", gv), ("bg", bg_val)]:
        fn, sigma, _popt = models[key]
        curve_pred = fn(val)
        deviation = (val - curve_pred) / max(sigma, 0.01)
        preds[key] = {
            "raw": round(val, 3),
            "curve_pred": round(curve_pred, 1),
            "sigma": round(sigma, 2),
            "deviation_sigma": round(deviation, 2),
            "weight": WEIGHTS.get(key, 0),
        }

    # 加权融合
    fusion = 0
    total_w = 0
    for key in ["rg", "gv", "bg"]:
        w = WEIGHTS[key]
        fusion += preds[key]["curve_pred"] * w
        total_w += w
    fusion /= total_w

    # 偏析度微调 (±5% 以内)
    skew_adj = np.clip(skew * 0.05, -5, 5)
    fusion = np.clip(fusion + skew_adj, 0, 100)

    return round(fusion, 1), preds, skew


def analyze_all(results, models):
    """对所有样本输出详细报告"""
    lines = []
    header = "{:<45} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8}".format(
        "Timestamp", "Label%", "R/G", "G", "B/G", "Fusion%", "Δ")
    lines.append(header)
    lines.append("-" * 100)

    for feats, label, ts in results:
        fusion, preds, skew = predict_single(feats, models)
        rg, gv, bg_val, _, _, _ = feats
        delta = fusion - label
        lines.append("{:<45} {:>6.0f}% {:>8.3f} {:>8.1f} {:>8.3f} {:>8.1f}% {:>+8.1f}".format(
            ts[:45], label, rg, gv, bg_val, fusion, delta))

    return "\n".join(lines)


# ============================================================
# 5. 图表输出
# ============================================================
def plot_curves(results, models, output_dir):
    if not HAS_MPL:
        print("[WARN] matplotlib not installed, skipping PNG output")
        return

    xs = [r[1] for r in results]  # labels
    rg_vals = [r[0][0] for r in results]
    gv_vals = [r[0][1] for r in results]
    bg_vals = [r[0][2] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- R/G 曲线 ---
    ax = axes[0][0]
    ax.scatter(xs, rg_vals, c="#ff4444", s=30, alpha=0.7, edgecolors="k")
    ax.set_xlabel("Fermentation %")
    ax.set_ylabel("R/G Ratio")
    ax.set_title("R/G Ratio vs Fermentation (weight=40%)")
    ax.grid(True, alpha=0.3)

    # 拟合线
    fn, sigma, popt = models["rg"]
    x_line = np.linspace(0, 100, 200)
    y_line = fn(x_line)
    ax.plot(x_line, y_line, "#cc0000", linewidth=2, label="logistic fit")
    ax.fill_between(x_line, y_line-sigma, y_line+sigma, alpha=0.15, color="red")
    ax.legend(fontsize=8)

    # --- G 绝对值曲线 ---
    ax = axes[0][1]
    ax.scatter(xs, gv_vals, c="#44bb44", s=30, alpha=0.7, edgecolors="k")
    ax.set_xlabel("Fermentation %")
    ax.set_ylabel("G Mean (0-255)")
    ax.set_title("G Channel vs Fermentation (weight=30%)")
    ax.grid(True, alpha=0.3)

    fn_g, sigma_g, popt_g = models["gv"]
    y_line_g = fn_g(x_line)
    ax.plot(x_line, y_line_g, "#008800", linewidth=2, label="exp-sat fit")
    ax.fill_between(x_line, [max(0, y-sigma_g) for y in y_line_g],
                    y_line_g+sigma_g, alpha=0.15, color="green")
    ax.legend(fontsize=8)

    # --- B/G 曲线 ---
    ax = axes[1][0]
    ax.scatter(xs, bg_vals, c="#4488ff", s=30, alpha=0.7, edgecolors="k")
    ax.set_xlabel("Fermentation %")
    ax.set_ylabel("B/G Ratio")
    ax.set_title("B/G Ratio vs Fermentation (weight=18%)")
    ax.grid(True, alpha=0.3)

    fn_bg, sigma_bg, popt_bg = models["bg"]
    y_line_bg = fn_bg(x_line)
    ax.plot(x_line, y_line_bg, "#0044cc", linewidth=2, label="quadratic fit")
    ax.fill_between(x_line, [max(0, y-sigma_bg) for y in y_line_bg],
                    y_line_bg+sigma_bg, alpha=0.15, color="blue")
    ax.legend(fontsize=8)

    # --- 融合预测 vs 真实 ---
    ax = axes[1][1]
    predicted = []
    true_labels = []
    for feats, label, _ in results:
        fusion, _, _ = predict_single(feats, models)
        predicted.append(fusion)
        true_labels.append(label)
    ax.scatter(true_labels, predicted, c="#ffa500", s=30, alpha=0.7, edgecolors="k")
    ax.plot([0, 100], [0, 100], "--", c="#555", linewidth=1)
    ax.set_xlabel("True Fermentation %")
    ax.set_ylabel("Predicted Fermentation %")
    ax.set_title("Predicted vs True (fusion of 3 indicators)")
    ax.grid(True, alpha=0.3)

    # R²
    if len(predicted) > 2:
        corr = np.corrcoef(true_labels, predicted)[0, 1]
        rmse = np.sqrt(np.mean((np.array(predicted) - np.array(true_labels))**2))
        ax.text(0.05, 0.95, "R = {:.3f}\nRMSE = {:.1f}%".format(corr, rmse),
                transform=ax.transAxes, fontsize=9, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="#111", alpha=0.8))

    fig.tight_layout(pad=2)
    fig.savefig(os.path.join(output_dir, "fermentation_curves.png"), dpi=150)
    print("[OK] Saved fermentation_curves.png")


# ============================================================
# 6. 终端 ASCII 摘要
# ============================================================
def terminal_ascii_curves(results, models):
    """打印终端 ASCII 曲线 (60 列宽)"""
    W = 55
    xs = [r[1] for r in results]
    rg_vals = [r[0][0] for r in results]
    gv_vals = [r[0][1] for r in results]
    bg_vals = [r[0][2] for r in results]

    for title, vals, color, fn_key in [
        ("R/G Ratio vs Fermentation %", rg_vals, "R", "rg"),
        ("G Mean vs Fermentation %", gv_vals, "G", "gv"),
        ("B/G Ratio vs Fermentation %", bg_vals, "B", "bg"),
    ]:
        y_min = min(vals) - 0.05
        y_max = max(vals) + 0.05
        spread = max(y_max - y_min, 0.01)

        print("\n  " + title)
        print("  " + "-" * W)

        for row in range(15, -1, -1):
            y = y_min + spread * row / 15
            line = "  {:5.2f} |".format(y)
            for col in range(W):
                x_frac = col / W
                # 拟合曲线 y
                fn, _, _ = models[fn_key]
                curve_y = fn(x_frac * 100)
                # 数据点
                pt_hit = False
                for xv, yv in zip(xs, vals):
                    col_pos = int(xv / 100 * W)
                    y_pos = int((yv - y_min) / spread * 15)
                    if col_pos == col and abs(y_pos - row) <= 1:
                        pt_hit = True
                        break
                if pt_hit:
                    line += "o" if color == "R" else "o" if color == "G" else "o"
                elif abs(y - curve_y) < spread / 30:
                    line += "*"
                else:
                    line += " "
            print(line)

        print("  " + " " * 7 + "0%" + " " * (W//2-2) + "50%" + " " * (W//2-2) + "100%")

    # 底部融合统计
    predicted = []
    true_labels = []
    for feats, label, _ in results:
        fusion, _, _ = predict_single(feats, models)
        predicted.append(fusion)
        true_labels.append(label)
    corr = np.corrcoef(true_labels, predicted)[0, 1]
    rmse = np.sqrt(np.mean((np.array(predicted) - np.array(true_labels))**2))
    print("\n  Prediction Summary:  R = {:.3f}  |  RMSE = {:.1f}%  |  {} samples".format(
        corr, rmse, len(results)))


# ============================================================
# 7. 单样本详细输出
# ============================================================
        # plot was here
def single_sample_detail(feats, label, models):
    """
    打印单样本的完整指标和偏离度。
    格式：终端表格 + 每个指标落在拟合曲线上的位置
    """
    fusion, preds, skew = predict_single(feats, models)
    rg, gv, bg_val, _, _, _ = feats

    print("")
    print("=" * 70)
    print("  SINGLE SAMPLE ANALYSIS")
    print("=" * 70)
    print("  Labeled fermentation: {}%".format(label))
    print("")
    print("  {:>8} {:>10} {:>10} {:>12} {:>10} {:>10}".format(
        "Metric", "Raw", "Fitted%", "Weight", "Deviation", "Contribution"))
    print("  " + "-" * 62)

    for key, name in [("rg", "R/G"), ("gv", "G mean"), ("bg", "B/G")]:
        p = preds[key]
        contrib = p["curve_pred"] * p["weight"]
        print("  {:>8} {:>10.3f} {:>10.1f}% {:>9.0f}% {:>+10.2f}σ {:>+11.1f}%".format(
            name, p["raw"], p["curve_pred"], p["weight"]*100,
            p["deviation_sigma"], contrib))

    print("  " + "-" * 62)
    print("  {:>8} {:>10} {:>10} {:>12} {:>10} {:>10}".format(
        "Skew", "{:.1f}".format(skew), "", "12%", "", "{:+.1f}%".format(np.clip(skew*0.05, -5, 5))))
    print("  {:>8} {:>10} {:>10.1f}% {:>12} {:>10} {:>10}".format(
        "FUSION", "", fusion, "", "", ""))
    print("=" * 70)

    # 每个指标的曲线位置
    print("\n  Indicator positions on fitted curves:")
    print("  " + "-" * 50)
    for key, name in [("rg", "R/G"), ("gv", "G"), ("bg", "B/G")]:
        fn, sigma, _ = models[key]
        val = {"rg": rg, "gv": gv, "bg": bg_val}[key]
        curve_y = fn(val)
        dev = (val - curve_y) / max(sigma, 0.01)
        bar = ""
        if dev < -0.5:
            bar = "<<" + "=" * min(10, int(abs(dev)*2)) + " below curve"
        elif dev > 0.5:
            bar = "=" * min(10, int(dev*2)) + ">> above curve"
        else:
            bar = "on curve (within ±0.5σ)"
        print("  {}: raw={:.3f}  curve_pred={:.1f}%  σ={:.2f}  Δ={:+.2f}σ  {}".format(
            name, val, curve_y, sigma, dev, bar))
    print("=" * 70)


# ============================================================
# main
# ============================================================
def single_plot(feats, label, models, output_dir):    """    Generate a single-sample visualization:    Three subplots showing where this sample's indicator    falls on each fitted curve.    """    if not HAS_MPL:        return    import matplotlib    matplotlib.use("Agg")    import matplotlib.pyplot as plt    rg, gv, bg_val, skew, _, _ = feats    fusion, preds, skew2 = predict_single(feats, models)    fig, axes = plt.subplots(1, 3, figsize=(18, 5))    # --- R/G ratio ---    ax = axes[0]    fn_rg, sigma_rg, _ = models["rg"]    x_line = np.linspace(0, 100, 200)    y_line = fn_rg(x_line)    ax.plot(x_line, y_line, "#cc0000", linewidth=2, label="fitted curve")    ax.fill_between(x_line, y_line - sigma_rg, y_line + sigma_rg, alpha=0.12, color="red")    curve_y = fn_rg(rg)    ax.scatter([curve_y], [rg], s=180, c="#ff0000", edgecolors="black", linewidth=2, zorder=5,               label="this sample (label={}%)".format(label))    # vertical dashed line    ax.plot([curve_y, curve_y], [min(y_line), rg], "#ff0000", linewidth=1, linestyle="--", alpha=0.5)    ax.set_xlabel("Fermentation %")    ax.set_ylabel("R/G Ratio")    ax.set_title("R/G Ratio  (fitted={:.1f}%,  raw={:.3f},  {:.2f}σ from curve)".format(        curve_y, rg, (rg - fn_rg(curve_y)) / max(sigma_rg, 0.01)))    ax.legend(fontsize=8)    ax.grid(True, alpha=0.3)    # --- G mean ---    ax = axes[1]    fn_gv, sigma_gv, _ = models["gv"]    y_line_g = fn_gv(x_line)    ax.plot(x_line, y_line_g, "#008800", linewidth=2, label="fitted curve")    ax.fill_between(x_line, [max(0, y - sigma_gv) for y in y_line_g],                    y_line_g + sigma_gv, alpha=0.12, color="green")    curve_y_g = fn_gv(gv)    ax.scatter([curve_y_g], [gv], s=180, c="#00cc00", edgecolors="black", linewidth=2, zorder=5,               label="this sample (label={}%)".format(label))    ax.plot([curve_y_g, curve_y_g], [min(y_line_g), gv], "#00cc00", linewidth=1, linestyle="--", alpha=0.5)    ax.set_xlabel("Fermentation %")    ax.set_ylabel("G Mean")    ax.set_title("G Channel  (fitted={:.1f}%,  raw={:.1f})".format(curve_y_g, gv))    ax.legend(fontsize=8)    ax.grid(True, alpha=0.3)    # --- B/G ratio ---    ax = axes[2]    fn_bg, sigma_bg, _ = models["bg"]    y_line_b = fn_bg(x_line)    ax.plot(x_line, y_line_b, "#0044cc", linewidth=2, label="fitted curve")    ax.fill_between(x_line, [max(0, y - sigma_bg) for y in y_line_b],                    y_line_b + sigma_bg, alpha=0.12, color="blue")    curve_y_b = fn_bg(bg_val)    ax.scatter([curve_y_b], [bg_val], s=180, c="#0088ff", edgecolors="black", linewidth=2, zorder=5,               label="this sample (label={}%)".format(label))    ax.plot([curve_y_b, curve_y_b], [min(y_line_b), bg_val], "#0088ff", linewidth=1, linestyle="--", alpha=0.5)    ax.set_xlabel("Fermentation %")    ax.set_ylabel("B/G Ratio")    ax.set_title("B/G Ratio  (fitted={:.1f}%,  raw={:.3f})".format(curve_y_b, bg_val))    ax.legend(fontsize=8)    ax.grid(True, alpha=0.3)    fig.suptitle("Fermentation Prediction: {:.1f}%  (Label: {}%)".format(fusion, label),                 fontsize=13, fontweight="bold")    fig.tight_layout(pad=3)    path = os.path.join(output_dir, "single_predict_{}.png".format(label))    fig.savefig(path, dpi=150)    print("[OK] Saved {}".format(path))    plt.close(fig)def main():
    ap = argparse.ArgumentParser(description="Fermentation Curve Fitting Tool")
    ap.add_argument("--data", required=True, help="tea_sampling/ directory")
    ap.add_argument("--output", default="./ferm_result", help="output directory for PNG & reports")
    ap.add_argument("--single", default=None, help="single R image path for analysis (will auto-find G/B)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # --- 单文件模式 ---
    if args.single:
        r_path = args.single
        base = os.path.dirname(r_path) or "."
        fname = os.path.basename(r_path)
        # R_20260708_143021_p65.jpg → G_..., B_...
        prefix = fname[2:] if fname.startswith("R_") else fname
        g_path = os.path.join(base, "G_" + prefix)
        b_path = os.path.join(base, "B_" + prefix)
        if not os.path.exists(g_path) or not os.path.exists(b_path):
            print("[ERR] Cannot find G/B pair for {}".format(r_path))
            sys.exit(1)

        feats = compute_features(r_path, g_path, b_path)
        if feats is None:
            print("[ERR] Failed to read images")
            sys.exit(1)

        # 需要已有拟合模型, 先跑一次全量
        csv_path = os.path.join(args.data, "labels.csv")
        samples = load_labels(csv_path)
        matched = match_rgb(samples, args.data)
        results = compute_all_features(matched)
        if len(results) < 5:
            print("[ERR] Need >=5 samples for curve fitting (found {})".format(len(results)))
            sys.exit(1)

        models = fit_all_curves(results)

        # 从文件名提取标签百分比
        import re
        m = re.search(r"p(\d+)", fname)
        label = int(m.group(1)) if m else 0

        single_sample_detail(feats, label, models)
        return

    # --- 全量分析模式 ---
    csv_path = os.path.join(args.data, "labels.csv")
    samples = load_labels(csv_path)
    print("[INFO] Loaded {} entries from labels.csv".format(len(samples)))

    matched = match_rgb(samples, args.data)
    print("[INFO] Matched {} complete R/G/B groups".format(len(matched)))

    results = compute_all_features(matched)
    print("[INFO] Computed features for {} groups".format(len(results)))

    if len(results) < 3:
        print("[ERR] Too few samples to fit curves (need >=3)")
        sys.exit(1)

    # 拟合
    models = fit_all_curves(results)

    # 终端输出
    terminal_ascii_curves(results, models)

    # 详细报告
    report = analyze_all(results, models)
    report_path = os.path.join(args.output, "fermentation_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print("\n[OK] Full report: {}".format(report_path))

    # PNG 图表
    if HAS_MPL and not args.no_plot:
        plot_curves(results, models, args.output)


def fit_all_curves(results):
    """用所有数据拟合三条曲线, 返回 models dict"""
    xs = np.array([r[1] for r in results])
    rg_vals = np.array([r[0][0] for r in results])
    gv_vals = np.array([r[0][1] for r in results])
    bg_vals = np.array([r[0][2] for r in results])

    # R/G → 多项式拟合
    fn_rg, sigma_rg, coeffs_rg = fit_logistic(xs, rg_vals)

    # G → 多项式拟合
    fn_gv, sigma_gv, coeffs_gv = fit_exp_sat(xs, gv_vals)

    # B/G → 多项式拟合
    fn_bg, sigma_bg, coeffs_bg = fit_quadratic(xs, bg_vals)

    models = {
        "rg": (fn_rg, sigma_rg, coeffs_rg),
        "gv": (fn_gv, sigma_gv, coeffs_gv),
        "bg": (fn_bg, sigma_bg, coeffs_bg),
    }

    print("[FIT] R/G ratio  : σ={:.4f}  coeffs={}".format(sigma_rg, np.round(coeffs_rg, 4)))
    print("[FIT] G mean     : σ={:.2f}  coeffs={}".format(sigma_gv, np.round(coeffs_gv, 4)))
    print("[FIT] B/G ratio  : σ={:.4f}  coeffs={}".format(sigma_bg, np.round(coeffs_bg, 4)))

    return models


if __name__ == "__main__":
    main()
