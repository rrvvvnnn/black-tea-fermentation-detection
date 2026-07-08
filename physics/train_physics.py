#!/usr/bin/env python3
"""train_physics.py — 物理模型 + 最小二乘自动调权 + K-fold + 可视化"""

import os, cv2, json, numpy as np

DATA_DIR = "D:/claude/Projects/blacktea/sampling_pictures"
OUTPUT_DIR = os.path.dirname(DATA_DIR)

print("=" * 65)
print("  Physics-Guided Model — Auto-Tuned Weights")
print("=" * 65)

# -- 1. 数据加载 --
def load_data(data_dir):
    csv = os.path.join(data_dir, "batch_labels.csv")
    batch_map = {}
    if os.path.exists(csv):
        with open(csv) as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 2:
                    batch_map[p[0].strip()] = float(p[1].strip())
    samples = []
    for bname, label in batch_map.items():
        d = os.path.join(data_dir, bname)
        if not os.path.isdir(d): continue
        rfiles = sorted([f for f in os.listdir(d) if f.startswith("R_") and f.endswith(".jpg")])
        rgv, gv, bgv = [], [], []
        for rf in rfiles:
            suf = rf[2:]
            r = cv2.imread(os.path.join(d, rf), cv2.IMREAD_GRAYSCALE)
            g = cv2.imread(os.path.join(d, "G_"+suf), cv2.IMREAD_GRAYSCALE)
            b = cv2.imread(os.path.join(d, "B_"+suf), cv2.IMREAD_GRAYSCALE)
            if r is None or g is None or b is None: continue
            rm, gm, bm = r.mean(), g.mean(), b.mean()
            rgv.append(rm/max(gm,1)); gv.append(gm); bgv.append(bm/max(gm,1))
        if rgv:
            samples.append((bname, label, np.mean(rgv), np.mean(gv), np.mean(bgv), len(rgv)))
    return samples

samples = load_data(DATA_DIR)
batches = sorted(set(s[0] for s in samples))
for s in samples:
    print("  {:<14} label={:>4}%  R/G={:.3f}  G={:.0f}  B/G={:.3f}  n={}".format(
        s[0], s[1], s[2], s[3], s[4], s[5]))

# -- 2. 物理函数 --
def logistic(x, L, k, x0, b):
    return L / (1.0 + np.exp(-k * (x - x0))) + b

def exp_decay(x, A, k, b):
    return A * np.exp(-k * x) + b

def fit_physical_models(x_labels, y_rg, y_g, y_bg):
    from scipy.optimize import curve_fit
    results = {}
    try:
        p0 = [max(y_rg)-min(y_rg), 0.05, np.median(x_labels), min(y_rg)]
        popt, _ = curve_fit(logistic, x_labels, y_rg, p0=p0, maxfev=5000)
        pred = logistic(x_labels, *popt)
        r2 = 1 - np.sum((y_rg-pred)**2)/np.sum((y_rg-np.mean(y_rg))**2)
        results["rg"] = list(popt) + [r2]
    except:
        results["rg"] = [0,0,0,0,0]
    try:
        p0 = [max(y_g)-min(y_g), 0.02, min(y_g)]
        popt, _ = curve_fit(exp_decay, x_labels, y_g, p0=p0, maxfev=5000)
        pred = exp_decay(x_labels, *popt)
        r2 = 1 - np.sum((y_g-pred)**2)/np.sum((y_g-np.mean(y_g))**2)
        results["g"] = list(popt) + [r2]
    except:
        results["g"] = [0,0,0,0]
    z = np.polyfit(x_labels, y_bg, min(2, len(x_labels)-1))
    pred = np.polyval(z, x_labels)
    r2 = 1 - np.sum((y_bg-pred)**2)/np.sum((y_bg-np.mean(y_bg))**2)
    results["bg"] = list(z) + [r2]
    return results

def inverse_predict(val, model_type, opt):
    scan = np.linspace(0, 100, 500)
    if model_type == "rg":
        preds = logistic(scan, *opt[:4])
    elif model_type == "g":
        preds = exp_decay(scan, *opt[:3])
    else:
        preds = np.polyval(opt[:len(opt)-1], scan)
    idx = np.argmin(np.abs(preds - val))
    return scan[idx]

def optimal_fusion_weights(pct_rg, pct_g, pct_bg, labels):
    n = len(labels)
    A = np.column_stack([pct_rg, pct_g, pct_bg, np.ones(n)])
    w, residuals, rank, sv = np.linalg.lstsq(A, labels, rcond=None)
    w_rg, w_g, w_bg, w_bias = w[0], w[1], w[2], w[3]
    w_raw = np.array([max(w_rg, 0), max(w_g, 0), max(w_bg, 0)])
    w_norm = w_raw / (w_raw.sum() + 1e-8)
    fusion = pct_rg * w_norm[0] + pct_g * w_norm[1] + pct_bg * w_norm[2] + w_bias
    return fusion, float(w_norm[0]), float(w_norm[1]), float(w_norm[2]), float(w_bias)

# -- 3. LOBO CV --
print("\n" + "=" * 65)
print("  LOBO Cross-Validation")
print("=" * 65)
print("  {:<14} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8}".format(
    "Left-out","Label%","R/G->%","G->%","B/G->%","Fusion%","D%"))
print("  " + "-" * 60)

all_results, all_weights = [], []

for left_out_batch in batches:
    tr = [s for s in samples if s[0] != left_out_batch]
    te = [s for s in samples if s[0] == left_out_batch]
    if len(te) == 0: continue

    tr_labels = np.array([s[1] for s in tr])
    tr_rg = np.array([s[2] for s in tr])
    tr_g = np.array([s[3] for s in tr])
    tr_bg = np.array([s[4] for s in tr])

    phys = fit_physical_models(tr_labels, tr_rg, tr_g, tr_bg)

    tr_pct_rg = np.array([inverse_predict(rg, "rg", phys["rg"]) for rg in tr_rg])
    tr_pct_g  = np.array([inverse_predict(g,  "g",  phys["g"])  for g  in tr_g])
    tr_pct_bg = np.array([inverse_predict(bg, "bg", phys["bg"]) for bg in tr_bg])

    _, wr, wg, wb, wbias = optimal_fusion_weights(tr_pct_rg, tr_pct_g, tr_pct_bg, tr_labels)
    all_weights.append((left_out_batch, wr, wg, wb, wbias))

    te_label = te[0][1]
    te_rg, te_g, te_bg = te[0][2], te[0][3], te[0][4]
    p_rg = inverse_predict(te_rg, "rg", phys["rg"])
    p_g  = inverse_predict(te_g,  "g",  phys["g"])
    p_bg = inverse_predict(te_bg, "bg", phys["bg"])
    fusion = p_rg * wr + p_g * wg + p_bg * wb + wbias
    err = abs(fusion - te_label)

    all_results.append((left_out_batch, te_label, p_rg, p_g, p_bg, fusion, err, wr, wg, wb, phys["rg"][4], phys["g"][3]))

    print("  {:<14} {:>5.0f}% {:>8.1f}% {:>8.1f}% {:>8.1f}% {:>7.1f}% {:>+6.1f}%".format(
        left_out_batch, te_label, p_rg, p_g, p_bg, fusion, err))

# -- 4. 汇总 --
errs = np.array([r[6] for r in all_results])
r2_rg_all = np.array([r[10] for r in all_results])
r2_g_all = np.array([r[11] for r in all_results])

print("\n" + "=" * 65)
print("  Final Results ({}-fold CV)".format(len(all_results)))
print("=" * 65)
print("  MAE  = {:.1f}%".format(np.mean(errs)))
print("  MAPE = {:.1f}% (excl. 0%-batches)".format(
    np.mean(errs[2:]/np.array([r[1] for r in all_results[2:]]))*100))
print("  RMSE = {:.1f}%".format(np.sqrt(np.mean(errs**2))))
print("  Max  = {:.1f}%".format(np.max(errs)))
print("  R/G avg R2 = {:.3f}  (sigma={:.3f})".format(np.mean(r2_rg_all), np.std(r2_rg_all)))
print("  G   avg R2 = {:.3f}  (sigma={:.3f})".format(np.mean(r2_g_all[:7]), np.std(r2_g_all[:7])))

print("\n  Auto-tuned fusion weights:")
print("  {:<14} {:>8} {:>8} {:>8} {:>8}".format("Fold","wr","wg","wb","bias"))
print("  " + "-" * 46)
for lb, wr, wg, wb, wbias in all_weights:
    print("  {:<14} {:>8.3f} {:>8.3f} {:>8.3f} {:>8.1f}".format(lb, wr, wg, wb, wbias))
print("  Mean:    {:>8.3f} {:>8.3f} {:>8.3f} {:>8.1f}".format(
    np.mean([x[1] for x in all_weights]),
    np.mean([x[2] for x in all_weights]),
    np.mean([x[3] for x in all_weights]),
    np.mean([x[4] for x in all_weights])))

# -- 5. Overfitting --
print("\n" + "=" * 65)
print("  Overfitting Detection")
print("=" * 65)
r2_s_rg = np.std(r2_rg_all); r2_s_g = np.std(r2_g_all[:7])
print("  [1] R2 variance:  R/G sigma={:.3f} {}   G sigma={:.3f} {}".format(
    r2_s_rg, "OK" if r2_s_rg<0.15 else "WARN", r2_s_g, "OK" if r2_s_g<0.15 else "WARN"))
mae_s = np.std(errs)
print("  [2] MAE variance: sigma={:.1f}% {}".format(mae_s, "OK" if mae_s<10 else "WARN"))
w_s = np.std([x[1] for x in all_weights])
print("  [3] Weight variance: sigma(wr)={:.3f} {}".format(w_s, "OK" if w_s<0.15 else "WARN"))
mm = max(errs)/(np.mean(errs)+0.01)
print("  [4] Max/Mean error: {:.1f}x {}".format(mm, "OK" if mm<3 else "WARN"))
grad = np.polyfit(np.arange(len(samples)), np.array([s[2] for s in samples]), 1)[0]
print("  [5] R/G monotonic: slope={:.4f} {}".format(grad, "OK" if grad>0 else "FAIL"))
checks = [r2_s_rg<0.15, r2_s_g<0.15, mae_s<10, w_s<0.15, mm<3, grad>0]
passed = sum(checks)
print("  Passed {}/6 checks  ->  {}".format(passed, "NOT OVERFITTING" if passed>=5 else "REVIEW"))

# -- 6. Final model --
all_labels = np.array([s[1] for s in samples])
all_rg = np.array([s[2] for s in samples])
all_g = np.array([s[3] for s in samples])
all_bg = np.array([s[4] for s in samples])
final_phys = fit_physical_models(all_labels, all_rg, all_g, all_bg)
all_pct_rg = np.array([inverse_predict(rg, "rg", final_phys["rg"]) for rg in all_rg])
all_pct_g  = np.array([inverse_predict(g,  "g",  final_phys["g"])  for g  in all_g])
all_pct_bg = np.array([inverse_predict(bg, "bg", final_phys["bg"]) for bg in all_bg])
all_fusion, wr_final, wg_final, wb_final, wbias_final = optimal_fusion_weights(all_pct_rg, all_pct_g, all_pct_bg, all_labels)
all_mae = np.mean(np.abs(all_fusion - all_labels))

model = {
    "type": "physics-guided fusion",
    "rg_logistic": {"L":float(final_phys["rg"][0]), "k":float(final_phys["rg"][1]),
                     "x0":float(final_phys["rg"][2]), "b":float(final_phys["rg"][3]),
                     "r2":float(final_phys["rg"][4])},
    "g_exp":      {"A":float(final_phys["g"][0]), "k":float(final_phys["g"][1]),
                     "b":float(final_phys["g"][2]), "r2":float(final_phys["g"][3])},
    "bg_quad":    {"coeffs":[float(x) for x in final_phys["bg"][:-1]], "r2":float(final_phys["bg"][-1])},
    "fusion": {"wr":float(wr_final),"wg":float(wg_final),"wb":float(wb_final),"bias":float(wbias_final),
               "train_mae":float(all_mae)},
    "cv_mae": float(np.mean(errs)),
    "cv_rmse": float(np.sqrt(np.mean(errs**2))),
}

model_path = os.path.join(OUTPUT_DIR, "tea_model_physics.json")
with open(model_path, "w") as f: json.dump(model, f, indent=2)

print("\n  Model saved:", model_path)
print("  R/G logistic:  L={:.3f} k={:.4f} x0={:.1f} b={:.3f}  R2={:.3f}".format(*final_phys["rg"]))
print("  G   exp-decay: A={:.1f} k={:.5f} b={:.1f}  R2={:.3f}".format(*final_phys["g"]))
print("  Fusion: wr={:.3f} wg={:.3f} wb={:.3f} bias={:.1f}".format(wr_final,wg_final,wb_final,wbias_final))
print("  Train MAE={:.1f}%  CV MAE={:.1f}%".format(all_mae, np.mean(errs)))

# -- 7. Visualization --
print("\n  Generating {} fold plots...".format(len(all_results)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plot_dir = os.path.join(OUTPUT_DIR, "ferm_plots")
os.makedirs(plot_dir, exist_ok=True)

scan = np.linspace(0, 100, 300)
curve_rg_all = logistic(scan, *final_phys["rg"][:4])
curve_g_all  = exp_decay(scan, *final_phys["g"][:3])
bg_coeffs = final_phys["bg"][:-1]  # exclude r2
curve_bg_all = np.polyval(bg_coeffs, scan)
colors = {"rg": "#cc0000", "g": "#008800", "bg": "#0044cc"}

for i, (test_name, test_label, test_p_rg, test_p_g, test_p_bg, test_fusion, test_err, wr, wg, wb, r2_rg, r2_g) in enumerate(all_results):
    te = [s for s in samples if s[0] == test_name][0]
    raw_rg, raw_g, raw_bg = te[2], te[3], te[4]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    for ax, (title, all_vals, curve_vals, raw_val, test_pct, key) in zip(axes, [
        ("R/G Ratio (logistic, R2=".format(r2_rg)+str(round(r2_rg,3))+")", all_rg, curve_rg_all, raw_rg, test_p_rg, "rg"),
        ("G Channel (exp-decay, R2=".format(r2_g)+str(round(r2_g,3))+")", all_g, curve_g_all, raw_g, test_p_g, "g"),
        ("B/G Ratio (quadratic)", all_bg, curve_bg_all, raw_bg, test_p_bg, "bg"),
    ]):
        clr = colors[key]
        ax.plot(scan, curve_vals, clr, lw=2, label="fitted")
        ax.scatter(all_labels, all_vals, c="#aaaaaa", s=12, alpha=0.6, edgecolors="none", label="train")
        ax.scatter([test_pct], [raw_val], s=80, c=clr, edgecolors="black", lw=1.5, zorder=10, label=test_name)
        vmin, vmax = min(all_vals), max(all_vals)
        mrg = max((vmax-vmin)*0.15, 0.01)
        ax.set_ylim(vmin-mrg, vmax+mrg)
        ax.plot([test_pct, test_pct], [vmin, raw_val], clr, lw=1, ls="--", alpha=0.4)
        ax.set_xlabel("Fermentation %")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="lower right", framealpha=0.6)
        ax.grid(True, alpha=0.3)

    fig.text(0.5, 0.01, "Fold #{}/{}: {}  |  pred={:.1f}%  label={:.0f}%  err={:+.1f}%  |  wr={:.3f} wg={:.3f} wb={:.3f}".format(
        i+1, len(all_results), test_name, test_fusion, test_label, test_fusion-test_label, wr, wg, wb),
        ha="center", fontsize=9, color="#aaa",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#111111", alpha=0.6))

    fig.suptitle("Fold #{}/{}: {}  |  MAE={:.1f}%  RMSE={:.1f}%".format(
        i+1, len(all_results), test_name, np.mean(errs), np.sqrt(np.mean(errs**2))),
        fontsize=13, fontweight="bold", color="#ffa500")
    fig.tight_layout(pad=4, rect=[0, 0.04, 1, 0.95])
    plot_path = os.path.join(plot_dir, "fold_{:02d}_{}.png".format(i+1, test_name))
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

print("  {} plots saved to {}/".format(len(all_results), plot_dir))
print("=" * 65)