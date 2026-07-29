#!/usr/bin/env python3
"""
demonstrate_onnx.py — V1.2 ONNX 全量批次测试（演示用）

严格按文件名时间戳匹对 R/G/B 三通道。
自动探测路径，VM 和 ELF 2 板端都能跑。

用法:
  python demonstrate_onnx.py
  python demonstrate_onnx.py --batches batch_01 batch_04 batch_14
"""

import os, sys, argparse, numpy as np
import cv2

# ═══════════════════════════════════════════════════════════════
# 路径探测
# ═══════════════════════════════════════════════════════════════

def _find(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None

MODEL_PATH = _find([
    os.path.expanduser("~/v1_2/tea_model_v1_2.onnx"),
    "v1_2/tea_model_v1_2.onnx",
    "tea_model_v1_2.onnx",
])

DATA_DIR = _find([
    os.path.expanduser("~/tea_sampling"),
    "tea_sampling",
])

try:
    import onnxruntime as ort
except ImportError:
    print("ERROR: onnxruntime not installed.")
    print("  pip install onnxruntime --break-system-packages")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════
# 数据
# ═══════════════════════════════════════════════════════════════

def load_labels(data_dir):
    csv_path = os.path.join(data_dir, "batch_labels.csv")
    labels = {}
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 2:
                    labels[p[0].strip()] = float(p[1].strip())
    return labels


def load_batch_samples(batch_dir):
    """
    严格按文件名时间戳匹对 R/G/B 三通道。
    返回: [(suffix, r_path, g_path, b_path), ...]
    """
    samples = []
    for fname in sorted(os.listdir(batch_dir)):
        if not (fname.startswith("R_") and fname.endswith(".jpg")):
            continue
        suffix = fname[2:]   # 去掉 "R_" 前缀
        rp = os.path.join(batch_dir, fname)
        gp = os.path.join(batch_dir, "G_" + suffix)
        bp = os.path.join(batch_dir, "B_" + suffix)
        if os.path.exists(gp) and os.path.exists(bp):
            samples.append((suffix, rp, gp, bp))
    return samples


# ═══════════════════════════════════════════════════════════════
# 预处理
# ═══════════════════════════════════════════════════════════════

def build_spectral(r_path, g_path, b_path):
    """
    R/G/B 灰度图 → BGR 合成光谱图 (224×224, float32/255)
    ch0=B, ch1=G, ch2=R — 与训练一致
    """
    r = cv2.imread(r_path)
    g = cv2.imread(g_path)
    b = cv2.imread(b_path)
    if r is None or g is None or b is None:
        return None

    h, w = r.shape[:2]
    ms = np.zeros((h, w, 3), dtype=np.uint8)

    def ch(img, idx):
        return img[:, :, idx] if img.ndim == 3 else img

    ms[:, :, 0] = ch(b, 0)
    ms[:, :, 1] = ch(g, 1)
    ms[:, :, 2] = ch(r, 2)

    ms = cv2.resize(ms, (224, 224)).astype(np.float32) / 255.0
    return np.transpose(ms, (2, 0, 1))[np.newaxis, ...]


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="V1.2 ONNX 全量批次测试")
    parser.add_argument("--batches", nargs="*", default=None)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--data", default=DATA_DIR)
    args = parser.parse_args()

    if not args.model or not os.path.exists(args.model):
        print(f"ERROR: Model not found: {args.model}")
        sys.exit(1)
    if not args.data or not os.path.isdir(args.data):
        print(f"ERROR: Data dir not found: {args.data}")
        sys.exit(1)

    print(f"Model: {args.model}")
    print(f"Data:  {args.data}")

    sess = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    labels = load_labels(args.data)

    if args.batches:
        batch_list = args.batches
    else:
        batch_list = [
            "batch_01", "batch_02", "batch_04", "batch_06",
            "batch_08", "batch_12", "batch_14",
        ]

    # ── 逐样本推理 ──
    print(f"\n{'Batch':>12}  {'Label':>6}  {'Pred':>8}  {'Err':>6}")
    print("-" * 40)

    all_preds, all_trues, batch_order = [], [], []

    for bn in batch_list:
        batch_dir = os.path.join(args.data, bn)
        if not os.path.isdir(batch_dir):
            print(f"{bn:>12}  SKIP (not found)")
            continue

        samples = load_batch_samples(batch_dir)
        if not samples:
            print(f"{bn:>12}  SKIP (no samples)")
            continue

        lbl = labels.get(bn, -1)
        ls = f"{int(lbl):.0f}%" if lbl >= 0 else "?"

        for suffix, rp, gp, bp in samples:
            inp = build_spectral(rp, gp, bp)
            if inp is None:
                continue
            out = sess.run([out_name], {inp_name: inp})[0]
            p = float(out[0, 0]) * 100.0
            p = max(0.0, min(100.0, p))
            err = p - lbl

            all_preds.append(p)
            all_trues.append(lbl)
            batch_order.append(bn)

            print(f"{bn:>12}  {ls:>6}  {p:>7.1f}%  {err:>+5.1f}%")

    if not all_preds:
        print("\nNo samples tested.")
        return

    preds = np.array(all_preds)
    trues = np.array(all_trues)

    # ── 总体统计 ──
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"Samples:     {len(preds)}")
    print(f"MAE:         {np.mean(np.abs(preds - trues)):.2f}%")
    print(f"RMSE:        {np.sqrt(np.mean((preds - trues)**2)):.2f}%")
    print(f"Max Error:   {np.max(np.abs(preds - trues)):.2f}%")
    if len(trues) > 1:
        print(f"Pearson R:   {np.corrcoef(trues, preds)[0, 1]:.4f}")

    # ── 按批次汇总 ──
    print(f"\n{'Batch':>12}  {'Label':>6}  {'N':>4}  {'Mean':>8}  {'Std':>6}  {'MAE':>6}")
    print("-" * 52)
    for bn in batch_list:
        idxs = [i for i, b in enumerate(batch_order) if b == bn]
        if not idxs:
            continue
        bp = preds[idxs]
        lbl = labels.get(bn, -1)
        ls = f"{int(lbl):.0f}%" if lbl >= 0 else "?"
        mae_b = np.mean(np.abs(bp - lbl)) if lbl >= 0 else float("nan")
        print(f"{bn:>12}  {ls:>6}  {len(bp):>4}  {bp.mean():>7.1f}%  {bp.std():>5.1f}  {mae_b:>5.1f}%")

    print("\nDone.")


if __name__ == "__main__":
    main()
