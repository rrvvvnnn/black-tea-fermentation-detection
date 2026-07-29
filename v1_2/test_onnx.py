#!/usr/bin/env python3
"""
test_onnx.py — 用 tea_sampling 数据集测试 ONNX 模型
依赖: onnxruntime, numpy, opencv-python
运行: python test_onnx.py [--gpu] [--batch BATCH_NAME]
"""

import os, sys, time, argparse, numpy as np
import onnxruntime as ort

# ═══ 配置 ═══
# 根据脚本位置自动推断路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# tea_sampling 在 blacktea 根目录下
BLACKTEA_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == 'v1_2' else SCRIPT_DIR
DATA_DIR = os.path.join(BLACKTEA_DIR, "tea_sampling")
MODEL_PATH = os.path.join(SCRIPT_DIR, "tea_model_v1_2.onnx")

if not os.path.exists(MODEL_PATH):
    # fallback: 当前目录
    MODEL_PATH = "tea_model_v1_2.onnx"


def load_labels(data_dir):
    """从 batch_labels.csv 加载标签"""
    csv_path = os.path.join(data_dir, "batch_labels.csv")
    labels = {}
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 2:
                    labels[p[0].strip()] = float(p[1].strip())
    return labels


def preprocess_image(r_path, g_path, b_path):
    """
    预处理: BGR顺序 → resize 224×224 → float32/255
    与 train_v1_2.py 完全一致的通道拼接:
      channel 0 = B, channel 1 = G, channel 2 = R
    """
    import cv2
    r = cv2.imread(r_path)
    g = cv2.imread(g_path)
    b = cv2.imread(b_path)
    if r is None or g is None or b is None:
        return None
    h, w = r.shape[:2]
    ms = np.zeros((h, w, 3), dtype=np.uint8)
    # channel 0: B, channel 1: G, channel 2: R
    ms[:,:,0] = b[:,:,0] if b.ndim == 3 else b
    ms[:,:,1] = g[:,:,1] if g.ndim == 3 else g
    ms[:,:,2] = r[:,:,2] if r.ndim == 3 else r
    ms = cv2.resize(ms, (224, 224)).astype(np.float32) / 255.0
    # HWC → CHW → add batch dim
    return np.transpose(ms, (2, 0, 1))[np.newaxis, ...]


def main():
    parser = argparse.ArgumentParser(description="Test ONNX model on tea_sampling dataset")
    parser.add_argument("--gpu", action="store_true", help="Use CUDA if available")
    parser.add_argument("--batch", type=str, default=None,
                        help="Test specific batch only (e.g. batch_01)")
    parser.add_argument("--model", type=str, default=MODEL_PATH,
                        help="Path to ONNX model")
    parser.add_argument("--data", type=str, default=DATA_DIR,
                        help="Path to tea_sampling directory")
    args = parser.parse_args()

    model_path = args.model
    data_dir = args.data

    # ═══ 1. 检查文件 ═══
    if not os.path.exists(model_path):
        print(f"ERROR: ONNX model not found: {model_path}")
        print("Run export_onnx.py first to generate it.")
        sys.exit(1)
    if not os.path.isdir(data_dir):
        print(f"ERROR: tea_sampling directory not found: {data_dir}")
        sys.exit(1)

    print(f"Model:  {os.path.abspath(model_path)}")
    print(f"Data:   {os.path.abspath(data_dir)}")

    # ═══ 2. 加载 ONNX 模型 ═══
    providers = ['CPUExecutionProvider']
    if args.gpu:
        try:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        except Exception:
            print("CUDA not available, falling back to CPU")

    sess = ort.InferenceSession(model_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    print(f"Input:  {sess.get_inputs()[0].name} {sess.get_inputs()[0].shape}")
    print(f"Output: {sess.get_outputs()[0].name} {sess.get_outputs()[0].shape}")
    print(f"Provider: {sess.get_providers()}")

    # ═══ 3. 加载标签 ═══
    labels = load_labels(data_dir)
    print(f"Labels loaded: {len(labels)} batches")

    # ═══ 4. 收集测试样本 ═══
    # 每个 batch 取第一个 R 样本（与 test_v1_2_full.py 一致）
    # 同时也可以测试所有样本
    all_samples = []
    batch_list = sorted(
        [d for d in os.listdir(data_dir) if d.startswith("batch_") and os.path.isdir(os.path.join(data_dir, d))],
        key=lambda x: int(x.split("_")[1]) if "_" in x and x.split("_")[1].isdigit() else 0
    )

    if args.batch:
        batch_list = [b for b in batch_list if b == args.batch]
        if not batch_list:
            print(f"ERROR: batch '{args.batch}' not found")
            sys.exit(1)

    for bn in batch_list:
        d = os.path.join(data_dir, bn)
        r_files = sorted([f for f in os.listdir(d) if f.startswith("R_") and f.endswith(".jpg")])
        if not r_files:
            continue
        # 取第一个样本（与 test_v1_2_full.py 一致）
        fn = r_files[0]
        suf = fn[2:]
        rp = os.path.join(d, fn)
        gp = os.path.join(d, "G_" + suf)
        bp = os.path.join(d, "B_" + suf)
        lbl = labels.get(bn, -1)
        all_samples.append((bn, rp, gp, bp, lbl))

    print(f"Test samples: {len(all_samples)} (first R sample per batch)")

    # ═══ 5. 推理 ═══
    print(f"\n{'Batch':>12}  {'Label':>6}  {'Pred':>8}  {'Err':>6}")
    print("-" * 40)

    preds, trues, errors = [], [], []
    t0 = time.time()

    for bn, rp, gp, bp, lbl in all_samples:
        inp = preprocess_image(rp, gp, bp)
        if inp is None:
            print(f"{bn:>12}  NO FILE")
            continue
        out = sess.run([output_name], {input_name: inp})[0]
        p = float(out[0, 0]) * 100  # 转换回百分比
        preds.append(p)
        trues.append(lbl)
        err = p - lbl
        errors.append(abs(err))
        ls = f"{int(lbl)}%" if lbl >= 0 else "?"
        print(f"{bn:>12}  {ls:>6}  {p:>7.1f}%  {err:>+5.1f}%")

    elapsed = (time.time() - t0) * 1000
    avg_ms = elapsed / max(len(all_samples), 1)

    # ═══ 6. 汇总 ═══
    preds = np.array(preds)
    trues = np.array(trues)
    errors = np.array(errors)

    print(f"\n{'='*50}")
    print(f"SUMMARY (ONNX Model)")
    print(f"{'='*50}")
    print(f"Samples:     {len(preds)}")
    print(f"MAE:         {np.mean(errors):.2f}%")
    print(f"Std Error:   {np.std(errors):.2f}%")
    print(f"Max Error:   {np.max(errors):.2f}%")
    print(f"Min Error:   {np.min(errors):.2f}%")

    if len(trues) > 1:
        r = np.corrcoef(trues, preds)[0, 1]
        print(f"Pearson R:   {r:.4f}")

    print(f"Avg Latency: {avg_ms:.1f} ms/sample")
    print(f"Total Time:  {elapsed:.0f} ms")

    # ═══ 7. 分类准确率（如果标签为 0-100） ═══
    if all(0 <= t <= 100 for t in trues):
        # 三分类: 轻度 <33%, 中度 33-66%, 重度 >66%
        def classify(v):
            if v < 33: return 0
            if v < 66: return 1
            return 2

        true_cls = np.array([classify(t) for t in trues])
        pred_cls = np.array([classify(p) for p in preds])
        acc = np.mean(true_cls == pred_cls)
        print(f"\n3-Class Accuracy: {acc:.1%}")

        # 混淆矩阵
        cls_names = ["Light(<33%)", "Medium(33-66%)", "Heavy(>66%)"]
        print(f"\nConfusion Matrix (3-class):")
        print(f"{'':>16}  {'Pred Light':>11}  {'Pred Medium':>12}  {'Pred Heavy':>11}")
        for i in range(3):
            row = [np.sum((true_cls == i) & (pred_cls == j)) for j in range(3)]
            print(f"True {cls_names[i]:<13}  {row[0]:>10}  {row[1]:>11}  {row[2]:>10}")

        # 每类平均误差
        print(f"\nPer-class MAE:")
        for i, name in enumerate(cls_names):
            mask = true_cls == i
            if mask.any():
                print(f"  {name:>14}: MAE={np.mean(errors[mask]):.2f}% (n={mask.sum()})")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
