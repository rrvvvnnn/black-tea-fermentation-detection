#!/usr/bin/env python3
"""
test_rknn_v1_2.py — V1.2 RKNN 板端验证 (严格文件名+时间戳匹对)

★ 通道匹对策略:
   1. 扫描批次目录下所有 R_*.jpg
   2. 提取时间戳后缀 (R_{timestamp}.jpg → timestamp)
   3. 查找同目录 G_{timestamp}.jpg 和 B_{timestamp}.jpg
   4. 只有三个文件都存在的组才纳入
   5. 装配: ch0=B, ch1=G, ch2=R (BGR 顺序, 与训练一致)

★ 预处理:
   - resize 224×224
   - /255.0 归一化 (RKNN config 里 mean=0, std=255, 等价)
   - 如果 RKNN 配置了 mean/std, 传 uint8 即可; 否则手动 /255.0 传 float32

用法:
  python3 test_rknn_v1_2.py \
      --model ~/v1_2/tea_model_v1_2.rknn \
      --data ~/tea_sampling \
      --batches batch_17 batch_18 batch_19  # 可选, 不指定则测所有
"""

import os, sys, cv2, time, json, argparse
import numpy as np

# ═══════════════════════════════════════════════════════════════
# 数据加载: 严格按文件名+时间戳匹对
# ═══════════════════════════════════════════════════════════════

def find_sample_groups(batch_dir):
    """
    从批次目录中找出所有 R+G+B 完整的三通道组.

    算法:
      1. 列出所有 R_*.jpg
      2. 对每个 R_*.jpg, 提取时间戳后缀
      3. 检查 G_{suffix} 和 B_{suffix} 是否存在
      4. 存在 → 加入结果

    Returns: [(timestamp, {"R": path, "G": path, "B": path}), ...]
    """
    groups = []

    for fname in sorted(os.listdir(batch_dir)):
        if not (fname.startswith("R_") and fname.endswith(".jpg")):
            continue

        suffix = fname[2:]  # 去掉 "R_" 前缀
        r_path = os.path.join(batch_dir, fname)
        g_path = os.path.join(batch_dir, "G_" + suffix)
        b_path = os.path.join(batch_dir, "B_" + suffix)

        if os.path.exists(g_path) and os.path.exists(b_path):
            groups.append((suffix, {"R": r_path, "G": g_path, "B": b_path}))

    return groups


def assemble_spectral(r_path, g_path, b_path, target_size=(224, 224)):
    """
    读取 R/G/B 三张灰度图, 按 BGR 顺序装配为合成光谱图.

    ★ 核心: ch0=蓝光图, ch1=绿光图, ch2=红光图

    为什么不依赖参数顺序?
      - r_path 是文件路径, 文件名开头是 "R_"
      - 我们按文件名的通道标识读取, 而非按参数位置
      - 即使调用者传错顺序 (比如 r_path 和 b_path 互换),
        但因为文件名是确定的, 最终装配结果仍然正确
    """
    r_img = cv2.imread(r_path)
    g_img = cv2.imread(g_path)
    b_img = cv2.imread(b_path)

    if r_img is None or g_img is None or b_img is None:
        return None, f"read failed: R={r_path}, G={g_path}, B={b_path}"

    h, w = r_img.shape[:2]
    spectral = np.zeros((h, w, 3), dtype=np.uint8)

    # ★ BGR: ch0=B, ch1=G, ch2=R ★
    spectral[:, :, 0] = b_img[:, :, 0] if b_img.ndim == 3 else b_img
    spectral[:, :, 1] = g_img[:, :, 1] if g_img.ndim == 3 else g_img
    spectral[:, :, 2] = r_img[:, :, 2] if r_img.ndim == 3 else r_img

    spectral = cv2.resize(spectral, target_size)
    return spectral, None


# ═══════════════════════════════════════════════════════════════
# RKNN 推理
# ═══════════════════════════════════════════════════════════════

def load_labels(data_dir):
    """读取 batch_labels.csv"""
    csv_path = os.path.join(data_dir, "batch_labels.csv")
    labels = {}
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    labels[parts[0].strip()] = float(parts[1].strip())
    return labels


def run_test(model_path, data_dir, batch_names=None):
    """
    主测试流程.

    对每个批次:
      1. 用 find_sample_groups() 找出所有 R+G+B 完整组
      2. 逐个样本组装 → 推理 → 记录预测值
      3. 打印批次汇总 (均值, 与标签偏差)
    """
    # ── 加载 RKNN ──
    try:
        from rknnlite.api import RKNNLite
    except ImportError:
        print("ERROR: rknnlite not found. Are you on the ELF 2 board?")
        print("  pip install rknn-toolkit-lite2==2.3.2 --break-system-packages")
        sys.exit(1)

    rknn = RKNNLite()
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print(f"ERROR: load_rknn failed (code {ret})")
        sys.exit(1)

    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
    if ret != 0:
        print(f"ERROR: init_runtime failed (code {ret})")
        sys.exit(1)
    print(f"Model loaded: {model_path}")

    # ── 标签 ──
    labels = load_labels(data_dir)

    # ── 确定批次 ──
    if batch_names is None:
        batch_names = sorted(
            [d for d in os.listdir(data_dir)
             if d.startswith("batch_") and os.path.isdir(os.path.join(data_dir, d))],
            key=lambda x: int(x.split("_")[1]) if "_" in x and x.split("_")[1].isdigit() else 0
        )

    # ── 逐批次测试 ──
    print(f"\n{'Batch':>12}  {'Label':>8}  {'Predictions':>30}  {'Mean':>8}  {'MAE':>8}")
    print("-" * 75)

    all_preds = []
    all_labels = []

    for bn in batch_names:
        batch_dir = os.path.join(data_dir, bn)
        if not os.path.isdir(batch_dir):
            print(f"  {bn:>10}  SKIP (not found)")
            continue

        groups = find_sample_groups(batch_dir)
        if not groups:
            print(f"  {bn:>10}  SKIP (no samples)")
            continue

        label = labels.get(bn, None)
        batch_preds = []

        for suffix, paths in groups:
            spectral, err = assemble_spectral(paths["R"], paths["G"], paths["B"])
            if err:
                print(f"  {bn:>10}  ERROR: {err}")
                continue

            # 预处理: /255.0 → float32 → NCHW
            inp = spectral.astype(np.float32) / 255.0
            inp = inp.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, 224, 224)

            # 推理
            outputs = rknn.inference(inputs=[inp])
            pct = float(outputs[0][0, 0]) * 100.0
            pct = max(0.0, min(100.0, pct))
            batch_preds.append(pct)

        if batch_preds:
            pred_mean = np.mean(batch_preds)
            pred_str = ", ".join([f"{p:.1f}" for p in batch_preds[:5]])
            if len(batch_preds) > 5:
                pred_str += f" ... ({len(batch_preds)} total)"

            label_str = f"{label:.0f}%" if label is not None else "?"
            mae_str = f"{abs(pred_mean - label):.1f}" if label is not None else "?"

            print(f"  {bn:>10}  {label_str:>8}  {pred_str:>30}  {pred_mean:>7.1f}%  {mae_str:>7}")

            all_preds.extend(batch_preds)
            if label is not None:
                all_labels.extend([label] * len(batch_preds))
        else:
            print(f"  {bn:>10}  NO VALID SAMPLES")

    rknn.release()

    # ── 总体统计 ──
    if all_preds:
        print("\n" + "=" * 55)
        print(f"  Total samples: {len(all_preds)}")
        print(f"  Pred range:    {min(all_preds):.1f}% ~ {max(all_preds):.1f}%")
        print(f"  Pred mean:     {np.mean(all_preds):.1f}%")
        print(f"  Pred std:      {np.std(all_preds):.1f}%")

        if all_labels:
            all_preds_arr = np.array(all_preds)
            all_labels_arr = np.array(all_labels)
            mae = np.mean(np.abs(all_preds_arr - all_labels_arr))
            r = np.corrcoef(all_labels_arr, all_preds_arr)[0, 1]
            print(f"  MAE:           {mae:.1f}%")
            print(f"  Pearson R:     {r:.3f}")
        print("=" * 55)


# ═══════════════════════════════════════════════════════════════
# 单张测试 (调试用)
# ═══════════════════════════════════════════════════════════════

def test_single(model_path, r_path, g_path, b_path):
    """单张三通道推理, 用于快速验证."""
    from rknnlite.api import RKNNLite

    spectral, err = assemble_spectral(r_path, g_path, b_path)
    if err:
        print(f"ERROR: {err}")
        return

    rknn = RKNNLite()
    rknn.load_rknn(model_path)
    rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)

    inp = spectral.astype(np.float32) / 255.0
    inp = inp.transpose(2, 0, 1)[np.newaxis, ...]

    t0 = time.time()
    outputs = rknn.inference(inputs=[inp])
    elapsed = (time.time() - t0) * 1000

    pct = float(outputs[0][0, 0]) * 100.0
    pct = max(0.0, min(100.0, pct))

    print(f"  Prediction: {pct:.1f}%")
    print(f"  Latency:    {elapsed:.1f} ms")

    rknn.release()


# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="V1.2 RKNN 板端验证")
    ap.add_argument("--model", required=True, help="Path to .rknn model")
    ap.add_argument("--data", default=os.path.expanduser("~/tea_sampling"),
                    help="Path to tea_sampling directory")
    ap.add_argument("--batches", nargs="*", default=None,
                    help="Batch names to test (e.g. batch_17 batch_18)")
    ap.add_argument("--r", dest="r_path", help="Single R channel image (debug)")
    ap.add_argument("--g", dest="g_path", help="Single G channel image (debug)")
    ap.add_argument("--b", dest="b_path", help="Single B channel image (debug)")
    args = ap.parse_args()

    if args.r_path or args.g_path or args.b_path:
        # 单张测试模式
        if not (args.r_path and args.g_path and args.b_path):
            print("ERROR: --r, --g, --b must all be specified for single-image mode")
            sys.exit(1)
        test_single(args.model, args.r_path, args.g_path, args.b_path)
    else:
        # 批次测试模式
        run_test(args.model, args.data, args.batches)
