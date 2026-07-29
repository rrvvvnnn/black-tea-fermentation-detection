#!/usr/bin/env python3
"""
export_rknn_v1_2.py — V1.2 ONNX → RK3588 RKNN (INT8 量化)

在 VM (192.168.80.128) 上运行, 需要 RKNN-Toolkit2-2.3.2 conda 环境.
通道顺序: 严格 BGR (ch0=B蓝光图, ch1=G绿光图, ch2=R红光图) — 与训练一致.

用法:
  conda activate rknn-toolkit2-2.3.2
  python export_rknn_v1_2.py \
      --onnx ~/v1_2/tea_model_v1_2.onnx \
      --data ~/tea_sampling \
      --output ~/v1_2/tea_model_v1_2.rknn
"""

import os, sys, cv2, numpy as np

def build_calib_txt(data_dir, out_dir="/tmp/calib_v1_2"):
    """
    从 tea_sampling 构建校准集.

    ★ 通道分配严格按文件名+时间戳匹对, 不依赖循环顺序:
       - 找所有 R_*.jpg
       - 提取时间戳后缀 (R_ 之后的部分)
       - 匹配同目录下的 G_{suffix} 和 B_{suffix}
       - 仅当三个文件都存在时才纳入

    ★ 通道装配: ch0=B, ch1=G, ch2=R — 与训练/ONNX 一致
    """
    os.makedirs(out_dir, exist_ok=True)

    # 扫描所有批次目录, 按 (batch_dir, timestamp) 匹对
    groups = {}  # (batch_dir, timestamp) -> {"R": path, "G": path, "B": path}

    for entry in sorted(os.listdir(data_dir)):
        batch_dir = os.path.join(data_dir, entry)
        if not os.path.isdir(batch_dir) or not entry.startswith("batch_"):
            continue

        for fname in os.listdir(batch_dir):
            if not fname.endswith(".jpg"):
                continue
            # 文件名格式: R_20260708_134124_206.jpg 或 G_20260708_134124_206.jpg
            if not (fname.startswith("R_") or fname.startswith("G_") or fname.startswith("B_")):
                continue

            channel = fname[0]  # 'R', 'G', 'B'
            suffix = fname[2:]  # '20260708_134124_206.jpg'

            key = (batch_dir, suffix)
            if key not in groups:
                groups[key] = {}
            groups[key][channel] = os.path.join(batch_dir, fname)

    # 仅保留 RGB 三通道都有的组
    complete = {k: v for k, v in groups.items() if set(v.keys()) == {"R", "G", "B"}}
    print(f"  Scanned: {len(groups)} file groups, {len(complete)} complete (R+G+B)")

    if not complete:
        print("  ERROR: No complete R+G+B groups found!")
        return None

    # 分层抽样: 每个 batch 取 up_to 张
    np.random.seed(42)
    lines = []
    per_batch = 8

    # 按 batch 分组
    batch_groups = {}
    for (batch_dir, suffix), paths in complete.items():
        bn = os.path.basename(batch_dir)
        if bn not in batch_groups:
            batch_groups[bn] = []
        batch_groups[bn].append((batch_dir, suffix, paths))

    print(f"  Batches: {sorted(batch_groups.keys())}")

    idx = 0
    for bn in sorted(batch_groups.keys()):
        items = batch_groups[bn]
        n = min(per_batch, len(items))
        chosen = np.random.choice(len(items), n, replace=False)
        print(f"    {bn}: {n}/{len(items)} samples")

        for i in chosen:
            batch_dir, suffix, paths = items[i]
            r_path = paths["R"]
            g_path = paths["G"]
            b_path = paths["B"]

            # ★ 按文件名读取, 严格匹对 ★
            r_img = cv2.imread(r_path)
            g_img = cv2.imread(g_path)
            b_img = cv2.imread(b_path)

            if r_img is None or g_img is None or b_img is None:
                print(f"    WARN: failed to read {suffix}")
                continue

            h, w = r_img.shape[:2]
            ms = np.zeros((h, w, 3), dtype=np.uint8)

            # ★ BGR 装配: ch0=B, ch1=G, ch2=R ★
            ms[:, :, 0] = b_img[:, :, 0] if b_img.ndim == 3 else b_img
            ms[:, :, 1] = g_img[:, :, 1] if g_img.ndim == 3 else g_img
            ms[:, :, 2] = r_img[:, :, 2] if r_img.ndim == 3 else r_img

            ms = cv2.resize(ms, (224, 224))

            # 保存为 PNG (无损, 避免 JPEG 压缩干扰量化)
            out_path = os.path.join(out_dir, f"c{idx:04d}.png")
            cv2.imwrite(out_path, ms)
            lines.append(out_path)
            idx += 1

    if not lines:
        print("  ERROR: No calibration images generated!")
        return None

    txt_path = os.path.join(out_dir, "calib.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(lines))

    print(f"  Calib set: {len(lines)} PNG images → {txt_path}")
    return txt_path


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="V1.2 ONNX → RK3588 RKNN")
    ap.add_argument("--onnx", required=True, help="Path to V1.2 ONNX model")
    ap.add_argument("--data", required=True, help="Path to tea_sampling directory")
    ap.add_argument("--output", default="tea_model_v1_2.rknn", help="Output .rknn path")
    ap.add_argument("--no-quant", action="store_true", help="FP16 mode (debug only)")
    args = ap.parse_args()

    from rknn.api import RKNN

    # ── Step 1: 构建校准集 ──
    print("[1/4] Building calibration set...")
    calib_txt = build_calib_txt(args.data)
    if not calib_txt and not args.no_quant:
        print("WARNING: No calibration set, will try to quantize without dataset.")
        print("         This may produce poor INT8 accuracy. Consider --no-quant for FP16.")

    # ── Step 2: 加载 ONNX ──
    print(f"[2/4] Loading ONNX: {args.onnx}")
    rk = RKNN()

    # ★ 关键配置: mean=0, std=255 → (input - 0) / 255 = input / 255
    #   这与训练预处理 ms / 255.0 严格一致
    #   NO reorder_channel — 保持 BGR 原样, ch0=B, ch1=G, ch2=R
    rk.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="rk3588",
        quantized_dtype="w8a8",  # w8a8 INT8
    )

    ret = rk.load_onnx(model=args.onnx)
    if ret != 0:
        print(f"[ERROR] load_onnx failed: {ret}")
        print("Common causes:")
        print("  1. ONNX opset not supported → check model ops")
        print("  2. ONNX file corrupted → re-export")
        sys.exit(1)
    print("       ONNX loaded OK")

    # ── Step 3: 构建 RKNN ──
    print("[3/4] Building RKNN...")
    if args.no_quant:
        ret = rk.build(do_quantization=False)
        print("       Mode: FP16 (no quantization)")
    elif calib_txt:
        ret = rk.build(do_quantization=True, dataset=calib_txt)
    else:
        ret = rk.build(do_quantization=True)

    if ret != 0:
        print(f"[ERROR] build failed: {ret}")
        print("Common causes:")
        print("  1. Unsupported ONNX op → try different opset")
        print("  2. INT8 quantization range issue → check calibration set")
        print("  3. Model too complex for NPU → try FP16 mode")
        sys.exit(1)
    print("       Build OK")

    # ── Step 4: 导出 ──
    rk.export_rknn(args.output)
    print(f"[4/4] RKNN exported: {args.output}")

    rk.release()
    print("=" * 55)
    print("  Done. Upload to board:")
    print(f"    scp {args.output} elf@192.168.80.128:~/v1_2/")
    print()
    print("  Test on board:")
    print(f"    python3 ~/test_rknn_v1_2.py --model ~/v1_2/tea_model_v1_2.rknn \\")
    print(f"        --data ~/tea_sampling --batches batch_17 batch_18")
    print("=" * 55)
