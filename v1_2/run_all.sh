#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# VM 终端一键执行脚本 — PT→ONNX 转换 + tea_sampling 测试
# ═══════════════════════════════════════════════════════════════════════
# 使用方式 (在 VM 上):
#   1. 把整个 v1_2/ 和 tea_sampling/ 传到 VM 的 ~/blacktea/
#   2. chmod +x run_all.sh && ./run_all.sh
# ═══════════════════════════════════════════════════════════════════════

set -e
cd ~/blacktea/v1_2

echo "============================================"
echo " Step 1: Install dependencies"
echo "============================================"
pip install onnx onnxruntime numpy opencv-python torch --break-system-packages 2>/dev/null || \
pip install onnx onnxruntime numpy opencv-python --break-system-packages

echo ""
echo "============================================"
echo " Step 2: Export PT → ONNX"
echo "============================================"
python3 export_onnx.py

echo ""
echo "============================================"
echo " Step 3: Test ONNX on tea_sampling"
echo "============================================"
python3 test_onnx.py --data ../tea_sampling

echo ""
echo "============================================"
echo " Done!"
echo "============================================"
