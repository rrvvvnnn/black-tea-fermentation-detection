#!/bin/bash
# ============================================================
# 红茶发酵拍照软件 — 一键安装脚本
# 目标: ELF 2 (RK3588) Ubuntu Desktop / ARM64 Linux
# ============================================================

set -e

INSTALL_DIR="/opt/tea-camera"
DESKTOP_DIR="$HOME/.local/share/applications"
DESKTOP_FILE="tea-camera.desktop"

echo "========================================"
echo "  红茶发酵拍照软件 安装程序"
echo "========================================"

# 1. 检测 Python3
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] 未找到 python3，请先安装 Python 3.8+"
    exit 1
fi
echo "[OK] Python3: $(python3 --version)"

# 2. 安装 Python 依赖
echo "[*] 安装 Python 依赖..."
python3 -m pip install --upgrade pip --break-system-packages 2>/dev/null || true

# Pillow (图像处理, tkinter 预览所需)
python3 -m pip install Pillow --break-system-packages 2>/dev/null || {
    echo "[WARN] pip 安装 Pillow 失败，尝试 apt..."
    sudo apt-get install -y python3-pil python3-pil.imagetk 2>/dev/null || {
        echo "[WARN] Pillow 安装可能失败，请手动检查"
    }
}

# pyserial (光源串口控制)
python3 -m pip install pyserial --break-system-packages 2>/dev/null || {
    echo "[WARN] pip 安装 pyserial 失败，尝试 apt..."
    sudo apt-get install -y python3-serial 2>/dev/null || {
        echo "[WARN] pyserial 安装可能失败，请手动检查"
    }
}

# OpenCV (在 ELF 2 ARM64 上优先用 apt，pip 可能无预编译包)
echo "[*] 检查 OpenCV..."
python3 -c "import cv2" 2>/dev/null && echo "[OK] OpenCV 已安装" || {
    echo "[WARN] OpenCV 未安装，尝试安装..."
    # ARM64 pip 优先
    python3 -m pip install opencv-python --break-system-packages 2>/dev/null && echo "[OK] OpenCV (pip) 安装成功" || {
        # 备选：apt
        sudo apt-get install -y python3-opencv 2>/dev/null && echo "[OK] OpenCV (apt) 安装成功" || {
            echo ""
            echo "========================================="
            echo "  OpenCV 自动安装失败"
            echo "  ELF 2 ARM64 请手动安装:"
            echo ""
            echo "  方案1 (apt):"
            echo "    sudo apt-get update"
            echo "    sudo apt-get install python3-opencv"
            echo ""
            echo "  方案2 (pip, 需要编译环境):"
            echo "    sudo apt-get install build-essential cmake"
            echo "    pip install opencv-python --break-system-packages"
            echo ""
            echo "  方案3 (源码编译, 启用NPU加速):"
            echo "    参考 RK3588 OpenCV GStreamer 编译指南"
            echo "========================================="
        }
    }
}

echo "[OK] Python 依赖检查完成"

# 3. 创建安装目录并复制文件
echo "[*] 安装到 $INSTALL_DIR ..."
sudo mkdir -p "$INSTALL_DIR"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
sudo cp "$SCRIPT_DIR/tea_camera.py" "$INSTALL_DIR/"
sudo cp "$SCRIPT_DIR/light_control.py" "$INSTALL_DIR/"

# 4. 生成应用图标 (Python 脚本绘制 — 先写到临时目录再复制)
echo "[*] 生成应用图标..."
TMP_ICON="/tmp/tea-camera-icon.png"
python3 - "$TMP_ICON" << 'PYEOF'
import sys
from PIL import Image, ImageDraw

size = 128
img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

# 深色背景圆
margin = 8
draw.ellipse([margin, margin, size - margin, size - margin],
             fill=(26, 26, 26, 255))

# 相机镜头圈
cx, cy = size // 2, size // 2
draw.ellipse([32, 28, 96, 92], outline=(255, 102, 0, 255), width=5)

# 镜头内圈 (茶色)
draw.ellipse([44, 40, 84, 80], fill=(139, 90, 43, 255))

# 闪光/快门环
draw.ellipse([20, 18, 52, 50], outline=(255, 153, 51, 200), width=4)

img.save(sys.argv[1], "PNG")
print(f"[OK] 图标已生成: {sys.argv[1]}")
PYEOF

sudo cp "$TMP_ICON" "$INSTALL_DIR/icon.png"
rm -f "$TMP_ICON"

sudo chmod +x "$INSTALL_DIR/tea_camera.py"
sudo chmod +x "$INSTALL_DIR/light_control.py"
sudo chmod 644 "$INSTALL_DIR/icon.png"

# 5. 安装 .desktop 入口
echo "[*] 安装桌面入口..."
mkdir -p "$DESKTOP_DIR"

# 更新 .desktop 中的路径
sed "s|/opt/tea-camera|$INSTALL_DIR|g" "$SCRIPT_DIR/$DESKTOP_FILE" > "/tmp/$DESKTOP_FILE"
cp "/tmp/$DESKTOP_FILE" "$DESKTOP_DIR/$DESKTOP_FILE"
chmod +x "$DESKTOP_DIR/$DESKTOP_FILE"

# 刷新桌面数据库
update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true

# 6. 检查摄像头
echo "[*] 检查摄像头..."
if ls /dev/video* 2>/dev/null | head -1 >/dev/null; then
    echo "[OK] 检测到摄像头设备:"
    for dev in /dev/video*; do
        name=$(v4l2-ctl -d "$dev" -D 2>/dev/null | grep "Driver name" | awk -F: '{print $2}' | xargs)
        [ -n "$name" ] && echo "       $dev -> $name" || echo "       $dev"
    done
else
    echo "[WARN] 未检测到 /dev/video* 设备"
    echo "       请确认 RealSense D435i 已通过 USB 3.0 连接"
fi

# 7. 检查光源串口
echo "[*] 检查光源串口..."
if ls /dev/ttyUSB* 2>/dev/null | head -1 >/dev/null; then
    echo "[OK] 检测到串口设备:"
    for dev in /dev/ttyUSB*; do
        echo "       $dev"
    done
    # 设置权限 (ELF 2 默认 root 登录可跳过)
    sudo chmod 666 /dev/ttyUSB* 2>/dev/null || true
else
    echo "[INFO] 未检测到 /dev/ttyUSB* 设备"
    echo "       光源控制功能将在拍照时不可用"
    echo "       拍照功能仍可正常使用"
fi

echo ""
echo "========================================"
echo "  安装完成!"
echo "========================================"
echo ""
echo "  启动方式:"
echo "    1. 桌面图标: 应用菜单 -> 教育/科学 -> 红茶发酵拍照"
echo "    2. 终端:     python3 $INSTALL_DIR/tea_camera.py"
echo "    3. 全屏:     python3 $INSTALL_DIR/tea_camera.py --fullscreen"
echo ""
echo "  键盘快捷键:"
echo "    空格    拍照"
echo "    R/G/B   红/绿/蓝光"
echo "    W       白光"
echo "    O       关灯"
echo "    1/2/3   轻/中/重度发酵"
echo "    F11     切换全屏"
echo "    Q/Esc   退出"
echo ""
echo "  图片保存到: ~/tea_dataset/{分类}/{光源}/"
echo ""
