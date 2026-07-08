#!/usr/bin/env python3
"""红茶发酵检测系统 — 全局配置常量"""

import os

# ---- 路径 ----
# tea_camera/ 包目录 → 取其父目录作为运行时数据根
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) or "."
DEPLOY_DIR = os.path.dirname(PACKAGE_DIR) or "."
SAVE_ROOT = os.path.expanduser("~/tea_dataset")
CALIB_ROI_FILE = os.path.join(DEPLOY_DIR, "calib_roi.json")
CALIB_COEF_FILE = os.path.join(DEPLOY_DIR, "calib_coef.json")
DETECT_ROI_FILE = os.path.join(DEPLOY_DIR, "detect_roi.json")

# ---- 光源串口 ----
SERIAL_PORT = "/dev/ttyUSB0"
BAUDRATE = 115200

# ---- 多光谱通道 ----
CHANNELS = {
    'R': {'ch': ['A', 'D'], 'wavelength': 660, 'label': 'Red',   'bgr_idx': 2},
    'G': {'ch': ['B', 'E'], 'wavelength': 550, 'label': 'Green', 'bgr_idx': 1},
    'B': {'ch': ['C', 'F'], 'wavelength': 450, 'label': 'Blue',  'bgr_idx': 0},
}

# ---- GSB05-1426-2001 42 Y11 乳白 标准色值 ----
CREAM_WHITE_RGB = (236, 226, 195)

# ---- UI 配色 ----
BG = "#1a1a1a"
ACCENT = "#ff6600"
BTN = "#2a2a2a"
BTN_H = "#3a3a3a"
