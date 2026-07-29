# 红茶发酵度多光谱检测系统

基于 **RK3588 (ELF 2 开发板)** 的红茶发酵度实时检测系统，使用主动多光谱照明（R 660nm / G 550nm / B 450nm）配合物理引导融合模型，实现发酵程度的在线评估。

## 项目结构
├── tea_camera.py              # 入口 (运行: DISPLAY=:0 python3 tea_camera.py)
├── tea_camera/                # 板端主程序模块
│   ├── config.py              # 配置文件
│   ├── hardware.py            # 摄像头 + 光源控制
│   ├── errors.py              # 错误处理
│   ├── roi_widget.py          # 可复用ROI框选组件
│   ├── main_menu.py           # 主菜单
│   ├── calibration_app.py     # 白平衡校准
│   └── sampling_app.py        # 数据采集工具
│
├── v1_2/                      # ★ 当前主线：结构化空间注意力CNN
│   ├── train_v1_2.py          # 训练脚本（含完整模型定义）
│   ├── export_onnx.py         # PyTorch → ONNX 导出
│   ├── demonstrate_onnx.py    # 演示脚本（VM/板端通用）
│   ├── tea_model_v1_2_best.pt # 训练权重 (~125KB)
│   ├── tea_model_v1_2.onnx    # ONNX 模型 (~151KB)
│   ├── README.md              # V1.2 详细文档
│   └── CODE_STRUCTURE.md      # 代码结构说明
│
├── physics/                   # 物理模型
│   ├── train_physics.py       # 训练 + 留一交叉验证
│   ├── predict_physics.py     # 板端推理
│   └── tea_model_physics.json # 模型参数 (MAE=7.1%)
│
├── cnn_standard/              # 多光谱合成CNN
│   ├── train.py
│   └── predict.py
│
├── cnn_physics_guided/        # 物理引导神经网络
│   ├── train_nn.py
│   ├── predict.py
│   ├── predict_rknn.py
│   └── convert_to_rknn.py
│
├── cnn_incremental/           # 增量留一法神经网络
│   ├── train_nn_incremental.py
│   └── predict.py / predict_rknn.py
│
├── siamese/                   # Siamese三分支CNN
│   └── train_siamese.py
│
├── dataset/sampling_pictures/ # 训练数据集
│   └── batch_labels.csv
│
├── install.sh                 # 板端部署脚本
└── tea-camera.desktop         # 桌面快捷方式

## 硬件要求

| 组件 | 型号 |
|------|------|
| 主控 | ELF 2 (瑞芯微 RK3588) |
| 相机 | Intel RealSense D435i |
| 光源 | SSK-D24W120-6T RGB LED 控制器 |
| 照明 | 双侧顶光源，30°倾斜 |

## 快速开始

```bash
# 安装依赖
sudo apt install python3-opencv python3-pil python3-serial python3-tk
pip install torch numpy --break-system-packages

# 运行
DISPLAY=:0 python3 tea_camera.py
```

## 三光谱检测原理

分时触发三波长光源（R 660nm / G 550nm / B 450nm）拍摄茶叶，白平衡校正后提取三通道比值特征：

- **R/G 比**：反映茶红素含量，随发酵度上升
- **G 绝对值**：反映叶绿素残留，随发酵度下降
- **B/G 比**：反映茶黄素含量，随发酵度上升

## 模型演进

| 模型 | MAE | 参数量 | 当前状态 |
|------|-----|--------|---------|
| **V1.2 结构化空间注意力CNN** | **<3%** | ~20K | ✅ 当前主线（ONNX Runtime部署） |
| 物理模型 | 7.1% | 12 | ✅ 板端部署 |
| 多光谱合成CNN (standard) | 14.2% | 48K | ❌ 备选 |
| 物理引导NN | 13.0% | 48K | ❌ 备选 |
| 增量LOBO NN | 13.5% | 48K | ❌ 备选 |

**V1.2 核心改进：**
- **结构化空间注意力**：多尺度切块（5×5/7×7/9×9）识别托盘/茎/叶，加权池化（托盘×0, 茎×0.7, 叶×1.0）滤除噪声
- **茎叶分离编码**：茎和叶发酵动力学不同（茎滞后约30%），分开编码避免信号污染
- **物理引导三头回归**：R/G、G、B/G 各自对应明确化学过程，训练数据线性回归初始化权重
- **超轻量**：~20K 参数，ONNX Runtime CPU 推理 3-5ms，PT↔ONNX 精度误差 0.0000%
- **RKNN 兼容性说明**：V1.2 的 unfold 算子不被 RK3588 NPU 硬件指令集支持，经 30+ 轮调试验证后采用 ONNX Runtime CPU 方案

详见 [v1_2/README.md](v1_2/README.md)。

## 许可证

MIT License
