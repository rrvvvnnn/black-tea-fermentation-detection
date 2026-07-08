# 红茶发酵度多光谱检测系统

基于 **RK3588 (ELF 2 开发板)** 的红茶发酵度实时检测系统，使用主动多光谱照明（R 660nm / G 550nm / B 450nm）配合物理引导融合模型，实现发酵程度的在线评估。

## 项目结构

```
├── tea_camera.py              # 入口 (运行: DISPLAY=:0 python3 tea_camera.py)
├── tea_camera/                # 板端主程序模块 (board_code/)
│   ├── config.py              # 配置文件
│   ├── hardware.py            # 摄像头 + 光源控制
│   ├── errors.py              # 错误处理
│   ├── roi_widget.py          # 可复用ROI框选组件
│   ├── main_menu.py           # 主菜单
│   ├── calibration_app.py     # 白平衡校准
│   └── sampling_app.py        # 数据采集工具
│
├── physics/                   # 物理模型 (当前主线)
│   ├── train_physics.py       # 物理模型训练 + 留一交叉验证
│   ├── predict_physics.py     # 板端推理脚本
│   └── tea_model_physics.json # 训练好的模型参数 (MAE=7.1%)
│
├── cnn_standard/              # 多光谱合成CNN
│   ├── train.py               # 训练脚本
│   └── predict.py             # PC端推理
│
├── cnn_physics_guided/        # 物理引导神经网络
│   ├── train_nn.py            # 训练脚本
│   ├── predict.py             # PC端推理
│   ├── predict_rknn.py        # 板端NPU推理
│   └── convert_to_rknn.py     # .pt → .rknn转换
│
├── cnn_incremental/           # 增量留一法神经网络
│   ├── train_nn_incremental.py
│   └── predict.py / predict_rknn.py
│
├── siamese/                   # Siamese三分支CNN
│   └── train_siamese.py
│
├── dataset/sampling_pictures/ # 训练数据集 (191组, 8批次)
│   └── batch_labels.csv
│
├── install.sh                 # 板端部署脚本
└── tea-camera.desktop         # 桌面快捷方式
```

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

## 模型选型说明

本系统共实现了四种模型架构，三种CNN方案已训练验证，当前主线采用物理模型：

| 模型 | MAE | 参数 | 过拟合检测 | 当前状态 |
|------|-----|------|-----------|---------|
| **物理模型 (当前主线)** | **7.1%** | 12 | 6/6 PASS | ✅ 板端部署 |
| 多光谱合成CNN (standard) | 14.2% | 48K | — | ❌ 备选，数据不足 |
| 物理引导NN | 13.0% | 48K | 4/4 PASS | ❌ 备选，RKNN已导出 |
| 增量LOBO NN | 13.5% | 48K | 8-fold稳定 | ❌ 备选，权重重用 |

**当前选择物理模型的原因：**

在现有191组训练数据规模下，物理模型（12个有发酵动力学含义的参数）在8折留一交叉验证中以MAE=7.1%显著优于三种CNN方案（MAE≥13.0%）。物理模型的每项过拟合检测均通过，且每个参数均可解释为发酵动力学常数（如logistic中的k对应茶红素积累速率、指数衰减的k对应叶绿素降解速率）。

**三种CNN方案的定位：**

CNN方案（47K-48K参数）在当前数据量下存在过拟合风险，其训练出的融合权重在200轮训练后收敛于物理模型最优值附近（wr≈0.79 vs 物理0.77, wg≈0.12 vs 物理0.10），验证了物理模型的先验结构是正确的。三种CNN架构保留了完整的RKNN NPU部署能力，随数据积累至500+组后预期精度将超越物理模型，届时可无缝切换至NPU推理。

## 许可证

MIT License
