# Tea Fermentation Detection V1.2

基于主动多光谱的红茶发酵度实时检测系统 —— 轻量化 CNN 模型，部署于 RK3588 嵌入式平台。

## 项目概述

在红茶制茶工艺中，发酵度的准确判断直接影响成品品质。目前行业主要依赖人工经验（准确率约 85%，不同师傅间偏差可达 ±15%）。

本项目提出一种**物理引导的轻量化神经网络**，通过分时点亮三波长单色光源（660nm 红光 / 550nm 绿光 / 450nm 蓝光）拍摄茶叶多光谱图像，结合结构化空间注意力机制和茎叶分离编码，实现 <2% MAE 的连续发酵度回归。

### 核心指标

| 指标 | 数值 |
|------|------|
| 模型参数量 | ~20,000 |
| FP32 体积 | ~154 KB |
| 推理延迟 (ONNX Runtime CPU) | 3-5 ms |
| 测试 MAE | <3% |
| Pearson R | >0.9 |

## 模型架构

```
Input: 224×224×3 (BGR 多光谱合成图)
  │
  ▼
Stage 1 — 深度可分离卷积下采样 → 28×28×64 特征图
  │
  ▼
Stage 2 — 结构化空间注意力
  ├─ 多尺度切块 (5×5 / 7×7 / 9×9) → 统计量 → MLP → 三分类 (托盘/茎/叶)
  ├─ 3×3 连续性卷积 (空间平滑修正)
  ├─ 加权池化 (托盘×0, 茎×0.7, 叶×1.0)
  ├─ 茎/叶分离编码 (各 8 维)
  └─ SE 自门控 (82 维 → 通道重标定)
  │
  ▼
Stage 3 — 1D 光谱压缩 (保留宽度方向渐变) → 32 维
  │
  ▼
Stage 4 — 物理引导三头回归
  ├─ Head R/G ─ 茶多酚氧化 → 茶红素
  ├─ Head G   ─ 叶绿素降解
  ├─ Head B/G ─ 茶黄素积累
  └─ 加权融合 → 发酵度 %
```

### 关键设计

- **深度可分离卷积**：参数降低 ~87%，适配 8MB 内存约束
- **结构化空间注意力**：不是 Transformer self-attention，而是基于物理先验（托盘/茎/叶）的类别加权池化——更省参数、更可解释
- **连续性卷积**：3×3 可学习空间平滑，修正孤立的分类错误，不是手工后处理
- **茎叶分离编码**：茎和叶的发酵动力学不同（茎滞后约 30%），分开编码避免信号污染
- **物理引导三头回归**：R/G、G、B/G 各自对应明确的茶叶化学过程，三头融合权重从训练数据线性回归初始化
- **Huber Loss (δ=0.1)**：L2 精细拟合 + L1 抵抗标注噪声

## 文件结构

```
v1_2/
├── train_v1_2.py              # 训练脚本 (含完整模型定义)
├── export_onnx.py             # PyTorch → ONNX 导出 + 精度验证
├── export_rknn_v1_2.py        # ONNX → RKNN INT8 转换 (VM 运行)
│
├── demonstrate_onnx.py        # ★ 演示脚本 (严格文件名匹对, VM/板端通用)
├── test_onnx.py               # ONNX 批次测试
├── test_v1_2_full.py          # PyTorch 全量测试
├── test_rknn_v1_2.py          # RKNN 板端验证 (已废弃, 见部署说明)
│
├── kinetics_model.md          # 发酵动力学模型笔记
├── inference_logic.md         # 完整推理逻辑文档
├── validation_report.md       # 验证报告
│
├── architecture_overview.html # 模型架构可视化
├── inference_visual.html      # 推理过程可视化
├── inference_paper.html       # 论文风格架构图
├── inference_3d.html          # 3D 交互架构浏览
├── module_internals.html      # 模块内部拆解
├── linear_algebra_view.html   # 线性代数视角
├── geometry_view.html         # 3D 几何空间
├── tensor_spaces.html         # 张量空间可视化
│
├── requirements.txt           # Python 依赖
├── LICENSE                    # MIT License
└── README.md                  # 本文件
```

## 快速开始

### 环境

```bash
pip install -r requirements.txt
```

### 演示推理 (ONNX)

```bash
# 默认跑 batch_01,02,04,06,08,12,14
python demonstrate_onnx.py --data /path/to/tea_sampling --model tea_model_v1_2.onnx

# 指定批次
python demonstrate_onnx.py --batches batch_01 batch_04 batch_08
```

### 从头训练

```bash
# 修改 train_v1_2.py 中的 DATA_DIR 指向你的数据目录
python train_v1_2.py
```

### 导出 ONNX

```bash
python export_onnx.py
# 生成 tea_model_v1_2.onnx, 并自动验证 PT↔ONNX 精度一致性
```

## 数据格式

```
tea_sampling/
├── batch_labels.csv           # batch_01,45.0 \n batch_02,62.0 ...
├── batch_01/
│   ├── R_20250101_120000.jpg  # 红光灰度图
│   ├── G_20250101_120000.jpg  # 绿光灰度图
│   └── B_20250101_120000.jpg  # 蓝光灰度图
├── batch_02/
│   └── ...
```

三通道按文件名时间戳严格匹对（`R_{suffix}` ↔ `G_{suffix}` ↔ `B_{suffix}`），不以文件排列顺序为准。

## 部署说明

### ONNX Runtime (推荐)

板端 CPU 推理，延迟 3-5ms，已验证 PT↔ONNX diff=0.0000%。

```python
import onnxruntime as ort
sess = ort.InferenceSession("tea_model_v1_2.onnx", providers=['CPUExecutionProvider'])
out = sess.run([output_name], {input_name: preprocessed_image})
```

### RKNN (不可用)

模型 Stage 2 中的 `unfold` 算子不被 RK3588 NPU 硬件指令集支持。虽能通过 RKNN-Toolkit2 编译（带 "Unknown op target" 警告），但板端推理输出全零（已验证 653 样本）。**当前架构下 NPU 部署不可行，ONNX Runtime CPU 是正确路径。**

## 硬件方案

- 平台：RK3588 (ELF 2 开发板)
- 相机：Intel RealSense D435i
- 光源：SSK-D24W120-6T RGB LED (RS232 控制)
- 照明：双侧 30° 顶光源，暗箱封闭

详见项目 skill 文档。

## 引用

如果本项目对你的工作有帮助，请引用：

```bibtex
@software{tea-fermentation-v1.2,
  author = {Roven},
  title = {Tea Fermentation Detection: Physics-Guided Lightweight CNN},
  year = {2025},
  url = {https://github.com/roven/tea-fermentation}
}
```

## License

MIT License — 详见 [LICENSE](LICENSE)
