# V1.2 项目代码结构

```
v1_2/
├── tea_model_v1_2_best.pt        # PyTorch 最终训练权重（约 128KB）
├── tea_model_v1_2.onnx           # ONNX 导出模型（约 154KB）
├── tea_model_v1_2.rknn           # RKNN INT8 量化模型（约 11MB，NPU 不可用）
│
├── train_v1_2.py                 # 训练脚本（数据加载 + 模型定义 + 训练循环）
├── export_onnx.py                # PyTorch → ONNX 导出（含模型定义 + 验证）
├── export_rknn_v1_2.py           # ONNX → RKNN INT8 转换（VM 上运行）
│
├── test_onnx.py                  # ONNX 单批次测试（每批取 R 首样本）
├── test_v1_2_full.py             # PyTorch 全批次测试（每批取 R 首样本）
├── test_v1_2_correct.py          # PyTorch 修正版测试
├── demonstrate_onnx.py           # ★ ONNX 全量演示脚本（严格文件名匹对，VM/板端通用）
├── test_rknn_v1_2.py            # RKNN 板端验证（单张 + 全量，文件名匹对）
│
├── run_all.sh                    # 一键批量运行脚本
│
├── defense_algorithm_guide.md    # 算法讲解稿（答辩用，含攻防 Q&A）
├── defense_algorithm_deep_dive.md # Stage 2 逐句讲解稿
├── defense_conversation_guide.md # 答辩全流程对话指南
├── kinetics_model.md             # 发酵动力学模型笔记
├── inference_logic.md            # 推理逻辑详解
├── validation_report.md          # 验证报告
├── README.md                     # 项目说明
│
├── architecture_overview.html    # 架构总览可视化
├── inference_visual.html         # 推理可视化
├── inference_3d.html             # 3D 推理可视化
├── inference_paper.html          # 论文风格推理可视化
├── module_internals.html         # 模块内部可视化
├── linear_algebra_view.html      # 线性代数视角
├── geometry_view.html            # 几何视角
└── tensor_spaces.html            # 张量空间可视化
```

---

## 文件用途说明

### 模型文件

| 文件 | 大小 | 说明 |
|------|------|------|
| `tea_model_v1_2_best.pt` | 128 KB | PyTorch 权重，验证 MAE 最低的 checkpoint。`PhysicsGuidedNN_V12`，约 20,000 参数 |
| `tea_model_v1_2.onnx` | 154 KB | opset 12，固定尺寸 (1,3,224,224)。PT↔ONNX diff=0.0000% |
| `tea_model_v1_2.rknn` | 11 MB | INT8 量化，`w8a8`。**板端推理输出全零，NPU 不支持 unfold 算子** |

### 训练 & 导出

| 文件 | 运行环境 | 说明 |
|------|---------|------|
| `train_v1_2.py` | Windows (CUDA) | 数据加载、模型定义、Huber Loss + AdamW + CosineAnnealing、早停。训练集：batch_01 + batch_17-34，验证集：随机 2 个批次 |
| `export_onnx.py` | VM / Windows | 加载 .pt → 验证前向 → `torch.onnx.export` → ONNX Runtime 比对 |
| `export_rknn_v1_2.py` | VM (conda RKNN-Toolkit2-2.3.2) | ONNX → RKNN。mean=0, std=255（等价 /255）。校准集严格文件名匹对 BGR 通道 |

### 测试 & 演示

| 文件 | 运行环境 | 说明 |
|------|---------|------|
| `demonstrate_onnx.py` | ★ VM / ELF 2 板端 | **答辩演示用**。严格按文件名时间戳匹对 R/G/B，BGR 装配，全量推理 + 按批次汇总。默认跑 batch_01,02,04,06,08,12,14 |
| `test_onnx.py` | VM / 板端 | 单批次测试，每批取第一个 R 样本 |
| `test_v1_2_full.py` | VM / Windows | PyTorch 全批次快速验证 |
| `test_rknn_v1_2.py` | ELF 2 板端 | RKNN 单张/全量验证。文件名匹对。**输出全零，已废弃** |

### 答辩文档

| 文件 | 内容 |
|------|------|
| `defense_algorithm_guide.md` | 完整算法讲解（4 个 Stage + 训练 + 部署 + Q&A） |
| `defense_algorithm_deep_dive.md` | Stage 2 逐句讲解稿（口语版，含评委追问预判） |
| `defense_conversation_guide.md` | 答辩全流程对话指南（开场→算法→部署→结果→Q&A） |
| `kinetics_model.md` | 发酵化学动力学笔记 |

### 可视化

| 文件 | 内容 |
|------|------|
| `architecture_overview.html` | 模型架构总览 |
| `inference_visual.html` | 推理过程可视化 |
| `module_internals.html` | 各模块内部结构 |
| `linear_algebra_view.html` | 线性代数视角 |
| `geometry_view.html` | 几何视角 |
| `tensor_spaces.html` | 张量空间 |

---

## 依赖

```
Python 3.10+
├── torch >= 2.0          # 训练 + 导出
├── onnx                   # ONNX 导出验证
├── onnxruntime            # ONNX CPU 推理（VM + 板端）
├── opencv-python          # 图像读写 + resize
├── numpy                  # 数值计算
├── rknn-toolkit2==2.3.2   # RKNN 转换（仅 VM）
└── rknn-toolkit-lite2     # RKNN 推理（仅 ELF 2 板端，已废弃）
```

---

## 快速开始

### VM 演示（ONNX）

```bash
python ~/v1_2/demonstrate_onnx.py
python ~/v1_2/demonstrate_onnx.py --batches batch_01 batch_04 batch_08
```

### 训练

```bash
python train_v1_2.py     # Windows + CUDA
```

### 导出 ONNX

```bash
python export_onnx.py    # 任意环境
```

### 导出 RKNN（VM）

```bash
conda activate RKNN-Toolkit2-2.3.2
python export_rknn_v1_2.py --onnx tea_model_v1_2.onnx --data ~/tea_sampling --output tea_model_v1_2.rknn
```
