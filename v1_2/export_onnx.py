#!/usr/bin/env python3
"""
export_onnx.py — 将 V1_2 PyTorch 模型导出为 ONNX
依赖: torch, onnx (pip install onnx --break-system-packages)
运行: python export_onnx.py
"""

import torch
import torch.nn as nn
import sys, os

# ═══ 模型定义 (与 train_v1_2.py 完全一致) ═══
class DSConv(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ic, ic, 3, s, 1, groups=ic, bias=False)
        self.pw = nn.Conv2d(ic, oc, 1, bias=False)
        self.bn = nn.BatchNorm2d(oc)
        self.relu = nn.ReLU6()
    def forward(self, x):
        return self.relu(self.bn(self.pw(self.dw(x))))

class PhysicsGuidedNN_V12(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
            DSConv(16, 32, 2), DSConv(32, 64, 2))

        self.patch_cls_5 = nn.Sequential(nn.Linear(128, 32), nn.ReLU6(), nn.Linear(32, 3))
        self.patch_cls_7 = nn.Sequential(nn.Linear(128, 32), nn.ReLU6(), nn.Linear(32, 3))
        self.patch_cls_9 = nn.Sequential(nn.Linear(128, 32), nn.ReLU6(), nn.Linear(32, 3))

        self.continuity_conv = nn.Conv2d(3, 3, 3, padding=1, bias=False)

        self.stem_enc = nn.Linear(64, 8)
        self.leaf_enc = nn.Linear(64, 8)

        self.se_fc = nn.Sequential(
            nn.Linear(82, 20), nn.ReLU6(), nn.Dropout(0.2),
            nn.Linear(20, 82), nn.Sigmoid())

        self.pool_h = nn.AdaptiveAvgPool2d((1, 28))
        self.conv1d = nn.Conv1d(64, 32, 3, padding=1)
        self.relu1d = nn.ReLU6()
        self.pool_1d = nn.AdaptiveAvgPool1d(1)

        self.head_rg = nn.Linear(32, 1)
        self.head_g = nn.Linear(32, 1)
        self.head_bg = nn.Linear(32, 1)
        self.wr = nn.Parameter(torch.tensor(0.768))
        self.wg = nn.Parameter(torch.tensor(0.098))
        self.wb = nn.Parameter(torch.tensor(0.135))
        self.fbias = nn.Parameter(torch.tensor(-0.036))

    def _extract_patches(self, x, grid_size, cls_net):
        B, C, H, W = x.shape
        patch_size = H // grid_size
        x_p = x.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        x_p = x_p.permute(0, 2, 3, 1, 4, 5)
        x_p = x_p.reshape(B, grid_size*grid_size, C, patch_size*patch_size)
        p_mean = x_p.mean(dim=3)
        p_std  = x_p.std(dim=3)  # 默认 unbiased=True, 与训练代码一致
        p_feat = torch.cat([p_mean, p_std], dim=2)
        p_type = cls_net(p_feat)
        return p_type, p_mean, grid_size

    def forward(self, x):
        x = self.stage1(x)                                          # (B, 64, 28, 28)
        B = x.shape[0]

        p5, m5, _ = self._extract_patches(x, 5, self.patch_cls_5)
        p7, m7, _ = self._extract_patches(x, 7, self.patch_cls_7)
        p9, m9, _ = self._extract_patches(x, 9, self.patch_cls_9)

        p7_grid = p7.view(B, 7, 7, 3).permute(0, 3, 1, 2)
        p7_cont = self.continuity_conv(p7_grid)
        p7_cont = p7_cont.permute(0, 2, 3, 1).reshape(B, 49, 3)
        p7_final = torch.softmax(p7_cont, dim=2)

        p5_upsampled = p5.view(B, 5, 5, 3).permute(0, 3, 1, 2)
        p5_upsampled = nn.functional.interpolate(p5_upsampled, size=(7,7), mode='nearest')
        p5_upsampled = p5_upsampled.permute(0, 2, 3, 1).reshape(B, 49, 3)

        p9_downsampled = p9.view(B, 9, 9, 3).permute(0, 3, 1, 2)
        # ONNX opset 12 不支持 adaptive_avg_pool2d(size 非整除), 用 interpolate(mode='area') 等价替代
        p9_downsampled = nn.functional.interpolate(p9_downsampled, size=(7, 7), mode='area')
        p9_downsampled = p9_downsampled.permute(0, 2, 3, 1).reshape(B, 49, 3)

        ptype = 0.5 * p7_final + 0.25 * torch.softmax(p5_upsampled, dim=2) + \
                0.25 * torch.softmax(p9_downsampled, dim=2)

        tray_w = ptype[:,:,0:1]; stem_w = ptype[:,:,1:2]; leaf_w = ptype[:,:,2:3]

        w_total = stem_w*0.7 + leaf_w*1.0
        w_total = w_total / w_total.sum(dim=1, keepdim=True).clamp(min=1e-8)
        feat_att = (m7 * w_total).sum(dim=1)

        w_stem = stem_w / stem_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        w_leaf = leaf_w / leaf_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        stem_f = self.stem_enc((m7 * w_stem).sum(dim=1))
        leaf_f = self.leaf_enc((m7 * w_leaf).sum(dim=1))
        prop_s = stem_w.mean(dim=1); prop_l = leaf_w.mean(dim=1)

        se_in = torch.cat([feat_att, stem_f, leaf_f, prop_s, prop_l], dim=1)
        se_w = self.se_fc(se_in)
        se_feat = se_in * se_w

        x_se = x * se_w[:,:64].view(B,64,1,1)
        x_1d = self.pool_h(x_se).squeeze(2)
        x_1d = self.conv1d(x_1d)
        x_1d = self.relu1d(x_1d)
        x_1d = self.pool_1d(x_1d).squeeze(2)

        p_rg = self.head_rg(x_1d); p_g = self.head_g(x_1d); p_bg = self.head_bg(x_1d)
        return (torch.relu(self.wr)*p_rg + torch.relu(self.wg)*p_g + torch.relu(self.wb)*p_bg + self.fbias)


# ═══ 主流程 ═══
if __name__ == "__main__":
    DEVICE = "cpu"
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    # 1. 加载模型权重
    pt_path = os.path.join(SCRIPT_DIR, "tea_model_v1_2_best.pt")
    if not os.path.exists(pt_path):
        # 如果脚本不在 v1_2 目录，尝试相对路径
        pt_path = "v1_2/tea_model_v1_2_best.pt"
    print(f"Loading: {pt_path}")

    model = PhysicsGuidedNN_V12().eval()
    sd = torch.load(pt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(sd, strict=True)
    print(f"Model loaded. Params: {sum(p.numel() for p in model.parameters()):,}")

    # 2. 跑一次前向验证
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out_pt = model(dummy)
    print(f"PyTorch output (dummy): {out_pt.item():.6f}")

    # 3. 导出 ONNX
    onnx_path = os.path.join(SCRIPT_DIR, "tea_model_v1_2.onnx")
    if not os.path.isdir(os.path.dirname(onnx_path)):
        onnx_path = "tea_model_v1_2.onnx"

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        opset_version=12,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=None,  # 固定尺寸，RKNN 部署要求
        export_params=True,
        do_constant_folding=True,
    )
    print(f"ONNX exported: {onnx_path}")

    # 4. 验证 ONNX
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model check: PASSED ✓")
    except ImportError:
        print("Warning: onnx not installed, skipping validation. Install with: pip install onnx --break-system-packages")

    # 5. ONNX Runtime 推理验证
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        out_onnx = sess.run(None, {'input': dummy.numpy()})[0]
        diff = abs(float(out_onnx[0,0]) - out_pt.item())
        print(f"ONNX output (dummy):  {float(out_onnx[0,0]):.6f}")
        print(f"Diff PT vs ONNX:     {diff:.2e} (should be < 1e-5)")
        if diff < 1e-4:
            print("PT ↔ ONNX consistency: PASSED ✓")
        else:
            print(f"Warning: Large difference ({diff:.2e}) — check model export")
    except ImportError:
        print("Warning: onnxruntime not installed, skipping inference check.")
        print("Install with: pip install onnxruntime --break-system-packages")

    print(f"\nDone. ONNX saved to: {os.path.abspath(onnx_path)}")
