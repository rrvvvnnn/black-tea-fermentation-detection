#!/usr/bin/env python3
"""convert_to_rknn.py — clean, single-pass conversion w8a8"""
import os, sys, argparse, cv2, numpy as np
import torch, torch.nn as nn

class DSConv(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ic, ic, 3, s, 1, groups=ic, bias=False)
        self.pw = nn.Conv2d(ic, oc, 1, bias=False)
        self.bn, self.relu = nn.BatchNorm2d(oc), nn.ReLU6()
    def forward(self, x): return self.relu(self.bn(self.pw(self.dw(x))))

class PhysicsGuidedNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(nn.Conv2d(3,16,3,2,1,bias=False), nn.BatchNorm2d(16), nn.ReLU6(), DSConv(16,32,2), DSConv(32,64,2))
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc = nn.Sequential(nn.Linear(64,16), nn.ReLU6(), nn.Linear(16,64), nn.Sigmoid())
        self.pool_h = nn.AdaptiveAvgPool2d((1,28))
        self.conv1d = nn.Conv1d(64,32,3,padding=1)
        self.relu1d = nn.ReLU6()
        self.pool_1d = nn.AdaptiveAvgPool1d(1)
        self.head_rg = nn.Linear(32, 1)
        self.head_g  = nn.Linear(32, 1)
        self.head_bg = nn.Linear(32, 1)
        self.wr   = nn.Parameter(torch.tensor(0.768))
        self.wg   = nn.Parameter(torch.tensor(0.098))
        self.wb   = nn.Parameter(torch.tensor(0.135))
        self.fbias = nn.Parameter(torch.tensor(-0.036))
    def forward(self, x):
        x = self.stage1(x); b,c,_,_ = x.shape
        se = self.se_pool(x).view(b,c)
        se = self.se_fc(se).view(b,c,1,1); x = x * se.expand_as(x)
        x = self.pool_h(x).squeeze(2); x = self.conv1d(x); x = self.relu1d(x)
        x = self.pool_1d(x).squeeze(2)
        p_rg = self.head_rg(x); p_g = self.head_g(x); p_bg = self.head_bg(x)
        return torch.relu(self.wr)*p_rg + torch.relu(self.wg)*p_g + torch.relu(self.wb)*p_bg + self.fbias

def build_calib_txt(data_dir, out_dir="/tmp/calib", N=60):
    pairs = []
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if not (f.startswith("R_") and f.endswith(".jpg")): continue
            suf = f[2:]
            gp = os.path.join(root, "G_"+suf)
            bp = os.path.join(root, "B_"+suf)
            rp = os.path.join(root, f)
            if os.path.isfile(gp) and os.path.isfile(bp):
                pairs.append((rp, gp, bp))
    if not pairs: return None
    np.random.seed(42); idx = np.random.choice(len(pairs), min(N, len(pairs)), replace=False)
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    for k, i in enumerate(idx):
        rp, gp, bp = pairs[i]
        r, g, b = cv2.imread(rp), cv2.imread(gp), cv2.imread(bp)
        if r is None or g is None or b is None: continue
        h, w = r.shape[:2]
        # build 3-chan uint8 multi-spectral image (pixel in [0,255])
        ms = np.zeros((h, w, 3), dtype=np.uint8)
        def ch(img, idx): return img[:,:,idx] if img.ndim==3 else img
        ms[:,:,0] = ch(b, 0); ms[:,:,1] = ch(g, 1); ms[:,:,2] = ch(r, 2)
        ms = cv2.resize(ms, (224, 224))
        p = os.path.join(out_dir, "c{:04d}.jpg".format(k))
        cv2.imwrite(p, ms)
        lines.append(p)
    if not lines: return None
    fp = os.path.join(out_dir, "calib.txt")
    with open(fp, "w") as f: f.write("\n".join(lines))
    print("       Calib: {} images -> {}".format(len(lines), fp))
    return fp

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", default="tea_model.rknn")
    args = ap.parse_args()

    from rknn.api import RKNN

    model = PhysicsGuidedNN()
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True), strict=False)
    model.eval()
    print("[1/4] PyTorch loaded")

    dummy = torch.randn(1, 3, 224, 224)
    onnx_path = args.output.replace(".rknn", ".onnx")
    torch.onnx.export(model, dummy, onnx_path, input_names=["input"], output_names=["output"], opset_version=12)
    print("[2/4] ONNX:", onnx_path)

    rk = RKNN()
    rk.config(mean_values=[[0,0,0]], std_values=[[255,255,255]],
              target_platform="rk3588", quantized_dtype="w8a8")
    if rk.load_onnx(model=onnx_path) != 0: print("[ERR] load_onnx"); sys.exit(1)
    print("[3/4] ONNX loaded")

    calib_txt = build_calib_txt(args.data)
    if calib_txt:
        ret = rk.build(do_quantization=True, dataset=calib_txt)
    else:
        ret = rk.build(do_quantization=True)
   