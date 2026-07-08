#!/usr/bin/env python3
"""predict.py — 用训练好的 .pt 模型预测发酵百分比（支持PhysicsGuidedNN/+TeaCNN）"""

import os, sys, argparse, glob
import cv2, torch, torch.nn as nn
import numpy as np

# ---- 模型定义 ----
class DSConv(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ic, ic, 3, s, 1, groups=ic, bias=False)
        self.pw = nn.Conv2d(ic, oc, 1, bias=False)
        self.bn = nn.BatchNorm2d(oc); self.relu = nn.ReLU6()
    def forward(self, x): return self.relu(self.bn(self.pw(self.dw(x))))

class PhysicsGuidedNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(nn.Conv2d(3,16,3,2,1,bias=False), nn.BatchNorm2d(16), nn.ReLU6(), DSConv(16,32,2), DSConv(32,64,2))
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc = nn.Sequential(nn.Linear(64,16), nn.ReLU6(), nn.Linear(16,64), nn.Sigmoid())
        self.pool_h = nn.AdaptiveAvgPool2d((1,28)); self.conv1d = nn.Conv1d(64,32,3,padding=1)
        self.relu1d = nn.ReLU6(); self.pool_1d = nn.AdaptiveAvgPool1d(1)
        self.head_rg = nn.Linear(32, 1); self.head_g = nn.Linear(32, 1)
        self.head_bg = nn.Linear(32, 1)
        self.wr = nn.Parameter(torch.tensor(0.768))
        self.wg = nn.Parameter(torch.tensor(0.098))
        self.wb = nn.Parameter(torch.tensor(0.135))
        self.fbias = nn.Parameter(torch.tensor(-0.036))
    def forward(self, x):
        x = self.stage1(x); b,c,_,_ = x.shape
        se = self.se_pool(x).view(b,c)
        se = self.se_fc(se).view(b,c,1,1); x = x * se.expand_as(x)
        x = self.pool_h(x).squeeze(2); x = self.conv1d(x); x = self.relu1d(x)
        x = self.pool_1d(x).squeeze(2)
        p_rg = self.head_rg(x); p_g = self.head_g(x); p_bg = self.head_bg(x)
        return (torch.relu(self.wr) * p_rg + torch.relu(self.wg) * p_g + torch.relu(self.wb) * p_bg + self.fbias)

class TeaCNNRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(nn.Conv2d(3,16,3,2,1,bias=False), nn.BatchNorm2d(16), nn.ReLU6(), DSConv(16,32,2), DSConv(32,64,2), DSConv(64,128,2))
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc = nn.Sequential(nn.Linear(128,32), nn.ReLU6(), nn.Linear(32,128), nn.Sigmoid())
        self.pool_h = nn.AdaptiveAvgPool2d((1,14)); self.conv1d = nn.Conv1d(128,64,3,padding=1)
        self.relu1d = nn.ReLU6(); self.pool_1d = nn.AdaptiveAvgPool1d(1)
        self.reg = nn.Sequential(nn.Linear(64,32), nn.ReLU6(), nn.Dropout(0.3), nn.Linear(32,1), nn.Sigmoid())
    def forward(self, x):
        x = self.stage1(x); b,c,_,_ = x.shape
        se = self.se_pool(x).view(b,c)
        se = self.se_fc(se).view(b,c,1,1); x = x * se.expand_as(x)
        x = self.pool_h(x).squeeze(2); x = self.conv1d(x); x = self.relu1d(x)
        x = self.pool_1d(x).squeeze(2); return self.reg(x) * 100.0

# ---- 数据预处理 ----
def build_tensor(r_path, g_path, b_path, target=224):
    r = cv2.imread(r_path); g = cv2.imread(g_path); b = cv2.imread(b_path)
    if r is None or g is None or b is None: return None
    h, w = r.shape[:2]; ms = np.zeros((h, w, 3), dtype=np.uint8)
    def ch(img, idx): return img[:,:,idx] if img.ndim==3 else img
    ms[:,:,0] = ch(b, 0); ms[:,:,1] = ch(g, 1); ms[:,:,2] = ch(r, 2)
    ms = cv2.resize(ms, (target, target))
    return torch.from_numpy(ms).permute(2,0,1).float().unsqueeze(0) / 255.0

def load_model(model_path, device):
    state = torch.load(model_path, map_location=device, weights_only=True)
    # 自动检测模型类型
    if "head_rg.weight" in state:  # PhysicsGuidedNN
        model = PhysicsGuidedNN(); mtype = "nn"
    elif "reg.4.weight" in state:   # TeaCNNRegressor
        model = TeaCNNRegressor(); mtype = "cnn"
    else:
        print("[ERR] Unknown model format"); sys.exit(1)
    model.load_state_dict(state, strict=False)
    model.to(device); model.eval()
    return model, mtype

def predict_one(model, mtype, rp, gp, bp, device):
    t = build_tensor(rp, gp, bp)
    if t is None: return None
    with torch.no_grad():
        out = model(t.to(device))
    if mtype == "nn":
        pct = float(out.item() * 100.0)  # [0,1] -> %
    else:
        pct = float(out.item())  # already in %
    return {"percent": round(pct, 1)}

# ---- 主程序 ----
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tea Fermentation NN Predictor")
    ap.add_argument("--model", required=True, help=".pt model file")
    ap.add_argument("--r", default=None); ap.add_argument("--g", default=None)
    ap.add_argument("--b", default=None)
    ap.add_argument("--dir", default=None, help="Batch prediction: folder with R_/G_/B_ files")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    dv = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device:", dv)
    model, mtype = load_model(args.model, dv)
    print("Model type:", mtype)

    if args.r and args.g and args.b:
        r = predict_one(model, mtype, args.r, args.g, args.b, dv)
        if r is None: print("[ERR] Cannot read images"); sys.exit(1)
        print("\n" + "=" * 50)
        print("  NN PREDICTION")
        print("=" * 50)
        print("  R: {}".format(args.r))
        print("  G: {}".format(args.g))
        print("  B: {}".format(args.b))
        print("  " + "-" * 40)
        print("  Fermentation:  {:.1f}%".format(r["percent"]))
        if r["percent"] < 20: verdict = "FRESH (no fermentation)"
        elif r["percent"] < 40: verdict = "LIGHT fermentation"
        elif r["percent"] < 70: verdict = "MEDIUM fermentation"
        elif r["percent"] < 90: verdict = "HEAVY fermentation"
        else: verdict = "FULLY fermented"
        print("  Status:  {}".format(verdict))
        print("=" * 50)

    elif args.dir:
        pairs = []
        for root, dirs, files in os.walk(args.dir):
            for rf in [f for f in files if f.startswith("R_") and f.endswith(".jpg")]:
                suf = rf[2:]
                gp = os.path.join(root, "G_"+suf); bp = os.path.join(root, "B_"+suf)
                if os.path.exists(gp) and os.path.exists(bp):
                    pairs.append((os.path.join(root, rf), gp, bp, suf))
        print("Found {} R/G/B pairs".format(len(pairs)))
        if not pairs: print("[ERR] No pairs found"); sys.exit(1)
        results = []
        for rp, gp, bp, suf in pairs:
            r = predict_one(model, mtype, rp, gp, bp, dv)
            if r: results.append((suf, r))
        print("\n" + "=" * 60)
        print("  BATCH NN PREDICTION — {} samples".format(len(results)))
        print("=" * 60)
        for suf, r in results:
            print("  {}  ->  {:.1f}%".format(suf[:50], r["percent"]))
        pcts = [rr["percent"] for _, rr in results]
        if pcts:
            print("  " + "-" * 50)
            print("  Mean: {:.1f}%  Std: {:.1f}%  Min: {:.1f}%  Max: {:.1f}%".format(
                np.mean(pcts), np.std(pcts), np.min(pcts), np.max(pcts)))
        print("=" * 60)
    else:
        print("Usage: python predict.py --model X.pt --r R.jpg --g G.jpg --b B.jpg")
        print("   or: python predict.py --model X.pt --dir sampling_pictures/")