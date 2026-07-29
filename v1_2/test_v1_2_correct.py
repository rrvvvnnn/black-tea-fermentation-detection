#!/usr/bin/env python3
"""test_v1_2_correct.py — 用训练脚本完全相同的模型类测试"""
import torch, cv2, numpy as np, torch.nn as nn, os, sys

# ── 直接从 train_v1_2.py 导入模型类和权重 ──
sys.path.insert(0, 'D:/claude/Projects/blacktea')
from train_v1_2 import PhysicsGuidedNN_V12

model = PhysicsGuidedNN_V12().eval()
sd = torch.load('v1_2/tea_model_v1_2_best.pt', map_location='cpu', weights_only=True)

# 检查 key 是否完全匹配
model_keys = set(dict(model.named_parameters()).keys())
sd_keys = set(sd.keys())
missing = model_keys - sd_keys
unexpected = sd_keys - model_keys
print(f"Missing from checkpoint: {missing}")
print(f"Unexpected in checkpoint: {unexpected}")
print(f"Match: {len(model_keys & sd_keys)}/{len(model_keys)} keys")

model.load_state_dict(sd, strict=True)
print("Model loaded (strict=True) ✓")

# ── 全批次测试 ──
DATA = 'tea_sampling'
labels = {}
with open(os.path.join(DATA, 'batch_labels.csv')) as f:
    for line in f:
        p = line.strip().split(',')
        if len(p) >= 2: labels[p[0].strip()] = float(p[1].strip())

print(f"\n{'Batch':>12}  {'Label':>6}  {'Pred':>8}")
print('-'*32)
for bn in sorted(os.listdir(DATA), key=lambda x: int(x.split('_')[1]) if '_' in x and x.split('_')[1].isdigit() else 0):
    if not bn.startswith('batch_'): continue
    d = os.path.join(DATA, bn)
    if not os.path.isdir(d): continue
    rfiles = sorted([f for f in os.listdir(d) if f.startswith('R_')])[:1]
    if not rfiles: continue
    fn = rfiles[0]; suf = fn[2:]; gp = os.path.join(d, 'G_'+suf); bp = os.path.join(d, 'B_'+suf)
    r = cv2.imread(os.path.join(d, fn)); g = cv2.imread(gp); b = cv2.imread(bp)
    if r is None: print(f'{bn:>12}  NO FILE'); continue
    h, w = r.shape[:2]; ms = np.zeros((h, w, 3), dtype=np.uint8)
    ms[:,:,0] = b[:,:,0]; ms[:,:,1] = g[:,:,1]; ms[:,:,2] = r[:,:,2]
    ms = cv2.resize(ms, (224, 224)).astype(np.float32) / 255.0
    t = torch.from_numpy(ms).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad(): p = float(model(t)[0, 0]) * 100
    lbl = labels.get(bn, -1)
    ls = f'{lbl:.0f}%' if lbl >= 0 else '?'
    print(f'{bn:>12}  {ls:>6}  {p:>7.1f}%')
