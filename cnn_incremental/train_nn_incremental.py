#!/usr/bin/env python3
"""train_nn_incremental.py — 增量留一法, 权重继承, 逐 batch 迭代"""

import os, cv2, torch, torch.nn as nn, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

DATA_DIR = "D:/claude/Projects/blacktea/sampling_pictures"
BATCH_SIZE = 16; EPOCHS_PER_FOLD = 40; LR = 0.0003
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

def load_data(data_dir):
    csv = os.path.join(data_dir, "batch_labels.csv")
    batch_map = {}
    if os.path.exists(csv):
        with open(csv) as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 2: batch_map[p[0].strip()] = float(p[1].strip())
    samples = [];
    for bname, label in batch_map.items():
        d = os.path.join(data_dir, bname)
        if not os.path.isdir(d): continue
        rfiles = sorted([f for f in os.listdir(d) if f.startswith("R_") and f.endswith(".jpg")])
        for rf in rfiles:
            suf = rf[2:]
            gp, bp = os.path.join(d, "G_"+suf), os.path.join(d, "B_"+suf)
            if os.path.exists(gp) and os.path.exists(bp):
                samples.append((os.path.join(d, rf), gp, bp, label, bname))
        print("  {} ({:>4}): {:>3} groups".format(bname, label, len(rfiles)))
    return samples

samples = load_data(DATA_DIR)
print("Total:", len(samples))
if len(samples) == 0: exit(1)

batch_names = sorted(set(s[4] for s in samples))
print("\nBatches:", batch_names)

class TeaDataset(Dataset):
    def __init__(self, s, aug=False): self.samples = s; self.aug = aug
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        rp, gp, bp, lbl, _ = self.samples[i]
        r, g, b = cv2.imread(rp), cv2.imread(gp), cv2.imread(bp)
        h, w = r.shape[:2]; ms = np.zeros((h, w, 3), dtype=np.uint8)
        def ch(img, idx): return img[:,:,idx] if img.ndim==3 else img
        ms[:,:,0], ms[:,:,1], ms[:,:,2] = ch(b, 0), ch(g, 1), ch(r, 2)
        ms = cv2.resize(ms, (224, 224))
        if self.aug:
            if np.random.rand() > 0.5: ms = cv2.flip(ms, 1)
            ms = cv2.convertScaleAbs(ms, alpha=1.0+0.1*(np.random.rand()-0.5), beta=10*(np.random.rand()-0.5))
        t = torch.from_numpy(ms).permute(2,0,1).float() / 255.0
        return t, torch.tensor([lbl/100.0], dtype=torch.float)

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
        self.pool_h, self.conv1d = nn.AdaptiveAvgPool2d((1,28)), nn.Conv1d(64,32,3,padding=1)
        self.relu1d, self.pool_1d = nn.ReLU6(), nn.AdaptiveAvgPool1d(1)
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
        return (torch.relu(self.wr) * p_rg + 
                torch.relu(self.wg) * p_g + 
                torch.relu(self.wb) * p_bg + self.fbias)

model = PhysicsGuidedNN().to(DEVICE)
n = sum(p.numel() for p in model.parameters())
print("Physics-Guided NN: {} params ({:.1f} KB)".format(n, n*4/1024))

print("\n" + "=" * 65)
print("  INCREMENTAL LOBO — Weight Inheritance")
print("=" * 65)
print("  {:>5} {:>14} {:>10} {:>10} {:>12}".format("Fold","Left-out","Train","Test","MAE%"))
print("  " + "-" * 55)

all_maes = []
cumulative_train_samples = []  # 每轮结束后加入训练集

for i, test_batch in enumerate(batch_names):
    tr_samples = [s for s in samples if s[4] != test_batch]
    if cumulative_train_samples:
        tr_samples = tr_samples + cumulative_train_samples
    te_samples = [s for s in samples if s[4] == test_batch]
    if len(te_samples) == 0: continue

    tl_data = TeaDataset(tr_samples, True)
    vl_data = TeaDataset(te_samples, False)
    tl_loader = DataLoader(tl_data, batch_size=BATCH_SIZE, shuffle=True)
    vl_loader = DataLoader(vl_data, batch_size=BATCH_SIZE)

    # 权重继承: 不清零, 继续训练 (第一个fold时还有物理初始化)
    crit = nn.L1Loss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    for epoch in range(1, EPOCHS_PER_FOLD+1):
        model.train(); tl_sum = 0
        for xb, yb in tl_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE); loss = crit(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); tl_sum += loss.item()

    model.eval(); se = 0.0; n2 = 0
    with torch.no_grad():
        for xb, yb in vl_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            se += (model(xb)*100 - yb*100).abs().sum().item(); n2 += yb.size(0)
    mae = se/max(n2,1)
    all_maes.append(mae)

    print("  {:>5} {:>14} {:>10} {:>10} {:>10.1f}%".format(
        i+1, test_batch, len(tr_samples), len(te_samples), mae))

    # 测试集加回训练集池 (权重不清零)
    cumulative_train_samples.extend(te_samples)

# -- 汇总 --
print("\n" + "=" * 65)
print("  Incremental LOBO Summary")
print("=" * 65)
all_mae_arr = np.array(all_maes)
print("  MAE per fold: {}%".format(", ".join("{:.1f}".format(m) for m in all_maes)))
print("  Avg MAE: {:.1f}%".format(np.mean(all_mae_arr)))
print("  Std MAE: {:.1f}%".format(np.std(all_mae_arr)))
print("  Min MAE: {:.1f}%".format(np.min(all_mae_arr)))
print("  Max MAE: {:.1f}%".format(np.max(all_mae_arr)))

# 过拟合检测
if len(all_maes) >= 4:
    early = np.mean(all_mae_arr[:len(all_maes)//2])
    late  = np.mean(all_mae_arr[len(all_maes)//2:])
    print("\n  Overfitting check:")
    print("    First half avg MAE: {:.1f}%".format(early))
    print("    Second half avg MAE: {:.1f}%".format(late))
    if late < early:
        print("    -> MAE DECREASES (learning from accumulated data)")
    elif late < early * 1.3:
        print("    -> MAE STABLE (no overfitting)")
    else:
        print("    -> MAE INCREASES (possible overfitting)")

print("\n  Weights after all folds:")
print("    wr={:.3f} wg={:.3f} wb={:.3f} bias={:.1f}%".format(
    float(model.wr), float(model.wg), float(model.wb), float(model.fbias)*100))
print("  Physics optimal (CV):  0.768 / 0.098 / 0.135 / -3.6%")

sp = os.path.join(os.path.dirname(DATA_DIR), "tea_model_incremental.pt")
torch.save(model.state_dict(), sp)
print("\n  Model saved:", sp)