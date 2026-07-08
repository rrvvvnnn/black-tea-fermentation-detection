#!/usr/bin/env python3
"""train_siamese.py — 三路独立分支 + 融合, 对比合成方案的准确率"""

import os, cv2, torch, torch.nn as nn, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

DATA_DIR = "D:/claude/Projects/blacktea/sampling_pictures"
BATCH_SIZE = 16
EPOCHS = 100
LR = 0.005
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_MAP = {"light": 0, "medium": 1, "heavy": 2}
CLASS_NAMES = ["light (轻度)", "medium (中度)", "heavy (重度)"]

print("Device:", DEVICE)

# ---- 1. 数据加载 (与 train.py 完全相同) ----
def load_data(data_dir):
    csv = os.path.join(data_dir, "batch_labels.csv")
    batch_map = {}
    if os.path.exists(csv):
        with open(csv) as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 2: batch_map[p[0].strip()] = p[1].strip()
    else:
        print("ERROR: need", csv); return [], False
    samples = []; is_reg = False
    for bname, lstr in batch_map.items():
        d = os.path.join(data_dir, bname)
        if not os.path.isdir(d): continue
        try: label = float(lstr); is_reg = True
        except:
            label = CLASS_MAP.get(lstr, -1)
            if label < 0: continue
        rfiles = sorted([f for f in os.listdir(d) if f.startswith("R_") and f.endswith(".jpg")])
        for rf in rfiles:
            suf = rf[2:]
            gp = os.path.join(d, "G_" + suf); bp = os.path.join(d, "B_" + suf)
            if os.path.exists(gp) and os.path.exists(bp):
                samples.append((os.path.join(d, rf), gp, bp, label))
        print("  {} ({}): {} groups".format(bname, lstr, len(rfiles)))
    return samples, is_reg

samples, is_reg = load_data(DATA_DIR)
print("Total:", len(samples), "| mode:", "regression" if is_reg else "classification")
if len(samples) == 0: exit(1)
np.random.seed(42); np.random.shuffle(samples)
split = int(0.8 * len(samples))
tr, te = samples[:split], samples[split:]
print("Train:", len(tr), " Test:", len(te))

# ---- 2. Dataset: 每个样本输出三张独立的 1-通道图 ----
class TeaSiameseDataset(Dataset):
    def __init__(self, s, aug=False): self.samples = s; self.aug = aug
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        rp, gp, bp, lbl = self.samples[i]
        r = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
        g = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(bp, cv2.IMREAD_GRAYSCALE)
        if r.ndim == 3: r = r[:,:,0]
        if g.ndim == 3: g = g[:,:,0]
        if b.ndim == 3: b = b[:,:,0]
        r = cv2.resize(r, (224, 224)); g = cv2.resize(g, (224, 224)); b = cv2.resize(b, (224, 224))
        if self.aug:
            if np.random.rand() > 0.5:
                r = cv2.flip(r, 1); g = cv2.flip(g, 1); b = cv2.flip(b, 1)
            alpha = 1.0+0.1*(np.random.rand()-0.5); beta = 10*(np.random.rand()-0.5)
            r = np.clip(r.astype(np.float32)*alpha+beta, 0, 255).astype(np.uint8)
            g = np.clip(g.astype(np.float32)*alpha+beta, 0, 255).astype(np.uint8)
            b = np.clip(b.astype(np.float32)*alpha+beta, 0, 255).astype(np.uint8)
        tr = torch.from_numpy(r).float().unsqueeze(0) / 255.0
        tg = torch.from_numpy(g).float().unsqueeze(0) / 255.0
        tb = torch.from_numpy(b).float().unsqueeze(0) / 255.0
        if is_reg: return tr, tg, tb, torch.tensor(lbl, dtype=torch.float)
        return tr, tg, tb, torch.tensor(int(lbl), dtype=torch.long)

tl = DataLoader(TeaSiameseDataset(tr, True), batch_size=BATCH_SIZE, shuffle=True)
vl = DataLoader(TeaSiameseDataset(te), batch_size=BATCH_SIZE)

# ---- 3. Siamese 模型: 三路独立分支 + 融合 ----
class ConvBranch(nn.Module):
    """单通道特征提取器 (1→16→32→64→128) — 加深一层"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
            nn.Conv2d(16, 16, 3, 2, 1, groups=16, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
            nn.Conv2d(16, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU6(),
            nn.Conv2d(32, 32, 3, 2, 1, groups=32, bias=False), nn.BatchNorm2d(32), nn.ReLU6(),
            nn.Conv2d(32, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU6(),
            nn.Conv2d(64, 64, 3, 2, 1, groups=64, bias=False), nn.BatchNorm2d(64), nn.ReLU6(),
            nn.Conv2d(64, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU6(),
        )
    def forward(self, x): return self.net(x)

class TeaSiamese(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch_r = ConvBranch()
        self.branch_g = ConvBranch()
        self.branch_b = ConvBranch()
        # SE 注意力 (384 = 128×3)
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc = nn.Sequential(nn.Linear(384, 96), nn.ReLU6(), nn.Linear(96, 384), nn.Sigmoid())
        self.pool_h = nn.AdaptiveAvgPool2d((1, 14))
        self.conv1d = nn.Conv1d(384, 96, 3, padding=1)
        self.relu1d = nn.ReLU6()
        self.pool_1d = nn.AdaptiveAvgPool1d(1)
        if is_reg:
            self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU6(), nn.Dropout(0.3), nn.Linear(32, 1), nn.Sigmoid())
        else:
            self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU6(), nn.Dropout(0.3), nn.Linear(32, 3))

    def forward(self, r, g, b):
        xr = self.branch_r(r); xg = self.branch_g(g); xb = self.branch_b(b)
        x = torch.cat([xr, xg, xb], dim=1)  # (B, 384, 14, 14)
        B, C, _, _ = x.shape
        se = self.se_pool(x).view(B, C); se = self.se_fc(se).view(B, C, 1, 1); x = x * se.expand_as(x)
        x = self.pool_h(x).squeeze(2); x = self.conv1d(x); x = self.relu1d(x)
        x = self.pool_1d(x).squeeze(2); return self.head(x)

model = TeaSiamese().to(DEVICE)
n = sum(p.numel() for p in model.parameters())
print("Siamese Params:", n, "({:.1f} KB)".format(n*4/1024))

# ---- 4. 训练 ----
crit = nn.MSELoss() if is_reg else nn.CrossEntropyLoss(label_smoothing=0.1)
opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

print("Training", EPOCHS, "epochs...")
best = float("inf") if is_reg else 0
for epoch in range(1, EPOCHS+1):
    model.train(); tl_sum = 0
    for r, g, b, yb in tl:
        r, g, b = r.to(DEVICE), g.to(DEVICE), b.to(DEVICE)
        if is_reg: yb = yb.to(DEVICE).float() / 100.0
        else: yb = yb.to(DEVICE)
        pr = model(r, g, b); loss = crit(pr, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        tl_sum += loss.item()
    sch.step(); el = tl_sum / len(tl)
    if epoch % 10 == 0 or epoch > EPOCHS-10:
        model.eval()
        if is_reg:
            se, n2 = 0.0, 0
            with torch.no_grad():
                for r, g, b, yb in vl:
                    r, g, b = r.to(DEVICE), g.to(DEVICE), b.to(DEVICE)
                    yb = yb.float().to(DEVICE) / 100.0
                    se += (model(r,g,b) - yb).abs().sum().item(); n2 += yb.size(0)
            mae = se / n2 * 100
            if mae < best: best = mae; torch.save(model.state_dict(), os.path.join(os.path.dirname(DATA_DIR), "tea_model_siamese_best.pt"))
            print("  {:3d} | loss={:.4f} | MAE={:.1f}%".format(epoch, el, mae))
        else:
            cor, n2 = 0, 0
            with torch.no_grad():
                for r, g, b, yb in vl:
                    r, g, b = r.to(DEVICE), g.to(DEVICE), b.to(DEVICE); yb = yb.to(DEVICE)
                    cor += (model(r,g,b).argmax(1)==yb).sum().item(); n2 += yb.size(0)
            acc = cor / n2
            if acc > best: best = acc; torch.save(model.state_dict(), os.path.join(os.path.dirname(DATA_DIR), "tea_model_siamese_best.pt"))
            print("  {:3d} | loss={:.4f} | acc={:.2%}".format(epoch, el, acc))

# 最终评估 (与 train.py 一致)
sp = os.path.join(os.path.dirname(DATA_DIR), "tea_model_siamese_best.pt")
model.load_state_dict(torch.load(sp))
model.eval()
if is_reg:
    preds, trues = [], []
    with torch.no_grad():
        for r, g, b, yb in vl:
            r, g, b = r.to(DEVICE), g.to(DEVICE), b.to(DEVICE)
            preds.extend((model(r,g,b)*100.0).cpu().numpy().flatten().tolist())
            trues.extend(yb.float().numpy().tolist())
    errs = np.abs(np.array(preds) - np.array(trues))
    print(""); print("="*50)
    print("Siamese Regression Results"); print("="*50)
    print("  MAE: {:.1f}%".format(np.mean(errs)))
    print("  RMSE: {:.1f}%".format(np.sqrt(np.mean(errs**2))))
    print("  R = {:.3f}".format(np.corrcoef(trues, preds)[0,1]))
    print("="*50)
else:
    preds, trues = [], []
    with torch.no_grad():
        for r, g, b, yb in vl:
            r, g, b = r.to(DEVICE), g.to(DEVICE), b.to(DEVICE); yb = yb.to(DEVICE)
            preds.extend(model(r,g,b).argmax(1).cpu().numpy()); trues.extend(yb.cpu().numpy())
    cm = np.zeros((3,3), dtype=int)
    for t,p in zip(trues, preds): cm[t,p] += 1
    print(""); print("="*50); print("Siamese Confusion Matrix"); print("="*50)
    print("           {:>8} {:>8} {:>8}".format("light","medium","heavy"))
    for i,nm in enumerate(CLASS_NAMES):
        print("{}  {:8d} {:8d} {:8d}".format(nm, cm[i,0], cm[i,1], cm[i,2]))
