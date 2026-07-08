#!/usr/bin/env python3
"""train.py - 加 MAPE 相对误差"""

import os, cv2, torch, torch.nn as nn, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

DATA_DIR = "D:/claude/Projects/blacktea/sampling_pictures"
BATCH_SIZE = 16; EPOCHS = 120; LR = 0.0005
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_MAP = {"light": 0, "medium": 1, "heavy": 2}

print("Device:", DEVICE)

# ── 数据加载（同前） ──
def load_data(data_dir):
    csv = os.path.join(data_dir, "batch_labels.csv")
    batch_map = {}
    if os.path.exists(csv):
        with open(csv) as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 2: batch_map[p[0].strip()] = p[1].strip()
    else: print("ERROR: need", csv); return [], False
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
            gp, bp = os.path.join(d, "G_" + suf), os.path.join(d, "B_" + suf)
            if os.path.exists(gp) and os.path.exists(bp):
                samples.append((os.path.join(d, rf), gp, bp, label, bname))
        print("  {} ({:>4}): {:>3} groups".format(bname, lstr, len(rfiles)))
    return samples, is_reg

samples, is_reg = load_data(DATA_DIR)
print("Total:", len(samples))
if len(samples) == 0: exit(1)

batch_names = sorted(set(s[4] for s in samples))
np.random.seed(42); np.random.shuffle(batch_names)
test_batches = set(batch_names[-2:])
tr_smp = [s for s in samples if s[4] not in test_batches]
te_smp = [s for s in samples if s[4] in test_batches]
print("Train:", len(tr_smp), " Test:", len(te_smp))
print("Test batches:", sorted(test_batches))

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

tl = DataLoader(TeaDataset(tr_smp, True), batch_size=BATCH_SIZE, shuffle=True)
vl = DataLoader(TeaDataset(te_smp), batch_size=BATCH_SIZE)

class DSConv(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ic, ic, 3, s, 1, groups=ic, bias=False)
        self.pw = nn.Conv2d(ic, oc, 1, bias=False)
        self.bn, self.relu = nn.BatchNorm2d(oc), nn.ReLU6()
    def forward(self, x): return self.relu(self.bn(self.pw(self.dw(x))))

class TeaCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(nn.Conv2d(3,16,3,2,1,bias=False), nn.BatchNorm2d(16), nn.ReLU6(), DSConv(16,32,2), DSConv(32,64,2))
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc = nn.Sequential(nn.Linear(64,16), nn.ReLU6(), nn.Linear(16,64), nn.Sigmoid())
        self.pool_h, self.conv1d = nn.AdaptiveAvgPool2d((1,28)), nn.Conv1d(64,32,3,padding=1)
        self.relu1d, self.pool_1d = nn.ReLU6(), nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU6(), nn.Dropout(0.3), nn.Linear(16, 1))
    def forward(self, x):
        x = self.stage1(x); b,c,_,_ = x.shape
        se = self.se_pool(x).view(b,c); se = self.se_fc(se).view(b,c,1,1); x = x * se.expand_as(x)
        x = self.pool_h(x).squeeze(2); x = self.conv1d(x); x = self.relu1d(x)
        return self.head(self.pool_1d(x).squeeze(2))

model = TeaCNN().to(DEVICE)
n = sum(p.numel() for p in model.parameters())
print("Params:", n, "({:.1f} KB)".format(n*4/1024))

# ── 训练 ──
crit = nn.L1Loss()
opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

print("Training", EPOCHS, "epochs...")
best_mae = float("inf")
for epoch in range(1, EPOCHS+1):
    model.train(); tl_sum = 0
    for xb, yb in tl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE); loss = crit(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step(); tl_sum += loss.item()
    sch.step()
    if epoch % 20 == 0 or epoch > EPOCHS-10:
        model.eval(); se, n2 = 0.0, 0
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                se += (model(xb)*100 - yb*100).abs().sum().item(); n2 += yb.size(0)
        mae = se/max(n2,1)
        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), os.path.join(os.path.dirname(DATA_DIR), "tea_model_best.pt"))
        print("  {:3d} | L1={:.4f} | MAE={:.1f}%".format(epoch, tl_sum/len(tl), mae))

# ── 最终评估（MAE + MAPE） ──
sp = os.path.join(os.path.dirname(DATA_DIR), "tea_model_best.pt")
model.load_state_dict(torch.load(sp))
model.eval()
preds, trues = [], []
with torch.no_grad():
    for xb, yb in vl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        preds.extend((model(xb)*100).cpu().numpy().flatten().tolist())
        trues.extend((yb*100).cpu().numpy().flatten().tolist())
preds = np.array(preds); trues = np.array(trues)
abs_errs = np.abs(preds - trues)
# MAPE: 规避真实值=0 的除零问题
nonzero_mask = trues > 1.0  # 真实值>1%才计入MAPE
mape = np.mean(abs_errs[nonzero_mask] / trues[nonzero_mask]) * 100 if nonzero_mask.any() else 0
r = np.corrcoef(trues, preds)[0,1] if len(np.unique(trues)) > 1 else float("nan")

print("")
print("="*55)
print("  Final Evaluation (2 test batches)")
print("="*55)
print("  MAE  = {:.1f}%  (absolute, mean |pred - label|)".format(np.mean(abs_errs)))
print("  MAPE = {:.1f}%  (relative, |pred-label|/label)".format(mape))
print("  RMSE = {:.1f}%".format(np.sqrt(np.mean(abs_errs**2))))
print("  R    = {:.3f}".format(r))
print("  Best MAE (saved at checkpoint) = {:.1f}%".format(best_mae))
print("")
print("  Per-batch breakdown:")
print("  {:<14} {:>6} {:>10} {:>10} {:>10}".format("Batch","Label%","Pred%","MAE%","MAPE%"))
print("  " + "-" * 52)
for tb in sorted(test_batches):
    mask = np.array([s[4]==tb for s in te_smp])
    if mask.any():
        errs_b = abs_errs[mask]; trues_b = trues[mask]; preds_b = preds[mask]
        lbl_mean = np.mean(trues_b)
        pred_mean = np.mean(preds_b)
        mae_b = np.mean(errs_b)
        mask_nz = trues_b > 1
        mape_b = np.mean(errs_b[mask_nz] / trues_b[mask_nz]) * 100 if mask_nz.any() else 0
        print("  {:<14} {:>5.0f}% {:>9.1f}% {:>10.1f}% {:>9.1f}%".format(tb, lbl_mean, pred_mean, mae_b, mape_b))

print("")
print("  Note: MAPE excludes labels ≤1% to avoid division by zero.")
print("  Model saved:", sp)
print("="*55)