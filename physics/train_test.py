#!/usr/bin/env python3
"""
train_test.py — 用 test_RGB_data 跑通完整训练流程
从三张 R/G/B 照片裁出小块 → 造三类标签 → 训练 → 评估
"""

import os, cv2, torch, torch.nn as nn, torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

# ============================================================
DATA_DIR = "D:/claude/Projects/blacktea/test_RGB_data"
BATCH_SIZE = 8
EPOCHS = 50
LR = 0.005
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"设备: {DEVICE}")

# ============================================================
# 1. 加载三张照片，合成多光谱图
# ============================================================
r = cv2.imread(os.path.join(DATA_DIR, "R.jpg"))
g = cv2.imread(os.path.join(DATA_DIR, "G.jpg"))
b = cv2.imread(os.path.join(DATA_DIR, "B.jpg"))
print(f"R={r.shape}, G={g.shape}, B={b.shape}")

h, w = r.shape[:2]
ms = np.zeros((h, w, 3), dtype=np.uint8)

def _get_ch(img, bgr_idx):
    if img.ndim == 3:
        return img[:, :, bgr_idx]
    return img

ms[:, :, 0] = _get_ch(b, 0)
ms[:, :, 1] = _get_ch(g, 1)
ms[:, :, 2] = _get_ch(r, 2)

# ============================================================
# 2. 裁成 224×224 小块，造三类标签
# ============================================================
patches = []
for y in range(0, h - 224 + 1, 112):
    for x in range(0, w - 224 + 1, 112):
        patches.append(ms[y:y+224, x:x+224])
print(f"裁出 {len(patches)} 张 224×224 小块")

n = len(patches)
group0 = patches[:n//3]       # → 标签 0（轻度）
group1 = patches[n//3:2*n//3] # → 标签 1（中度）
group2 = patches[2*n//3:]     # → 标签 2（重度）

# 数据增强：翻转变体
data = []
for p in group0:
    data.append((p, 0))
    data.append((cv2.flip(p, 1), 0))
for p in group1:
    data.append((p, 1))
    data.append((cv2.flip(p, 1), 1))
for p in group2:
    data.append((p, 2))
    data.append((cv2.flip(p, 1), 2))

print(f"增强后: 共 {len(data)} 张")
for lbl in [0, 1, 2]:
    cnt = sum(1 for _, l in data if l == lbl)
    print(f"  类 {lbl}: {cnt} 张")

# ============================================================
# 3. Dataset
# ============================================================
class TeaDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        img, label = self.data[idx]
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return img, torch.tensor(label, dtype=torch.long)

np.random.seed(42)
np.random.shuffle(data)
split = int(0.8 * len(data))
train_loader = DataLoader(TeaDataset(data[:split]), batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(TeaDataset(data[split:]), batch_size=BATCH_SIZE)
print(f"训练/测试: {split}/{len(data)-split}")

# ============================================================
# 4. 模型
# ============================================================
class DSConv(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride, 1, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU6()
    def forward(self, x):
        return self.relu(self.bn(self.pw(self.dw(x))))

class TeaCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
            DSConv(16, 32, 2), DSConv(32, 64, 2))
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc = nn.Sequential(nn.Linear(64, 16), nn.ReLU6(), nn.Linear(16, 64), nn.Sigmoid())
        self.pool_h = nn.AdaptiveAvgPool2d((1, 28))
        self.conv1d = nn.Conv1d(64, 32, 3, padding=1)
        self.relu1d = nn.ReLU6()
        self.pool_1d = nn.AdaptiveAvgPool1d(1)
        self.cls = nn.Sequential(nn.Linear(32, 16), nn.ReLU6(), nn.Dropout(0.3), nn.Linear(16, 3))
    def forward(self, x):
        x = self.stage1(x)
        b, c, _, _ = x.shape
        se = self.se_pool(x).view(b, c)
        se = self.se_fc(se).view(b, c, 1, 1)
        x = x * se.expand_as(x)
        x = self.pool_h(x).squeeze(2)
        x = self.conv1d(x)
        x = self.relu1d(x)
        x = self.pool_1d(x).squeeze(2)
        x = self.cls(x)
        return x

model = TeaCNN().to(DEVICE)
params = sum(p.numel() for p in model.parameters())
print(f"参数量: {params:,} ({params*4/1024:.1f} KB)")

# ============================================================
# 5. 训练
# ============================================================
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

print("\n训练...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    loss_sum = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
    scheduler.step()

    if epoch % 10 == 0:
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb)
                correct += (pred.argmax(1) == yb).sum().item()
                total += yb.size(0)
        print(f"  epoch {epoch:3d} | loss = {loss_sum/len(train_loader):.4f} | acc = {correct/total:.2%}")

torch.save(model.state_dict(), "D:/claude/Projects/blacktea/tea_model_best.pt")
print("\n保存: tea_model_best.pt")

# ============================================================
# 6. 混淆矩阵
# ============================================================
model.eval()
all_p, all_t = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        all_p.extend(model(xb).argmax(1).cpu().numpy())
        all_t.extend(yb.cpu().numpy())

cm = np.zeros((3, 3), dtype=int)
for t, p in zip(all_t, all_p):
    cm[t, p] += 1

print("\n" + "=" * 40)
print("混淆矩阵")
print("=" * 40)
print(f"           {'light':>8} {'medium':>8} {'heavy':>8}")
for i, name in enumerate(["light", "medium", "heavy"]):
    print(f"  {name:>8}  {cm[i,0]:8d} {cm[i,1]:8d} {cm[i,2]:8d}")
print("-" * 40)
print('  {:>8}  {:7.2%}'.format('acc', np.trace(cm)/cm.sum()))
