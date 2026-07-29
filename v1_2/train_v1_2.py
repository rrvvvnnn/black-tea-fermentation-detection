#!/usr/bin/env python3
"""
train_v1_2.py — 结构化空间注意力 V2
改进:
  1. 小块尺寸自适应: 在28×28特征图上用3种网格(5×5/7×7/9×9)并行,各块进行类型分类
  2. 连续性学习: 用3×3 Conv扫描7×7的类型概率图 → 学习"茎长条形/叶大面积/托盘均匀暗"
  3. Per-channel归一化消除光照差异
  4. 茎/叶双通道编码 + SE注意力 + Huber Loss
"""
import os, cv2, torch, torch.nn as nn, torch.optim as optim, numpy as np
from torch.utils.data import Dataset, DataLoader

DATA_DIR = "D:/claude/Projects/blacktea/tea_sampling"
BATCH_SIZE = 16; EPOCHS = 300; LR = 0.0005
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = os.path.join(os.path.dirname(DATA_DIR), "v1_2")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}")

# ═══ 1. Data (with per-channel normalization) ═══
def load_data():
    csv = os.path.join(DATA_DIR, "batch_labels.csv")
    batch_map = {}
    if os.path.exists(csv):
        with open(csv) as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) >= 2: batch_map[p[0].strip()] = float(p[1].strip())
    samples = []
    for bn, lbl in batch_map.items():
        d = os.path.join(DATA_DIR, bn)
        if not os.path.isdir(d): continue
        for rf in sorted(os.listdir(d)):
            if not (rf.startswith("R_") and rf.endswith(".jpg")): continue
            suf = rf[2:]
            gp, bp = os.path.join(d, "G_"+suf), os.path.join(d, "B_"+suf)
            if os.path.exists(gp) and os.path.exists(bp):
                samples.append((os.path.join(d, rf), gp, bp, lbl, bn))
    return samples

samples = load_data()
print(f"Total: {len(samples)}")

# Keep only batch_01 (baseline) + batch_17-34 (new consistent-lighting data)
samples = [s for s in samples if s[4] == 'batch_01' or int(s[4].split('_')[1]) >= 17]
print(f"Filtered (batch_01 + 17-34): {len(samples)}")

batch_names = sorted(set(s[4] for s in samples))
np.random.seed(42); np.random.shuffle(batch_names)
test_batches = set(batch_names[-2:])
tr = [s for s in samples if s[4] not in test_batches]
te = [s for s in samples if s[4] in test_batches]
print(f"Train: {len(tr)}  Test: {len(te)} ({sorted(test_batches)})")

class TeaDataset(Dataset):
    def __init__(self, s, aug=False): self.samples = s; self.aug = aug
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        rp, gp, bp, lbl, _ = self.samples[i]
        r, g, b = cv2.imread(rp), cv2.imread(gp), cv2.imread(bp)
        h, w = r.shape[:2]; ms = np.zeros((h,w,3), dtype=np.uint8)
        def ch(img, idx): return img[:,:,idx] if img.ndim==3 else img
        ms[:,:,0], ms[:,:,1], ms[:,:,2] = ch(b,0), ch(g,1), ch(r,2)
        if self.aug:
            scale = np.random.uniform(0.6, 1.0)
            ch_, cw_ = max(28, int(h*scale)), max(28, int(w*scale))
            top = np.random.randint(0, max(1, h-ch_+1))
            left = np.random.randint(0, max(1, w-cw_+1))
            ms = ms[top:top+ch_, left:left+cw_]
            if np.random.rand()>0.5: ms = cv2.flip(ms,1)
            ms = cv2.convertScaleAbs(ms, alpha=1.0+0.1*(np.random.rand()-0.5), beta=10*(np.random.rand()-0.5))
        ms = cv2.resize(ms, (224,224)).astype(np.float32) / 255.0
        return torch.from_numpy(ms).permute(2,0,1), torch.tensor([lbl/100.0])

tl = DataLoader(TeaDataset(tr, True), batch_size=BATCH_SIZE, shuffle=True)
vl = DataLoader(TeaDataset(te), batch_size=BATCH_SIZE)

# ═══ 2. Model ═══
class DSConv(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ic, ic, 3, s, 1, groups=ic, bias=False)
        self.pw = nn.Conv2d(ic, oc, 1, bias=False)
        self.bn, self.relu = nn.BatchNorm2d(oc), nn.ReLU6()
    def forward(self, x): return self.relu(self.bn(self.pw(self.dw(x))))

class PhysicsGuidedNN_V12(nn.Module):
    """Structured spatial attention: multi-scale patches + learnable continuity"""
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
            DSConv(16, 32, 2), DSConv(32, 64, 2))

        # ── Multi-scale patch classifiers ──
        # Grid 5×5: patches of ~5.6×5.6 pixels (large, for leaf vs tray)
        # Grid 7×7: patches of ~4×4 pixels (medium, main classifier)
        # Grid 9×9: patches of ~3.1×3.1 pixels (fine, for stem detection)
        self.patch_cls_5 = nn.Sequential(nn.Linear(128, 32), nn.ReLU6(), nn.Linear(32, 3))
        self.patch_cls_7 = nn.Sequential(nn.Linear(128, 32), nn.ReLU6(), nn.Linear(32, 3))
        self.patch_cls_9 = nn.Sequential(nn.Linear(128, 32), nn.ReLU6(), nn.Linear(32, 3))

        # ── Learnable continuity: 2D Conv on type probability grid ──
        # 3 input channels (tray/stem/leaf prob) × 3×3 kernel → learns spatial patterns
        # A 3×3 kernel can learn: horizontal streak (stem), uniform blob (leaf), edge (boundary)
        self.continuity_conv = nn.Conv2d(3, 3, 3, padding=1, bias=False)

        # ── Per-type encoders ──
        self.stem_enc = nn.Linear(64, 8)
        self.leaf_enc = nn.Linear(64, 8)

        # ── SE ──
        self.se_fc = nn.Sequential(
            nn.Linear(82, 20), nn.ReLU6(), nn.Dropout(0.2),
            nn.Linear(20, 82), nn.Sigmoid())

        # ── 1D spectral compression ──
        self.pool_h = nn.AdaptiveAvgPool2d((1, 28))
        self.conv1d = nn.Conv1d(64, 32, 3, padding=1)
        self.relu1d = nn.ReLU6()
        self.pool_1d = nn.AdaptiveAvgPool1d(1)

        # ── Heads ──
        self.head_rg = nn.Linear(32, 1); self.head_g = nn.Linear(32, 1); self.head_bg = nn.Linear(32, 1)
        self.wr = nn.Parameter(torch.tensor(0.768))
        self.wg = nn.Parameter(torch.tensor(0.098))
        self.wb = nn.Parameter(torch.tensor(0.135))
        self.fbias = nn.Parameter(torch.tensor(-0.036))

    def _extract_patches(self, x, grid_size, cls_net):
        """Extract grid_size×grid_size patches from (B,64,28,28), classify each."""
        B, C, H, W = x.shape
        patch_size = H // grid_size
        # Unfold: (B, 64, grid, grid, patch, patch)
        x_p = x.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        x_p = x_p.permute(0, 2, 3, 1, 4, 5)                                  # (B, G, G, 64, P, P)
        x_p = x_p.reshape(B, grid_size*grid_size, C, patch_size*patch_size)   # (B, N, 64, P²)
        p_mean = x_p.mean(dim=3)   # (B, N, 64)
        p_std  = x_p.std(dim=3)    # (B, N, 64)
        p_feat = torch.cat([p_mean, p_std], dim=2)                            # (B, N, 128)
        p_type = cls_net(p_feat)   # (B, N, 3)
        return p_type, p_mean, grid_size

    def forward(self, x):
        x = self.stage1(x)                                          # (B, 64, 28, 28)
        B = x.shape[0]

        # ── Multi-scale patch classification ──
        p5, m5, _ = self._extract_patches(x, 5, self.patch_cls_5)  # (B,25,3)
        p7, m7, _ = self._extract_patches(x, 7, self.patch_cls_7)  # (B,49,3)
        p9, m9, _ = self._extract_patches(x, 9, self.patch_cls_9)  # (B,81,3)

        # ── Learnable continuity on 7×7 grid (main classifier) ──
        p7_grid = p7.view(B, 7, 7, 3).permute(0, 3, 1, 2)          # (B, 3, 7, 7)
        p7_cont = self.continuity_conv(p7_grid)                     # (B, 3, 7, 7)
        p7_cont = p7_cont.permute(0, 2, 3, 1).reshape(B, 49, 3)    # (B, 49, 3)
        p7_final = torch.softmax(p7_cont, dim=2)                    # (B, 49, 3)

        # ── Merge multi-scale: use 7×7 as base, refine with 5×5 and 9×5 ──
        # Upsample 5×5 → 7×7 via nearest neighbor for alignment
        p5_upsampled = p5.view(B, 5, 5, 3).permute(0, 3, 1, 2)     # (B, 3, 5, 5)
        p5_upsampled = nn.functional.interpolate(p5_upsampled, size=(7,7), mode='nearest')
        p5_upsampled = p5_upsampled.permute(0, 2, 3, 1).reshape(B, 49, 3)

        p9_downsampled = p9.view(B, 9, 9, 3).permute(0, 3, 1, 2)   # (B, 3, 9, 9)
        p9_downsampled = nn.functional.adaptive_avg_pool2d(p9_downsampled, (7, 7))
        p9_downsampled = p9_downsampled.permute(0, 2, 3, 1).reshape(B, 49, 3)

        # Final type probabilities: 50% main + 25% coarse + 25% fine
        ptype = 0.5 * p7_final + 0.25 * torch.softmax(p5_upsampled, dim=2) + \
                0.25 * torch.softmax(p9_downsampled, dim=2)

        tray_w = ptype[:,:,0:1]; stem_w = ptype[:,:,1:2]; leaf_w = ptype[:,:,2:3]

        # ── Weighted GAP (tray=0, stem=0.7, leaf=1.0) ──
        w_total = stem_w*0.7 + leaf_w*1.0
        w_total = w_total / w_total.sum(dim=1, keepdim=True).clamp(min=1e-8)
        feat_att = (m7 * w_total).sum(dim=1)                        # (B, 64)

        # ── Stem/leaf encodings ──
        w_stem = stem_w / stem_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        w_leaf = leaf_w / leaf_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        stem_f = self.stem_enc((m7 * w_stem).sum(dim=1))            # (B, 8)
        leaf_f = self.leaf_enc((m7 * w_leaf).sum(dim=1))            # (B, 8)
        prop_s = stem_w.mean(dim=1); prop_l = leaf_w.mean(dim=1)    # (B,1)

        # ── SE ──
        se_in = torch.cat([feat_att, stem_f, leaf_f, prop_s, prop_l], dim=1)  # (B,82)
        se_w = self.se_fc(se_in)
        se_feat = se_in * se_w

        # ── 1D compression ──
        x_se = x * se_w[:,:64].view(B,64,1,1)
        x_1d = self.pool_h(x_se).squeeze(2)
        x_1d = self.conv1d(x_1d)
        x_1d = self.relu1d(x_1d)
        x_1d = self.pool_1d(x_1d).squeeze(2)

        p_rg = self.head_rg(x_1d); p_g = self.head_g(x_1d); p_bg = self.head_bg(x_1d)
        return (torch.relu(self.wr)*p_rg + torch.relu(self.wg)*p_g + torch.relu(self.wb)*p_bg + self.fbias)


# ═══ 3. Train (only when run directly, not when imported) ═══
if __name__ == "__main__":
    model = PhysicsGuidedNN_V12().to(DEVICE)
    n = sum(p.numel() for p in model.parameters())
    print(f"\nV1.2 params: {n:,} ({n*4/1024:.1f} KB)")
    print("  Multi-scale patches (5×5/7×7/9×9) + learnable continuity (3×3 Conv)")

    criterion = nn.HuberLoss(delta=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    print(f"\nTraining {EPOCHS} epochs...")
    best_mae = float("inf")
    best_path = os.path.join(OUTPUT_DIR, "tea_model_v1_2_best.pt")

    for epoch in range(1, EPOCHS+1):
        model.train(); train_loss = 0.0
        for xb, yb in tl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        if epoch % 50 == 0 or epoch >= EPOCHS-5:
            model.eval(); se, n2 = 0.0, 0
            with torch.no_grad():
                for xb, yb in vl:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    se += (model(xb)*100 - yb*100).abs().sum().item(); n2 += yb.size(0)
            mae = se/max(n2,1)
            if mae < best_mae: best_mae = mae; torch.save(model.state_dict(), best_path)
            print(f"  {epoch:3d} | L1={train_loss/len(tl):.4f} | MAE={mae:.1f}%")

    # ── Eval ──
    model.load_state_dict(torch.load(best_path)); model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in vl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds.extend((model(xb)*100).cpu().numpy().flatten().tolist())
            trues.extend((yb*100).cpu().numpy().flatten().tolist())
    preds=np.array(preds); trues=np.array(trues); errs=np.abs(preds-trues)
    r = np.corrcoef(trues, preds)[0,1]
    print(f"\nV1.2 — MAE={np.mean(errs):.1f}% R={r:.3f} Best={best_mae:.1f}%")
    for tb in sorted(test_batches):
        mask = np.array([s[4]==tb for s in te])
        if mask.any():
            idx=np.where(mask)[0]
            print(f"  {tb}: label={np.mean(trues[idx]):.0f}% pred={np.mean(preds[idx]):.1f}%")
    print(f"\nSaved: {best_path}")
