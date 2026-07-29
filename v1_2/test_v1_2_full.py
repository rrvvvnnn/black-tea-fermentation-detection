#!/usr/bin/env python3
"""test_v1_2_full.py — V1.2 全批次测试（每批第一个样本，无归一化）"""
import torch, cv2, numpy as np, torch.nn as nn, os

class DSConv(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.dw=nn.Conv2d(ic,ic,3,s,1,groups=ic,bias=False);self.pw=nn.Conv2d(ic,oc,1,bias=False)
        self.bn=nn.BatchNorm2d(oc);self.relu=nn.ReLU6()
    def forward(self,x):return self.relu(self.bn(self.pw(self.dw(x))))

class V12(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1=nn.Sequential(nn.Conv2d(3,16,3,2,1,bias=False),nn.BatchNorm2d(16),nn.ReLU6(),DSConv(16,32,2),DSConv(32,64,2))
        self.p5=nn.Sequential(nn.Linear(128,32),nn.ReLU6(),nn.Linear(32,3))
        self.p7=nn.Sequential(nn.Linear(128,32),nn.ReLU6(),nn.Linear(32,3))
        self.p9=nn.Sequential(nn.Linear(128,32),nn.ReLU6(),nn.Linear(32,3))
        self.cc=nn.Conv2d(3,3,3,padding=1,bias=False)
        self.se=nn.Linear(64,8);self.le=nn.Linear(64,8)
        self.sf=nn.Sequential(nn.Linear(82,20),nn.ReLU6(),nn.Dropout(0.2),nn.Linear(20,82),nn.Sigmoid())
        self.ph=nn.AdaptiveAvgPool2d((1,28));self.c1d=nn.Conv1d(64,32,3,padding=1)
        self.r1d=nn.ReLU6();self.p1d=nn.AdaptiveAvgPool1d(1)
        self.hr=nn.Linear(32,1);self.hg=nn.Linear(32,1);self.hb=nn.Linear(32,1)
        self.wr=nn.Parameter(torch.tensor(0.768));self.wg=nn.Parameter(torch.tensor(0.098))
        self.wb=nn.Parameter(torch.tensor(0.135));self.fb=nn.Parameter(torch.tensor(-0.036))
    def _ep(self,x,g,c):
        B,C,H,W=x.shape;P=H//g
        xp=x.unfold(2,P,P).unfold(3,P,P).permute(0,2,3,1,4,5).reshape(B,g*g,C,P*P)
        return c(torch.cat([xp.mean(dim=3),xp.std(dim=3)],dim=2)),xp.mean(dim=3)
    def forward(self,x):
        x=self.stage1(x);B=x.shape[0]
        _,m5=self._ep(x,5,self.p5);_,m7=self._ep(x,7,self.p7);_,m9=self._ep(x,9,self.p9)
        p5,_=self._ep(x,5,self.p5);p7,_=self._ep(x,7,self.p7);p9,_=self._ep(x,9,self.p9)
        p7g=p7.view(B,7,7,3).permute(0,3,1,2);p7c=self.cc(p7g).permute(0,2,3,1).reshape(B,49,3);p7f=torch.softmax(p7c,dim=2)
        p5u=p5.view(B,5,5,3).permute(0,3,1,2);p5u=nn.functional.interpolate(p5u,size=(7,7),mode='nearest').permute(0,2,3,1).reshape(B,49,3)
        p9d=p9.view(B,9,9,3).permute(0,3,1,2);p9d=nn.functional.adaptive_avg_pool2d(p9d,(7,7)).permute(0,2,3,1).reshape(B,49,3)
        pt=0.5*p7f+0.25*torch.softmax(p5u,dim=2)+0.25*torch.softmax(p9d,dim=2)
        sw=pt[:,:,1:2];lw=pt[:,:,2:3];wt=sw*0.7+lw*1.0;wt=wt/wt.sum(dim=1,keepdim=True).clamp(min=1e-8)
        fa=(m7*wt).sum(dim=1)
        ws=sw/sw.sum(dim=1,keepdim=True).clamp(min=1e-8);wl=lw/lw.sum(dim=1,keepdim=True).clamp(min=1e-8)
        sf=self.se((m7*ws).sum(dim=1));lf=self.le((m7*wl).sum(dim=1))
        si=torch.cat([fa,sf,lf,sw.mean(dim=1),lw.mean(dim=1)],dim=1);sew=self.sf(si)
        xs=x*sew[:,:64].view(B,64,1,1);x1d=self.ph(xs).squeeze(2);x1d=self.c1d(x1d);x1d=self.r1d(x1d);x1d=self.p1d(x1d).squeeze(2)
        return (torch.relu(self.wr)*self.hr(x1d)+torch.relu(self.wg)*self.hg(x1d)+torch.relu(self.wb)*self.hb(x1d)+self.fb)

m=V12().eval()
m.load_state_dict(torch.load('v1_2/tea_model_v1_2_best.pt',map_location='cpu',weights_only=True),strict=False)

D='tea_sampling'
# Labels from batch_labels.csv for reference
labels={}
with open(os.path.join(D,'batch_labels.csv')) as f:
    for line in f:
        p=line.strip().split(',')
        if len(p)>=2:labels[p[0].strip()]=float(p[1].strip())

print(f'{"Batch":>12}  {"Label":>6}  {"Pred":>8}')
print('-'*32)
for bn in sorted(os.listdir(D),key=lambda x:int(x.split('_')[1]) if '_' in x and x.split('_')[1].isdigit() else 0):
    if not bn.startswith('batch_'):continue
    d=os.path.join(D,bn)
    if not os.path.isdir(d):continue
    rfiles=sorted([f for f in os.listdir(d) if f.startswith('R_')])[:1]
    if not rfiles:continue
    fn=rfiles[0];suf=fn[2:];gp=os.path.join(d,'G_'+suf);bp=os.path.join(d,'B_'+suf)
    r=cv2.imread(os.path.join(d,fn));g=cv2.imread(gp);b=cv2.imread(bp)
    if r is None:print(f'{bn:>12}  NO FILE');continue
    h,w=r.shape[:2];ms=np.zeros((h,w,3),dtype=np.uint8)
    ms[:,:,0]=b[:,:,0];ms[:,:,1]=g[:,:,1];ms[:,:,2]=r[:,:,2]
    ms=cv2.resize(ms,(224,224)).astype(np.float32)/255.0
    t=torch.from_numpy(ms).permute(2,0,1)
    with torch.no_grad():p=float(m(t.unsqueeze(0))[0,0])*100
    lbl=labels.get(bn,-1)
    ls=f'{lbl:.0f}%' if lbl>=0 else '?'
    print(f'{bn:>12}  {ls:>6}  {p:>7.1f}%')
