#!/usr/bin/env python3
"""detection_app.py"""

import io, os, cv2, time, json, tkinter as tk
import numpy as np
from datetime import datetime
from pathlib import Path
from PIL import Image
from PIL import ImageTk

from .config import (BG, ACCENT, SAVE_ROOT, CHANNELS, DETECT_ROI_FILE,
                     CALIB_COEF_FILE)
from .hardware import Camera, Light
from .roi_widget import ROISelector
from .errors import show

CLIP_HIGH = 254      # 单通道: 只筛 8-bit 饱和, 校准后才用
SHADOW_MAX = 25       # 跨通道: 原始帧三通道都低于此值 → 阴影
SPECULAR_MIN = 252    # 跨通道: 原始帧三通道都高于此值 → 镜面高光

def _load_calib():
    if os.path.exists(CALIB_COEF_FILE):
        try:
            with open(CALIB_COEF_FILE) as f:
                c = json.load(f)
            return c.get("Kr",1), c.get("Kg",1), c.get("Kb",1)
        except: pass
    return 1.0, 1.0, 1.0

def _flush(s):
    try: print(s, flush=True)
    except: pass

def _build_interference_mask(frames):
    if len(frames) != 3: return None, None, None
    masks = []
    for c in ["R","G","B"]:
        if c not in frames: return None, None, None
        idx = CHANNELS[c]["bgr_idx"]
        masks.append(frames[c][:,:,idx].astype(np.int32))
    r, g, b = masks
    cmax = np.maximum(np.maximum(r,g), b)
    cmin = np.minimum(np.minimum(r,g), b)
    ms = cmax < SHADOW_MAX
    mp = cmin > SPECULAR_MIN
    mc = ~(ms | mp)
    return ms, mp, mc

def _channel_stats(ch, mask_clean=None):
    total = ch.size
    mb = ch < CLIP_HIGH
    mask = mb & mask_clean if mask_clean is not None else mb
    valid = ch[mask]
    n = valid.size
    if n < 100:
        h,_ = np.histogram(ch, bins=10, range=(0,256))
        return n, float(np.mean(ch)), float(np.std(ch)), h
    m = float(np.mean(valid))
    s = float(np.std(valid))
    h,_ = np.histogram(valid, bins=10, range=(0,256))
    return n, m, s, h

class DetectApp:
    def __init__(self, parent, cam, light):
        self.parent = parent; self.cam = cam; self.light = light
        self.win = tk.Toplevel(parent)
        self.win.title("Multi-Spectral Detection")
        self.win.configure(bg=BG)
        self.win.geometry("1024x600")
        self.win.minsize(800, 480)
        self.capturing = False; self.count = 0; self.alive = True
        self._old_tk = None; self._preview_after = None
        self._analysis_wins = []
        if self.light.ser: self.light.on_white()
        self._build()
        self.roi_selector = ROISelector(
            canvas=self.canvas, roi_file=DETECT_ROI_FILE, roi_key="crop",
            get_frame_fn=self.cam.get, status_label=self.lbl_status,
            rect_color="#f80", on_saved=lambda _: None)
        self._start_preview()
        self.win.protocol("WM_DELETE_WINDOW", self._back)
        self.win.bind("<Escape>", lambda e: self._back())
        self.win.bind("<space>", lambda e: self._capture())
        self.win.bind("<F11>", lambda e: self._full())

    def _build(self):
        self.canvas = tk.Canvas(self.win, bg="#000", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        tk.Button(self.win, text="X", font=("",14), fg="#aaa", bg=BG,
                  activeforeground="#fff", activebackground="#c0392b",
                  relief=tk.FLAT, bd=0, padx=10, pady=2,
                  command=self._back).place(relx=1.0, y=4, anchor="ne")
        bar = tk.Frame(self.win, bg=BG, height=120)
        bar.pack(fill=tk.X, side=tk.BOTTOM); bar.pack_propagate(False)
        info = tk.Frame(bar, bg=BG); info.pack(side=tk.LEFT, padx=12)
        self.lbl_count = tk.Label(info, text="0", fg="#888", bg=BG, font=("",12))
        self.lbl_count.pack(anchor="w")
        self.lbl_status = tk.Label(info, text="", fg="#4f4", bg=BG, font=("",10,"bold"))
        self.lbl_status.pack(anchor="w")
        self.btn_crop = tk.Button(info, text="Set Crop", font=("",8),
                                  fg="#aaa", bg="#333", activeforeground="#fff",
                                  activebackground="#555", relief=tk.FLAT,
                                  padx=8, pady=3, command=self._set_crop_roi)
        self.btn_crop.pack(anchor="w", pady=(4,0))
        sc = tk.Canvas(bar, width=80, height=80, bg=BG, highlightthickness=0)
        sc.pack(side=tk.LEFT, expand=True)
        self.sc = sc; self._shutter()
        sc.bind("<Button-1>", lambda e: self._capture())
        self.lbl_fps = tk.Label(bar, text="FPS: --", fg="#666", bg=BG, font=("",9))
        self.lbl_fps.pack(side=tk.RIGHT, padx=16)

    def _set_crop_roi(self):
        if self.roi_selector.is_active(): self.roi_selector.stop()
        self.roi_selector.start()

    def _shutter(self, pressed=False):
        c = self.sc; cx, cy, r = 40, 40, 30; c.delete("all")
        oc = "#cc5200" if pressed else ACCENT
        ic = "#ff7733" if pressed else "#ff8833"
        c.create_oval(cx-r, cy-r, cx+r, cy+r, outline=oc, width=4)
        c.create_oval(cx-r+6, cy-r+6, cx+r-6, cy+r-6, fill=ic, outline="")

    def _start_preview(self):
        if self._preview_after: self.win.after_cancel(self._preview_after)
        self._preview()

    def _stop_preview(self):
        if self._preview_after:
            self.win.after_cancel(self._preview_after)
            self._preview_after = None

    def _preview(self):
        if not self.alive: return
        if not self.capturing:
            try:
                frame = self.cam.read()
                if frame is not None:
                    self.cam.frame = frame
                    cw = self.canvas.winfo_width(); ch = self.canvas.winfo_height()
                    if cw > 10 and ch > 10:
                        fh, fw = frame.shape[:2]; s = min(cw/fw, ch/fh)
                        nw, nh = int(fw*s), int(fh*s)
                        if nw > 0 and nh > 0:
                            r = cv2.resize(frame, (nw, nh))
                            if os.path.exists(DETECT_ROI_FILE):
                                with open(DETECT_ROI_FILE) as f:
                                    rois = json.load(f)
                                if "crop" in rois:
                                    rx, ry, rw, rh = rois["crop"]
                                    cv2.rectangle(r,(int(rx*s),int(ry*s)),
                                        (int((rx+rw)*s),int((ry+rh)*s)),(255,136,0),2)
                            _, j = cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY,75])
                            img = Image.open(io.BytesIO(j.tobytes()))
                            new_tk = ImageTk.PhotoImage(img)
                            self.canvas.delete("p")
                            self.canvas.create_image(cw//2, ch//2, image=new_tk,
                                                     anchor=tk.CENTER, tags="p")
                            if self._old_tk is not None: del self._old_tk
                            self._old_tk = new_tk
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print("[DETECT] preview error: {}".format(e), flush=True)
        self._preview_after = self.win.after(50, self._preview)

    def _capture(self):
        if self.capturing:
            _flush("[DETECT] busy"); return
        self.capturing = True
        self._stop_preview()
        self._shutter(True)
        self.lbl_status.config(text="...", fg="#ff0")
        self.win.update()
        self.win.after(100, self._do_capture)

    def _do_capture(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        _flush("[DETECT] #{} capturing {} ...".format(self.count+1, ts))
        sd = Path(SAVE_ROOT) / ts
        try: sd.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            _flush("[DETECT] mkdir err: {}".format(e))
            self._finish_capture(); return
        frames = {}
        raw_frames = {}    # 未校准的原始帧, 专门给掩码用
        Kr, Kg, Kb = _load_calib()
        calib_exists = os.path.exists(CALIB_COEF_FILE)
        _flush("[DETECT] calib: Kr={:.3f} Kg={:.3f} Kb={:.3f}  (file exists: {})".format(
            Kr, Kg, Kb, calib_exists))
        crop_roi = None
        if os.path.exists(DETECT_ROI_FILE):
            try:
                with open(DETECT_ROI_FILE) as f: rois = json.load(f)
                if "crop" in rois:
                    rx,ry,rw,rh = rois["crop"]; crop_roi = (rx,ry,rw,rh)
            except: pass
        self.light.all_off()
        failed = []
        for color in ["R","G","B"]:
            info = CHANNELS[color]
            self.lbl_status.config(text="{} {}nm".format(info["label"],info["wavelength"]),
                fg="#f44" if color=="R" else "#4f4" if color=="G" else "#48f")
            self.win.update()
            self.light.on(color); time.sleep(0.5)
            f = self.cam.snap()
            self.light.off(color)
            if f is None:
                _flush("[DETECT] WARN {}".format(color)); failed.append(color); continue
            if crop_roi:
                x,y,w,h = crop_roi; f = f[y:y+h, x:x+w]
            raw_frames[color] = f.copy()   # 掩码用原始值
            f = f.astype(np.float32)
            f[:,:,0] *= Kb; f[:,:,1] *= Kg; f[:,:,2] *= Kr
            f = np.clip(f,0,255).astype(np.uint8)
            cv2.imwrite(str(sd/(color+".jpg")), f)
            frames[color] = f
        self.light.all_off()
        if self.light.ser: self.light.on_white()
        self.count += 1
        self.lbl_count.config(text=str(self.count))
        ok = len(frames)==3
        self.lbl_status.config(text="OK" if ok else "{}F".format(3-len(frames)),
                               fg="#4f4" if ok else "#f80")
        self._toast("Saved" if ok else "{} missing".format(3-len(frames)))
        if failed: _flush("[DETECT] FAILED: {}".format(failed))
        _flush("[DETECT] #{} done, {} frames".format(self.count, len(frames)))
        if len(frames) >= 1:
            self._print_analysis(frames, raw_frames, ts, failed)
            if len(frames) == 3:
                try:
                    self._show_analysis(frames, raw_frames, ts, sd)
                except Exception as e:
                    _flush("[DETECT] win err: {}".format(e))
                    import traceback; traceback.print_exc()
        self._finish_capture()

    def _finish_capture(self):
        self._shutter(False); self.capturing = False
        self._start_preview()
        _flush("[DETECT] ready")

    def _print_analysis(self, frames, raw_frames, ts, failed):
        BW = 46
        _flush(""); _flush("="*72)
        _flush(" Multi-Spectral Analysis [{}]  (pixels >{} masked)".format(ts, CLIP_HIGH))
        _flush("="*72)
        ms, mp, mc = _build_interference_mask(raw_frames)
        all_pcts = {}
        for color in ["R","G","B"]:
            if color not in frames:
                if color not in failed: failed.append(color)
                continue
            idx = CHANNELS[color]["bgr_idx"]
            ch = frames[color][:,:,idx]
            n, m, s, h = _channel_stats(ch, mc)
            total = ch.size
            pcts = h.astype(float)/max(total,1)*100
            all_pcts[color] = (n, m, s, h, total, pcts)
        gmax = max([p.max() for _,_,_,_,_,p in all_pcts.values()]) if all_pcts else 5
        gmax = max(gmax, 5)
        if mc is not None and ms is not None:
            tp = mc.size
            spct = ms.sum()/max(tp,1)*100
            ppct = mp.sum()/max(tp,1)*100
            cpct = mc.sum()/max(tp,1)*100
        else:
            spct = ppct = 0; cpct = 100
        _flush("")
        _flush("  Bars {:.0f}% scale - all 3 channels comparable".format(gmax))
        _flush("  Pixels: {:.1f}% clean | {:.1f}% shadow | {:.1f}% specular".format(cpct,spct,ppct))
        _flush("  {:>3}{:>23}{:>23}".format("0","50%","100%"))
        _flush("")
        for color in ["R","G","B"]:
            if color not in all_pcts: continue
            n, m, s, h, total, pcts = all_pcts[color]
            mpct = (total-n)/max(total,1)*100
            _flush("  {}  mean={:6.1f}  std={:6.1f}  valid={:,}/{:,}  masked={:.1f}%".format(
                color, m, s, n, total, mpct))
            for i in range(10):
                lo, hi = i*25, i*25+25
                pct = pcts[i]
                bw = int(pct/gmax*BW)
                bw = min(max(bw,0), BW)
                line = "  {:>3}-{:<3}  ".format(lo, hi) + "#"*bw
                if bw < BW: line += " "*(BW-bw)
                line += "  {:5.1f}%".format(pct)
                _flush(line)
            _flush("")
        if len(all_pcts)==3:
            _, rm, _, _, _, _ = all_pcts["R"]
            _, gm, _, _, _, _ = all_pcts["G"]
            _, bm, _, _, _, _ = all_pcts["B"]
            t = rm+gm+bm
            rg = rm/gm if gm>0 else 0
            bg = bm/gm if gm>0 else 0
            _flush("  Key ratios:")
            _flush("  R: {:6.1f} ({:4.1f}%)  G: {:6.1f} ({:4.1f}%)  B: {:6.1f} ({:4.1f}%)".format(
                rm, rm/t*100, gm, gm/t*100, bm, bm/t*100))
            _flush("  R/G = {:.3f}   B/G = {:.3f}".format(rg, bg))
        if failed: _flush("  MISSING: {}".format(failed))
        _flush("="*72); _flush("")

    def _show_analysis(self, frames, raw_frames, ts, sd=None):
        refs = []
        win = tk.Toplevel(self.win)
        win.title("Analysis - {}".format(ts)); win.configure(bg=BG)
        win.geometry("960x640")
        self._analysis_wins.append(win)
        ms, mp, mc = _build_interference_mask(raw_frames)

        # 闭包捕获 sd, ts 给 Analyze 按钮用
        _sd = sd; _ts = ts
        all_stats = {}
        for color in ["R","G","B"]:
            if color not in frames: continue
            idx = CHANNELS[color]["bgr_idx"]
            ch = frames[color][:,:,idx]
            n, m, s, h = _channel_stats(ch, mc)
            total = ch.size
            all_stats[color] = (n, m, s, h, total)
        gmax = 0.0
        for _,_,_,h,total in all_stats.values():
            pcts = h.astype(float)/max(total,1)*100
            gmax = max(gmax, pcts.max())
        gmax = max(gmax, 5.0)
        main = tk.Frame(win, bg=BG); main.pack(fill=tk.BOTH, expand=True)
        if len(all_stats)==3:
            _,rm,_,_,_ = all_stats["R"]; _,gm,_,_,_ = all_stats["G"]
            _,bm,_,_,_ = all_stats["B"]
            rg = rm/gm if gm>0 else 0; bg = bm/gm if gm>0 else 0
            tk.Label(main, text="Multi-Spectral Analysis [{}]".format(ts),
                fg="#ccc",bg=BG,font=("",10,"bold")).pack(pady=(10,2))
            tk.Label(main, text="R/G={:.3f}  B/G={:.3f}".format(rg,bg),
                     fg="#ffa500",bg=BG,font=("",13,"bold")).pack(pady=(0,4))
            if mc is not None and ms is not None:
                tp = mc.size
                itxt = "shadow={:.1f}% spec={:.1f}% | bars {:.0f}% scale".format(
                    ms.sum()/max(tp,1)*100, mp.sum()/max(tp,1)*100, gmax)
            else: itxt = "bars {:.0f}% scale".format(gmax)
            tk.Label(main, text=itxt, fg="#555",bg=BG,font=("",7)).pack(pady=(0,4))
        else:
            tk.Label(main, text="Multi-Spectral Analysis [{}]".format(ts),
                fg="#ccc",bg=BG,font=("",10,"bold")).pack(pady=10)
        row = tk.Frame(main, bg=BG); row.pack(expand=True)
        crgb = {"R":"#ff4444","G":"#44bb44","B":"#4488ff"}
        for color in ["R","G","B"]:
            if color not in all_stats: continue
            n,m,s,h,total = all_stats[color]
            idx = CHANNELS[color]["bgr_idx"]
            f = frames[color].copy()
            ci = np.zeros_like(f); ci[:,:,idx] = f[:,:,idx]
            fh,fw = ci.shape[:2]
            if fh==0 or fw==0: continue
            col = tk.Frame(row, bg=BG); col.pack(side=tk.LEFT, padx=8)
            rtxt = ""
            if "G" in all_stats and all_stats["G"][1]>0:
                rtxt = "  xG={:.2f}".format(m/all_stats["G"][1])
            lt = color + rtxt + "  mean=" + str(int(m))
            tk.Label(col, text=lt, fg=crgb[color], bg=BG, font=("",9,"bold")).pack()
            sc = min(180.0/fw, 130.0/fh)
            nw,nh = int(fw*sc),int(fh*sc)
            if nw<=0 or nh<=0: nw,nh=50,50
            small = cv2.resize(ci, (nw,nh))
            srgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(srgb); tk_img = ImageTk.PhotoImage(img)
            refs.append(tk_img)
            tk.Label(col, image=tk_img, bg=BG).pack()
            bh, bw2 = 180, 60
            bc = tk.Canvas(col, width=bw2, height=bh, bg="#111", highlightthickness=0)
            bc.pack(pady=4)
            bc.create_text(bw2//2, 10, text="{:.0f}%".format(gmax), fill="#666", font=("",7))
            bc.create_text(bw2//2, bh-10, text="0%", fill="#666", font=("",7))
            for i in range(10):
                pct = h[i]/max(total,1)*100
                frac = pct/gmax
                hh = max(int(frac*(bh-30)), 2)
                bx = 3 + i*int((bw2-6)/10)
                bwv = max(int((bw2-6)/10)-2, 3)
                byv = bh-15-hh
                bc.create_rectangle(bx, byv, bx+bwv, bh-15, fill=crgb[color], outline="")
                if i%2==0:
                    bc.create_text(bx+bwv//2, bh-2, text=str(i*25), fill="#555", font=("",6))
            refs.append(bc)
        win._refs = refs
        tk.Button(main, text="Analyze NN (NPU)", font=("",10), fg="#ffa500", bg="#3366cc",
            activeforeground="#fff", activebackground="#5588ee",
            relief=tk.FLAT, padx=14, pady=4,
            command=lambda: (win.destroy(), self._run_physics(_sd, _ts))).pack(side=tk.LEFT, padx=5)
        tk.Button(main, text="Close", font=("",10), fg="#aaa", bg="#333",
            activeforeground="#fff", activebackground="#555",
            relief=tk.FLAT, padx=14, pady=4, command=win.destroy).pack(side=tk.LEFT, padx=5)

    def _run_physics(self, sd, ts):
        import subprocess, re
        r_path = str(sd / "R.jpg")
        g_path = str(sd / "G.jpg")
        b_path = str(sd / "B.jpg")
        mf = "/home/elf/tea_model_physics.json"
        ps = "/home/elf/predict_physics.py"
        if not os.path.exists(mf) or not os.path.exists(ps):
            return
        try:
            r = subprocess.run(
                ["python3", ps, "--model", mf, "--r", r_path, "--g", g_path, "--b", b_path],
                capture_output=True, text=True, timeout=10)
            m = re.search(r"FUSED PREDICTION:\s*([\d.]+)%", r.stdout)
            if not m:
                m = re.search(r"Fermentation:\s+([\d.]+)%", r.stdout)
            pct = float(m.group(1)) if m else None
            if pct is None:
                _flush("[PHYSICS] Parse failed: " + r.stdout[:200])
        except:
            pct = None
        if pct is not None:
            if pct < 20: v = "FRESH"
            elif pct < 40: v = "LIGHT"
            elif pct < 70: v = "MEDIUM"
            elif pct < 90: v = "HEAVY"
            else: v = "FULLY fermented"
            _flush("[PHYSICS] Prediction: {:.1f}%  ({})".format(pct, v))
        else:
            v = "N/A"
            _flush("[PHYSICS] Inference failed")
        win = tk.Toplevel(self.win)
        win.title("NN Prediction")
        win.configure(bg="#111")
        tk.Label(win, text="NN Prediction (NPU)", fg="#ffa500", bg="#111", font=("",12,"bold")).pack(pady=10)
        if pct is not None:
            tk.Label(win, text=str(round(pct,1))+"%", fg="#0f0", bg="#111", font=("",28,"bold")).pack()
            tk.Label(win, text=v, fg="#aaa", bg="#111", font=("",12)).pack(pady=5)
        else:
            tk.Label(win, text="Inference failed", fg="#f44", bg="#111", font=("",10)).pack()
        tk.Button(win, text="OK", font=("",10), fg="#aaa", bg="#333", command=win.destroy).pack(pady=10)

    def _toast(self, text):
        cw = self.canvas.winfo_width(); ch = self.canvas.winfo_height()
        if cw<10: return
        t = self.canvas.create_text(cw//2, ch//2, text=text, fill="#4f4",
            font=("",24,"bold"), tags="toast")
        self.win.after(800, lambda: self.canvas.delete(t))

    def _full(self):
        self._f = not getattr(self,"_f",False)
        self.win.attributes("-fullscreen", self._f)

    def _back(self):
        self.alive = False
        self._stop_preview()
        if self.roi_selector: self.roi_selector.stop()
        if self.light.ser: self.light.all_off()
        self.win.destroy()
        self.parent.deiconify()
