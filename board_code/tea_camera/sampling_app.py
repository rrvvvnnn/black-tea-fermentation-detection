#!/usr/bin/env python3
"""sampling_app.py — 多光谱采样, 按批次分文件夹, 可前后切换"""

import io, os, cv2, time, json, tkinter as tk
import numpy as np
from datetime import datetime
from pathlib import Path
from PIL import Image
from PIL import ImageTk

from .config import (BG, ACCENT, CHANNELS, DETECT_ROI_FILE, CALIB_COEF_FILE)
from .hardware import Camera, Light
from .roi_widget import ROISelector
from .errors import show

from pathlib import Path
SAMPLING_ROOT = str(Path.home() / "tea_sampling")


def _load_calib():
    if os.path.exists(CALIB_COEF_FILE):
        try:
            with open(CALIB_COEF_FILE) as f:
                c = json.load(f)
            return c.get("Kr",1), c.get("Kg",1), c.get("Kb",1)
        except: pass
    return 1.0, 1.0, 1.0


def _scan_batches():
    os.makedirs(SAMPLING_ROOT, exist_ok=True)
    nums = []
    for name in os.listdir(SAMPLING_ROOT):
        if name.startswith("batch_") and os.path.isdir(os.path.join(SAMPLING_ROOT, name)):
            try: nums.append(int(name.split("_")[1]))
            except: pass
    return sorted(nums)


class SamplingApp:
    def __init__(self, parent, cam, light):
        self.parent = parent; self.cam = cam; self.light = light

        self.win = tk.Toplevel(parent)
        self.win.title("Sampling"); self.win.configure(bg=BG)
        self.win.geometry("1024x640"); self.win.minsize(800, 520)
        self.capturing = False; self.alive = True
        self._old_tk = None; self._preview_after = None

        # 选已有最大批次号, 没有则从 1 开始
        existing = _scan_batches()
        self.batch_num = max(existing) if existing else 1

        if self.light.ser: self.light.on_white()

        self._build()
        self.roi_selector = ROISelector(
            canvas=self.canvas, roi_file=DETECT_ROI_FILE, roi_key="crop",
            get_frame_fn=self.cam.get, status_label=self.lbl_status,
            rect_color="#f80", on_saved=lambda _: None)
        self._start_preview()
        self._switch_to(self.batch_num)
        self.win.protocol("WM_DELETE_WINDOW", self._back)
        self.win.bind("<Escape>", lambda e: self._back())
        self.win.bind("<space>", lambda e: self._capture())
        self.win.bind("<Left>", lambda e: self._prev_batch())
        self.win.bind("<Right>", lambda e: self._next_batch())

    def _build(self):
        self.canvas = tk.Canvas(self.win, bg="#000", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        tk.Button(self.win, text="X", font=("",14), fg="#aaa", bg=BG,
                  activeforeground="#fff", activebackground="#c0392b",
                  relief=tk.FLAT, bd=0, padx=10, pady=2,
                  command=self._back).place(relx=1.0, y=4, anchor="ne")

        bar = tk.Frame(self.win, bg=BG, height=140)
        bar.pack(fill=tk.X, side=tk.BOTTOM); bar.pack_propagate(False)

        info = tk.Frame(bar, bg=BG); info.pack(side=tk.LEFT, padx=12)
        self.lbl_count = tk.Label(info, text="0 samples", fg="#888", bg=BG, font=("",10))
        self.lbl_count.pack(anchor="w")
        self.lbl_status = tk.Label(info, text="", fg="#4f4", bg=BG, font=("",10,"bold"))
        self.lbl_status.pack(anchor="w")
        self.btn_crop = tk.Button(info, text="Set Crop", font=("",8),
                                  fg="#aaa", bg="#333", activeforeground="#fff",
                                  activebackground="#555", relief=tk.FLAT,
                                  padx=8, pady=3, command=self._set_crop_roi)
        self.btn_crop.pack(anchor="w", pady=(4,0))

        # 批次选择区
        bf = tk.Frame(bar, bg=BG); bf.pack(side=tk.LEFT, expand=True)
        tk.Label(bf, text="Batch", fg="#666", bg=BG, font=("",8)).pack()
        row = tk.Frame(bf, bg=BG); row.pack(pady=2)
        tk.Button(row, text="< Prev", font=("",10), fg="#ffa500", bg="#333",
                  relief=tk.FLAT, padx=10, pady=4,
                  command=self._prev_batch).pack(side=tk.LEFT, padx=3)
        self.lbl_batch = tk.Label(row, text="", fg="#ffa500", bg=BG, font=("",20,"bold"))
        self.lbl_batch.pack(side=tk.LEFT, padx=10)
        tk.Button(row, text="Next >", font=("",10), fg="#ffa500", bg="#333",
                  relief=tk.FLAT, padx=10, pady=4,
                  command=self._next_batch).pack(side=tk.LEFT, padx=3)
        tk.Label(bf, text="← → arrows  |  Space: capture  |  Next past last = new batch",
                 fg="#555", bg=BG, font=("",7)).pack(pady=(2,0))

        sc = tk.Canvas(bar, width=80, height=80, bg=BG, highlightthickness=0)
        sc.pack(side=tk.LEFT, padx=6, expand=True)
        self.sc = sc; self._shutter()
        sc.bind("<Button-1>", lambda e: self._capture())
        self.lbl_fps = tk.Label(bar, text="FPS: --", fg="#666", bg=BG, font=("",9))
        self.lbl_fps.pack(side=tk.RIGHT, padx=16)

    def _set_crop_roi(self):
        if self.roi_selector.is_active(): self.roi_selector.stop()
        self.roi_selector.start()

    def _prev_batch(self):
        existing = _scan_batches()
        if existing and self.batch_num > min(existing):
            # 找到比当前小的最大批次号
            smaller = [n for n in existing if n < self.batch_num]
            self.batch_num = max(smaller) if smaller else self.batch_num
            self._switch_to(self.batch_num)
        else:
            self.lbl_status.config(text="Already at first batch", fg="#f88")

    def _next_batch(self):
        existing = _scan_batches()
        if existing and self.batch_num < max(existing):
            larger = [n for n in existing if n > self.batch_num]
            self.batch_num = min(larger) if larger else self.batch_num
            self._switch_to(self.batch_num)
        else:
            # 超出最后一个 → 新建
            self.batch_num = max(existing) + 1 if existing else 1
            self._switch_to(self.batch_num)
            print("[SAMPLE] New batch_{:02d}".format(self.batch_num), flush=True)

    def _switch_to(self, num):
        self.batch_num = num
        self.batch_dir = os.path.join(SAMPLING_ROOT, "batch_{:02d}".format(num))
        os.makedirs(self.batch_dir, exist_ok=True)
        # 统计当前批次已有文件数 (R/G/B 三张算一组)
        existing_files = [f for f in os.listdir(self.batch_dir) if f.endswith(".jpg")] if os.path.isdir(self.batch_dir) else []
        self.count = len([f for f in existing_files if f.startswith("R_")])
        self.lbl_batch.config(text="batch_{:02d}".format(num))
        self.lbl_count.config(text="{} samples".format(self.count))
        self.lbl_status.config(text="Ready — space to capture", fg="#4f4")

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
            except KeyboardInterrupt: raise
            except Exception as e:
                print("[SAMPLE] preview err: {}".format(e), flush=True)
        self._preview_after = self.win.after(50, self._preview)

    def _capture(self):
        if self.capturing: return
        self.capturing = True; self._stop_preview(); self._shutter(True)
        self.lbl_status.config(text="...", fg="#ff0"); self.win.update()
        os.makedirs(self.batch_dir, exist_ok=True)
        self.win.after(100, self._do_capture)

    def _do_capture(self):
        batch_label = "batch_{:02d}".format(self.batch_num)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        Kr, Kg, Kb = _load_calib()

        crop_roi = None
        if os.path.exists(DETECT_ROI_FILE):
            try:
                with open(DETECT_ROI_FILE) as f: rois = json.load(f)
                if "crop" in rois:
                    rx, ry, rw, rh = rois["crop"]; crop_roi = (rx, ry, rw, rh)
            except: pass

        self.light.all_off()
        saved = 0
        for color in ["R","G","B"]:
            info = CHANNELS[color]
            self.lbl_status.config(text="[{}] {} {}nm".format(batch_label, info["label"], info["wavelength"]),
                fg="#f44" if color=="R" else "#4f4" if color=="G" else "#48f")
            self.win.update()
            self.light.on(color); time.sleep(0.5)
            f = self.cam.snap()
            self.light.off(color)
            if f is None: continue
            f = f.astype(np.float32)
            f[:,:,0] *= Kb; f[:,:,1] *= Kg; f[:,:,2] *= Kr
            f = np.clip(f,0,255).astype(np.uint8)
            if crop_roi:
                x, y, w, h = crop_roi; f = f[y:y+h, x:x+w]
            # save single-channel grayscale
            ch_idx = CHANNELS[color]["bgr_idx"]
            f_ch = f[:,:,ch_idx]
            name = "{}_{}.jpg".format(color, ts)
            cv2.imwrite(os.path.join(self.batch_dir, name), f_ch)
            saved += 1
            print("[SAMPLE] wrote: {}".format(os.path.join(self.batch_dir, name)), flush=True)

        self.light.all_off()
        if self.light.ser: self.light.on_white()
        self.count += 1
        self.lbl_count.config(text="{} samples".format(self.count))
        self.lbl_status.config(text="[{}] Saved x{}".format(batch_label, saved), fg="#8f8")
        print("[SAMPLE] [{}] #{} {} -> {} files".format(
            batch_label, self.count, ts, saved), flush=True)

        self._shutter(False); self.capturing = False
        self._start_preview()

    def _back(self):
        self.alive = False; self._stop_preview()
        if self.roi_selector: self.roi_selector.stop()
        if self.light.ser: self.light.all_off()
        self.win.destroy(); self.parent.deiconify()
