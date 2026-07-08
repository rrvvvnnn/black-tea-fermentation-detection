#!/usr/bin/env python3
"""calibration_app.py — 多光谱亮度校准"""

import io, os, cv2, time, json, tkinter as tk
import numpy as np
from datetime import datetime
from PIL import Image
from PIL import ImageTk

from .config import (BG, ACCENT, CALIB_ROI_FILE, CALIB_COEF_FILE, CHANNELS)
from .hardware import Camera, Light
from .roi_widget import ROISelector
from .errors import show


class CalibrationApp:
    def __init__(self, parent, cam, light):
        self.parent = parent; self.cam = cam; self.light = light
        self.win = tk.Toplevel(parent)
        self.win.title("Multi-Spectral Calibration")
        self.win.configure(bg=BG)
        self.win.geometry("900x600")
        self._tk_refs = []; self._alive = True
        self._build()
        self.win.protocol("WM_DELETE_WINDOW", self._back)
        if self.light.ser: self.light.on_white()
        self.roi_selector = ROISelector(
            canvas=self.canvas, roi_file=CALIB_ROI_FILE, roi_key="cream",
            get_frame_fn=self.cam.get, status_label=self.lbl_status,
            rect_color="#0f0", on_saved=lambda _: None)
        self._preview()

    def _build(self):
        tk.Label(self.win, text="Multi-Spectral Calibration",
                 fg="#ffa500", bg=BG, font=("",14,"bold")).pack(pady=(10,5))
        tk.Label(self.win, text="Place cream white card in ROI -> Calibrate -> done",
                 fg="#888", bg=BG, font=("",8)).pack()
        self.lbl_status = tk.Label(self.win, text="", fg="#fff", bg=BG, font=("",10))
        self.lbl_status.pack(pady=5)
        self.canvas = tk.Canvas(self.win, bg="#000", highlightthickness=0, height=280)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10)
        self.result_frame = tk.Frame(self.win, bg="#111")
        self.result_frame.pack(fill=tk.X, padx=10, pady=5)
        self.lbl_result = tk.Label(self.result_frame, text="", fg="#ccc", bg="#111", font=("",9))
        self.lbl_result.pack()
        btn_frm = tk.Frame(self.win, bg=BG); btn_frm.pack(pady=10)
        tk.Button(btn_frm, text="Calibrate (R/G/B one by one)", font=("",10,"bold"),
                  fg="#fff", bg="#cc7700", activebackground="#ee9900",
                  relief=tk.FLAT, padx=16, pady=6,
                  command=self._calibrate).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frm, text="Set ROI", font=("",9),
                  fg="#aaa", bg="#333", activebackground="#555",
                  relief=tk.FLAT, padx=12, pady=6,
                  command=self._set_roi).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frm, text="Back", font=("",9),
                  fg="#aaa", bg="#333", activebackground="#555",
                  relief=tk.FLAT, padx=12, pady=6,
                  command=self._back).pack(side=tk.LEFT, padx=5)

    def _preview(self):
        if not self._alive: return
        try:
            self.cam.grab()
            frame = self.cam.get()
            if frame is not None:
                cw = self.canvas.winfo_width(); ch = self.canvas.winfo_height()
                if cw > 10 and ch > 10:
                    fh, fw = frame.shape[:2]; s = min(cw/fw, ch/fh)
                    nw, nh = int(fw*s), int(fh*s)
                    if nw > 0 and nh > 0:
                        r = cv2.resize(frame, (nw, nh))
                        _, j = cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY,75])
                        img = Image.open(io.BytesIO(j.tobytes()))
                        tk_img = ImageTk.PhotoImage(img)
                        self._tk_refs.append(tk_img)
                        self.canvas.delete("p")
                        self.canvas.create_image(cw//2, ch//2, image=tk_img,
                                                 anchor=tk.CENTER, tags="p")
        except Exception as e:
            print("[CALIB] preview err: {}".format(e), flush=True)
        self._after_id = self.win.after(50, self._preview)

    def _set_roi(self):
        if self.roi_selector.is_active(): self.roi_selector.stop()
        self.roi_selector.start()

    def _calibrate(self):
        try:
            self._calibrate_impl()
        except Exception as e:
            import traceback; tb = traceback.format_exc()
            show("Calibration Error", str(e)[:200])
            print("[CALIB] {}\n{}".format(e, tb), flush=True)

    def _calibrate_impl(self):
        # 检查 ROI
        if not os.path.exists(CALIB_ROI_FILE):
            self.lbl_status.config(text="No ROI! Set ROI first.", fg="#f44"); return
        with open(CALIB_ROI_FILE) as f: rois = json.load(f)
        if "cream" not in rois:
            self.lbl_status.config(text="No cream ROI!", fg="#f44"); return
        x, y, rw, rh = rois["cream"]

        self.lbl_status.config(text="Calibrating...", fg="#ff0")
        self.win.update()

        responses = {}
        for color in ["R", "G", "B"]:
            info = CHANNELS[color]
            self.lbl_status.config(text="Lighting {} {}nm...".format(info["label"], info["wavelength"]),
                                   fg="#f44" if color=="R" else "#4f4" if color=="G" else "#48f")
            self.win.update()

            self.light.all_off()
            time.sleep(0.1)
            self.light.on(color)
            time.sleep(0.5)

            frame = self.cam.snap()
            self.light.off(color)

            if frame is None:
                self.lbl_status.config(text="Snap failed for {}!".format(color), fg="#f44")
                return

            # 取 ROI
            patch = frame[y:y+rh, x:x+rw]
            if patch.size == 0:
                self.lbl_status.config(text="ROI out of bounds!", fg="#f44"); return

            # 读取对应通道的均值 (OpenCV BGR)
            bgr_idx = CHANNELS[color]["bgr_idx"]
            mean_val = float(np.mean(patch[:,:,bgr_idx]))
            responses[color] = mean_val
            print("  {} light: {} channel mean = {:.1f}".format(color, color, mean_val))

        self.light.all_off()
        if self.light.ser: self.light.on_white()

        rm = responses["R"]; gm = responses["G"]; bm = responses["B"]

        # 以 G 为基准，算每个通道的修正系数
        ref = max(gm, 1.0)
        Kr = ref / max(rm, 1.0)
        Kg = 1.0
        Kb = ref / max(bm, 1.0)

        coef = {"Kr": round(Kr,4), "Kg": round(Kg,4), "Kb": round(Kb,4),
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "raw_responses": {"R": round(rm,1), "G": round(gm,1), "B": round(bm,1)}}
        with open(CALIB_COEF_FILE, "w") as f: json.dump(coef, f, indent=2)

        self.lbl_status.config(text="Calibrated! Kr={:.3f} Kg={:.3f} Kb={:.3f}".format(Kr,Kg,Kb), fg="#4f4")
        result  = "White card response under each color:\n"
        result += "  R light -> R channel: {:.1f}\n".format(rm)
        result += "  G light -> G channel: {:.1f}\n".format(gm)
        result += "  B light -> B channel: {:.1f}\n".format(bm)
        result += "\nCorrection (normalized to G):\n"
        result += "  Kr={:.3f}   Kg={:.3f}   Kb={:.3f}".format(Kr, Kg, Kb)
        self.lbl_result.config(text=result, fg="#4f4")

    def _back(self):
        self._alive = False
        if hasattr(self, "_after_id"): self.win.after_cancel(self._after_id)
        if self.roi_selector: self.roi_selector.stop()
        if self.light.ser: self.light.all_off()
        self.win.destroy(); self.parent.deiconify()
