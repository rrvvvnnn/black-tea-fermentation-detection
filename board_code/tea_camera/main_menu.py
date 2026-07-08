#!/usr/bin/env python3
"""main_menu.py"""

import sys, tkinter as tk
from .config import BG, ACCENT
from .hardware import Camera, Light
from .calibration_app import CalibrationApp
from .detection_app import DetectApp
from .sampling_app import SamplingApp
from .errors import install as install_error_handler, show


class MainMenu:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Tea Detection System")
        self.root.configure(bg=BG)
        self.root.geometry("900x520")
        self.root.minsize(640, 400)
        install_error_handler(self.root)

        self.cam = Camera()
        if not self.cam.open():
            tk.Label(self.root, text="No Camera", fg="red", bg=BG,
                     font=("", 14)).pack(expand=True)
            self.root.mainloop()
            sys.exit(1)

        self.light = Light()
        self.light.open()

        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.mainloop()

    def _build(self):
        tk.Label(self.root, text="Tea Fermentation Detection System",
                 fg="#ccc", bg=BG, font=("", 16, "bold")).pack(pady=(40, 10))
        tk.Label(self.root, text="Black Tea Fermentation Stage Detection",
                 fg="#666", bg=BG, font=("", 9)).pack(pady=(0, 30))

        btn_frm = tk.Frame(self.root, bg=BG)
        btn_frm.pack(expand=True)

        def make_card(label, desc, btn_text, color, cmd):
            frm = tk.Frame(btn_frm, bg="#111", bd=2, relief=tk.SOLID, padx=20, pady=20)
            frm.pack(side=tk.LEFT, padx=10)
            tk.Label(frm, text=label, fg=color, bg="#111",
                     font=("", 14, "bold")).pack()
            tk.Label(frm, text=desc, fg="#888", bg="#111", font=("", 9)).pack(pady=10)
            tk.Button(frm, text=btn_text, font=("", 10, "bold"),
                      fg="#fff", bg=color, activebackground=color,
                      relief=tk.FLAT, padx=20, pady=8,
                      command=cmd).pack(pady=5)

        make_card("Color Calibration",
                   "Calibrate light balance\nusing white card",
                   "Start Calibration", "#cc7700", self._open_calib)

        make_card("Detection",
                   "Capture R/G/B multi-spectral\nand analyze fermentation",
                   "Start Detection", ACCENT, self._open_detect)

        make_card("Sampling",
                   "Capture to ~/tea_sampling/\nflat folder, no analysis",
                   "Start Sampling", "#3366cc", self._open_sampling)

        status = tk.Label(self.root,
                          text="Camera: OK  |  Light: {}".format(
                              "OK" if self.light.ser else "N/A"),
                          fg="#555", bg=BG, font=("", 8))
        status.pack(side=tk.BOTTOM, pady=10)

    def _open_calib(self):
        try:
            self.root.withdraw()
            CalibrationApp(self.root, self.cam, self.light)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print("[MAIN] calib error:\n" + tb, flush=True)
            show("Calibration Error", str(e) + "\n" + tb[:400])
            self.root.deiconify()

    def _open_detect(self):
        try:
            self.root.withdraw()
            DetectApp(self.root, self.cam, self.light)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print("[MAIN] detect error:\n" + tb, flush=True)
            show("Detection Error", str(e) + "\n" + tb[:400])
            self.root.deiconify()

    def _open_sampling(self):
        try:
            self.root.withdraw()
            SamplingApp(self.root, self.cam, self.light)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print("[MAIN] sampling error:\n" + tb, flush=True)
            show("Sampling Error", str(e) + "\n" + tb[:400])
            self.root.deiconify()

    def _close(self):
        self.light.close()
        self.cam.close()
        self.root.destroy()
        sys.exit(0)
