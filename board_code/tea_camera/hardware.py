#!/usr/bin/env python3
"""hardware.py"""

import time, cv2, serial
from .config import SERIAL_PORT, BAUDRATE, CHANNELS


class Light:
    def __init__(self):
        self.ser = None
    def open(self):
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0.5)
            return True
        except:
            return False
    def close(self):
        self.all_off()
        if self.ser:
            self.ser.close()
            self.ser = None
    def _send(self, cmd):
        if self.ser:
            self.ser.write(cmd.encode())
            self.ser.flush()
            time.sleep(0.02)
    def on(self, color):
        for ch in CHANNELS[color]["ch"]:
            self._send("S{}040#".format(ch))
    def off(self, color):
        for ch in CHANNELS[color]["ch"]:
            self._send("S{}000#".format(ch))
    def on_white(self):
        for c in ["A","B","C","D","E","F"]:
            self._send("S{}080#".format(c))
    def all_off(self):
        for c in ["A","B","C","D","E","F"]:
            self._send("S{}000#".format(c))


class Camera:
    def __init__(self, target_w=1280, target_h=720):
        self.cap = None; self.frame = None; self.cam_id = None
        self.target_w = target_w; self.target_h = target_h
    def open(self):
        tried = set()
        for cid in [25] + list(range(31, -1, -1)):
            if cid in tried: continue
            tried.add(cid)
            cap = cv2.VideoCapture(cid)
            if not cap.isOpened(): continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_h)
            ret, _ = cap.read()
            if not ret: cap.release(); continue
            if cid == 23: cap.release(); continue
            self.cap = cap; self.cam_id = cid
            print("Camera: /dev/video{}".format(cid)); return True
        return False
    def snap(self):
        if self.cap is None: return None
        for _ in range(5): self.cap.read()
        ret, f = self.cap.read()
        return f if ret else None
    def grab(self):
        if self.cap is None: return
        ret, f = self.cap.read()
        if ret and f is not None: self.frame = f
    def get(self):
        if self.frame is None: return None
        return self.frame.copy()
    def read(self):
        if self.cap is None: return None
        ret, f = self.cap.read()
        return f if ret else None
    def close(self):
        if self.cap: self.cap.release(); self.cap = None
