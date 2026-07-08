#!/usr/bin/env python3
"""
roi_widget.py — 可复用的 ROI 框选组件
在 Canvas 预览上拖拽矩形 → 显示 ✓/✗ 按钮 → 确认后保存坐标
"""

import os, json, tkinter as tk


class ROISelector:

    def __init__(self, canvas, roi_file, roi_key,
                 get_frame_fn=None, status_label=None,
                 rect_color="#0f0", on_saved=None):
        self.canvas = canvas
        self.roi_file = roi_file
        self.roi_key = roi_key
        self.get_frame_fn = get_frame_fn or (lambda: None)
        self.status_label = status_label
        self.rect_color = rect_color
        self.on_saved = on_saved

        self._drag_start = None
        self._drag_rect_id = None
        self._confirm_rect_id = None
        self._confirm_items = []
        self._pending_roi = None
        self._active = False

    def start(self):
        self._cleanup()
        self._active = True
        self.canvas.config(cursor="crosshair")
        self._say("Drag rectangle to select area...", "#ff0")
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    def stop(self):
        self._active = False
        self._cleanup()
        self.canvas.config(cursor="")
        self.canvas.unbind("<ButtonPress-1>")
        self.canvas.unbind("<B1-Motion>")
        self.canvas.unbind("<ButtonRelease-1>")

    def is_active(self):
        return self._active

    def _say(self, text, color="#ccc"):
        if self.status_label:
            self.status_label.config(text=text, fg=color)

    def _cleanup(self):
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None
        if self._confirm_rect_id:
            self.canvas.delete(self._confirm_rect_id)
            self._confirm_rect_id = None
        self._pending_roi = None
        self._clear_confirm()

    def _clear_confirm(self):
        for item in self._confirm_items:
            if item[0] == "window":
                try:
                    item[1].destroy()
                except tk.TclError:
                    pass
            elif item[0] == "rect":
                self.canvas.delete(item[1])
        self._confirm_items = []

    def _canvas_to_image(self, cx1, cy1, cx2, cy2):
        frame = self.get_frame_fn()
        if frame is None:
            return {"x": min(cx1, cx2), "y": min(cy1, cy2),
                    "w": abs(cx2 - cx1), "h": abs(cy2 - cy1)}
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        fh, fw = frame.shape[:2]
        s = min(cw / fw, ch / fh)
        ox, oy = (cw - int(fw * s)) // 2, (ch - int(fh * s)) // 2
        ix1 = max(0, int((min(cx1, cx2) - ox) / s))
        iy1 = max(0, int((min(cy1, cy2) - oy) / s))
        ix2 = min(fw, int((max(cx1, cx2) - ox) / s))
        iy2 = min(fh, int((max(cy1, cy2) - oy) / s))
        return {"x": ix1, "y": iy1, "w": ix2 - ix1, "h": iy2 - iy1}

    def _on_press(self, event):
        self._drag_start = (event.x, event.y)
        self._clear_confirm()
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        x1, y1 = self._drag_start
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.canvas.create_rectangle(
            x1, y1, event.x, event.y,
            outline=self.rect_color, width=2, dash=(4, 2))

    def _on_release(self, event):
        self.canvas.config(cursor="")
        self.canvas.unbind("<ButtonPress-1>")
        self.canvas.unbind("<B1-Motion>")
        self.canvas.unbind("<ButtonRelease-1>")
        if self._drag_start is None:
            self._active = False
            return
        x1, y1 = self._drag_start
        x2, y2 = event.x, event.y
        if abs(x2 - x1) < 15 or abs(y2 - y1) < 15:
            if self._drag_rect_id:
                self.canvas.delete(self._drag_rect_id)
                self._drag_rect_id = None
            self._say("Area too small, try again", "#f44")
            self._active = False
            return
        self._pending_roi = (x1, y1, x2, y2)
        self._show_confirm(x2, y2)

    def _show_confirm(self, x, y):
        self._clear_confirm()
        bx = x + 8
        by = y + 8
        btn_ok = tk.Button(self.canvas, text="V", font=("", 14, "bold"),
                           fg="#0f0", bg="#111", activeforeground="#0f0",
                           activebackground="#333", relief=tk.FLAT,
                           padx=6, pady=1, bd=0, command=self._confirm)
        cw_id = self.canvas.create_window(bx, by, window=btn_ok, anchor="nw",
                                          tags="roi_btn")
        self._confirm_items.append(("window", btn_ok, cw_id))
        btn_no = tk.Button(self.canvas, text="X", font=("", 14, "bold"),
                           fg="#f44", bg="#111", activeforeground="#f44",
                           activebackground="#333", relief=tk.FLAT,
                           padx=6, pady=1, bd=0, command=self._cancel)
        cx_id = self.canvas.create_window(bx + 40, by, window=btn_no, anchor="nw",
                                          tags="roi_btn")
        self._confirm_items.append(("window", btn_no, cx_id))

    def _confirm(self):
        if self._pending_roi is None:
            return
        x1, y1, x2, y2 = self._pending_roi
        roi = self._canvas_to_image(x1, y1, x2, y2)
        rois = {}
        if os.path.exists(self.roi_file):
            try:
                with open(self.roi_file) as f:
                    rois = json.load(f)
            except (json.JSONDecodeError, IOError):
                rois = {}
        rois[self.roi_key] = [roi["x"], roi["y"], roi["w"], roi["h"]]
        try:
            with open(self.roi_file, "w") as f:
                json.dump(rois, f, indent=2)
            self._say("ROI saved: {}x{} px  ({})".format(roi["w"], roi["h"], self.roi_key), "#4f4")
            print("[ROI] saved to {}  key={}  roi={}".format(self.roi_file, self.roi_key, roi))
        except (PermissionError, IOError) as e:
            self._say("Save failed: {}".format(e), "#f44")
            print("[ROI] ERROR saving: {}".format(e))
            self._cancel()
            return
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None
        if self._confirm_rect_id:
            self.canvas.delete(self._confirm_rect_id)
        self._confirm_rect_id = self.canvas.create_rectangle(
            x1, y1, x2, y2, outline=self.rect_color, width=2)
        self._clear_confirm()
        self._drag_start = None
        self._active = False
        if self.on_saved:
            self.on_saved(roi)

    def _cancel(self):
        self._pending_roi = None
        self._clear_confirm()
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None
        self._drag_start = None
        self._active = False
        self._say("Selection cancelled", "#888")
