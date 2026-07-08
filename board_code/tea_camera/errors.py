"""错误处理"""

import traceback
import tkinter.messagebox as tkmb


def install(root):
    def _handler(exc_type, exc_val, exc_tb):
        if exc_type is KeyboardInterrupt:
            print("[EXIT] KeyboardInterrupt", flush=True)
            return
        try:
            msg = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            print("[FATAL] " + msg, flush=True)
        except:
            pass
        try:
            tkmb.showerror("Error", str(exc_val)[:800])
        except:
            pass
    root.report_callback_exception = _handler


def show(title, text):
    try:
        print("[ERROR] " + title + ": " + str(text), flush=True)
    except:
        pass
    try:
        tkmb.showerror(title, str(text)[:800])
    except:
        pass
