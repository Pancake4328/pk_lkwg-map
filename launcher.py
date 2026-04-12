import json
import os
import tkinter as tk
from tkinter import messagebox

import mss
import torch
from PIL import Image, ImageTk

import config
from main_ai import AIMapTrackerApp


APP_STATE_PATH = os.path.join(os.path.dirname(__file__), "launcher_state.json")
MIN_MINIMAP_SIZE = 16


def save_last_minimap(minimap_region):
    state = {"last_minimap": minimap_region}
    with open(APP_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def load_last_minimap():
    if not os.path.exists(APP_STATE_PATH):
        return None

    try:
        with open(APP_STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    minimap = data.get("last_minimap")
    if not isinstance(minimap, dict):
        return None

    required_keys = {"top", "left", "width", "height"}
    if not required_keys.issubset(minimap.keys()):
        return None

    try:
        return {
            "top": int(minimap["top"]),
            "left": int(minimap["left"]),
            "width": int(minimap["width"]),
            "height": int(minimap["height"]),
        }
    except (TypeError, ValueError):
        return None


def pick_minimap_region(parent):
    with mss.mss() as sct:
        monitor = sct.monitors[0]
        screen = sct.grab(monitor)

    screen_image = Image.frombytes("RGB", screen.size, screen.rgb)

    selector = tk.Toplevel(parent)
    selector.title("截图自动选区")
    selector.attributes("-topmost", True)
    selector.overrideredirect(True)
    selector.geometry(f"{monitor['width']}x{monitor['height']}+{monitor['left']}+{monitor['top']}")

    state = {
        "dragging": False,
        "start_x": 0,
        "start_y": 0,
        "end_x": 0,
        "end_y": 0,
        "confirmed": False,
        "selection": None,
        "rect_id": None,
        "info_id": None,
    }

    canvas = tk.Canvas(selector, width=monitor["width"], height=monitor["height"], highlightthickness=0, cursor="cross")
    canvas.pack(fill=tk.BOTH, expand=True)
    tk_image = ImageTk.PhotoImage(screen_image)
    canvas.create_image(0, 0, anchor=tk.NW, image=tk_image)
    canvas.image = tk_image

    help_text = "拖动鼠标框选小地图区域  Enter确认  Esc取消"
    canvas.create_rectangle(8, 8, 408, 36, fill="black", outline="")
    canvas.create_text(14, 22, text=help_text, fill="white", anchor=tk.W, font=("Microsoft YaHei", 10, "bold"))

    def normalized_rect():
        x1 = min(state["start_x"], state["end_x"])
        y1 = min(state["start_y"], state["end_y"])
        x2 = max(state["start_x"], state["end_x"])
        y2 = max(state["start_y"], state["end_y"])
        return x1, y1, x2, y2

    def update_info():
        if state["info_id"] is not None:
            canvas.delete(state["info_id"])

        if state["selection"] is None:
            return

        left, top, width, height = state["selection"]["left"], state["selection"]["top"], state["selection"]["width"], state["selection"]["height"]
        info = f"left={left}, top={top}, width={width}, height={height}"
        state["info_id"] = canvas.create_text(
            14, 48, text=info, fill="#00ff7f", anchor=tk.W, font=("Consolas", 11, "bold")
        )

    def draw_selection():
        if state["rect_id"] is not None:
            canvas.delete(state["rect_id"])

        x1, y1, x2, y2 = normalized_rect()
        state["rect_id"] = canvas.create_rectangle(x1, y1, x2, y2, outline="#ff3b30", width=3)

        width = x2 - x1
        height = y2 - y1
        if width >= MIN_MINIMAP_SIZE and height >= MIN_MINIMAP_SIZE:
            state["selection"] = {
                "left": monitor["left"] + x1,
                "top": monitor["top"] + y1,
                "width": width,
                "height": height,
            }
        else:
            state["selection"] = None

        update_info()

    def on_press(event):
        state["dragging"] = True
        state["start_x"] = event.x
        state["start_y"] = event.y
        state["end_x"] = event.x
        state["end_y"] = event.y
        draw_selection()

    def on_drag(event):
        if not state["dragging"]:
            return
        state["end_x"] = max(0, min(event.x, monitor["width"]))
        state["end_y"] = max(0, min(event.y, monitor["height"]))
        draw_selection()

    def on_release(_event):
        state["dragging"] = False

    def on_key(event):
        if event.keysym == "Return":
            if state["selection"] is None:
                messagebox.showerror("错误", "请先框选一个有效区域。", parent=selector)
                return
            state["confirmed"] = True
            selector.destroy()
        elif event.keysym == "Escape":
            selector.destroy()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    selector.bind("<Key>", on_key)
    selector.grab_set()
    selector.focus_force()
    parent.wait_window(selector)

    if not state["confirmed"]:
        return None

    return state["selection"]


def apply_minimap_region(minimap_region):
    config.MINIMAP = {
        "top": int(minimap_region["top"]),
        "left": int(minimap_region["left"]),
        "width": int(minimap_region["width"]),
        "height": int(minimap_region["height"]),
    }


def format_minimap_text(minimap):
    if not minimap:
        return "使用上一次坐标 (暂无)"
    return (
        f"使用上一次坐标 (top={minimap['top']}, left={minimap['left']}, "
        f"w={minimap['width']}, h={minimap['height']})"
    )


class StartupApp:
    def __init__(self, root):
        self.root = root
        self.root.title("地图跟点启动器")
        self.root.geometry("500x240+900+220")
        self.root.attributes("-topmost", True)

        self.device_var = tk.StringVar(value="cpu")
        self.last_minimap = load_last_minimap()
        self.capture_var = tk.StringVar(value="last" if self.last_minimap else "pick")

        main_frame = tk.Frame(root, padx=16, pady=14)
        main_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(main_frame, text="1) 选择计算设备", font=("Microsoft YaHei", 10, "bold")).pack(anchor="w")
        device_frame = tk.Frame(main_frame)
        device_frame.pack(anchor="w", pady=(6, 12))
        tk.Radiobutton(device_frame, text="CPU", variable=self.device_var, value="cpu").pack(side=tk.LEFT, padx=(0, 16))
        gpu_text = "GPU (CUDA)" if torch.cuda.is_available() else "GPU (CUDA, 当前不可用)"
        tk.Radiobutton(
            device_frame,
            text=gpu_text,
            variable=self.device_var,
            value="cuda",
            state=tk.NORMAL if torch.cuda.is_available() else tk.DISABLED,
        ).pack(side=tk.LEFT)

        tk.Label(main_frame, text="2) 选择截图坐标来源", font=("Microsoft YaHei", 10, "bold")).pack(anchor="w")
        source_frame = tk.Frame(main_frame)
        source_frame.pack(anchor="w", pady=(6, 12))
        tk.Radiobutton(source_frame, text="自动截图选区", variable=self.capture_var, value="pick").pack(anchor="w")
        self.last_radio = tk.Radiobutton(
            source_frame,
            text=format_minimap_text(self.last_minimap),
            variable=self.capture_var,
            value="last",
            state=tk.NORMAL if self.last_minimap else tk.DISABLED,
        )
        self.last_radio.pack(anchor="w")

        tk.Label(main_frame, text="3) 当前将启动 AI LoFTR 跟踪器", font=("Microsoft YaHei", 10, "bold")).pack(
            anchor="w", pady=(0, 16)
        )

        tk.Button(main_frame, text="启动", command=self.on_start, width=18).pack()

    def on_start(self):
        chosen_source = self.capture_var.get()
        if chosen_source == "pick":
            self.root.withdraw()
            try:
                minimap = pick_minimap_region(self.root)
            finally:
                self.root.deiconify()
                self.root.lift()
                self.root.attributes("-topmost", True)

            if minimap is None:
                messagebox.showinfo("提示", "你取消了截图选区。")
                return
            save_last_minimap(minimap)
            self.last_minimap = minimap
            self.last_radio.config(text=format_minimap_text(minimap), state=tk.NORMAL)
        else:
            minimap = self.last_minimap
            if minimap is None:
                messagebox.showerror("错误", "没有可用的上一次坐标，请先选择“自动截图选区”。")
                return

        if minimap["width"] < MIN_MINIMAP_SIZE or minimap["height"] < MIN_MINIMAP_SIZE:
            messagebox.showerror("错误", "截图区域过小，请重新选择。")
            return

        apply_minimap_region(minimap)
        self.root.destroy()
        launch_tracker(self.device_var.get())


def launch_tracker(device):
    root = tk.Tk()
    app = AIMapTrackerApp(root, device_preference=device)
    root.mainloop()
    return app


def main():
    root = tk.Tk()
    StartupApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
