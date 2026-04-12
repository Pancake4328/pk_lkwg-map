import json
import os
import tkinter as tk
from tkinter import messagebox

import cv2
import mss
import torch
from PIL import Image, ImageTk

import config
from main_ai import AIMapTrackerApp


APP_STATE_PATH = os.path.join(os.path.dirname(__file__), "launcher_state.json")
MIN_MINIMAP_SIZE = 16
MIN_PRIORITY_SIZE = 32


def save_state(last_minimap=None, priority_regions=None):
    state = {}
    if last_minimap is not None:
        state["last_minimap"] = last_minimap
    if priority_regions is not None:
        state["priority_regions"] = priority_regions

    with open(APP_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def load_state():
    if not os.path.exists(APP_STATE_PATH):
        return {}

    try:
        with open(APP_STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def normalize_rect(rect):
    required_keys = {"top", "left", "width", "height"}
    if not isinstance(rect, dict) or not required_keys.issubset(rect.keys()):
        return None
    try:
        normalized = {
            "top": int(rect["top"]),
            "left": int(rect["left"]),
            "width": int(rect["width"]),
            "height": int(rect["height"]),
        }
    except (TypeError, ValueError):
        return None

    if normalized["width"] <= 0 or normalized["height"] <= 0:
        return None
    return normalized


def load_last_minimap():
    state = load_state()
    return normalize_rect(state.get("last_minimap"))


def load_priority_regions():
    state = load_state()
    raw_regions = state.get("priority_regions")
    if not isinstance(raw_regions, list):
        return []

    regions = []
    for item in raw_regions:
        normalized = normalize_rect(item)
        if normalized is not None:
            regions.append(normalized)
    return regions


def save_last_minimap(minimap_region):
    state = load_state()
    state["last_minimap"] = minimap_region
    with open(APP_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def save_priority_regions(priority_regions):
    state = load_state()
    state["priority_regions"] = priority_regions
    with open(APP_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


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

        left, top, width, height = (
            state["selection"]["left"],
            state["selection"]["top"],
            state["selection"]["width"],
            state["selection"]["height"],
        )
        info = f"left={left}, top={top}, width={width}, height={height}"
        state["info_id"] = canvas.create_text(14, 48, text=info, fill="#00ff7f", anchor=tk.W, font=("Consolas", 11, "bold"))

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


def pick_priority_regions(parent, existing_regions):
    base_image = cv2.imread(config.DISPLAY_MAP_PATH)
    if base_image is None:
        messagebox.showerror("错误", f"找不到显示地图: {config.DISPLAY_MAP_PATH}", parent=parent)
        return None

    map_h, map_w = base_image.shape[:2]
    max_side = max(map_w, map_h)
    preview_side = 1100
    base_scale = 1.0 if max_side <= preview_side else preview_side / float(max_side)
    preview_w = max(1, int(map_w * base_scale))
    preview_h = max(1, int(map_h * base_scale))
    resample_high = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    source_img = Image.fromarray(cv2.cvtColor(base_image, cv2.COLOR_BGR2RGB))

    selector = tk.Toplevel(parent)
    selector.title("优先搜索区域设置")
    selector.attributes("-topmost", True)
    selector.geometry(f"{preview_w}x{min(preview_h + 80, preview_h + 120)}+200+120")

    top_bar = tk.Frame(selector, bg="#222")
    top_bar.pack(fill=tk.X)
    help_label = tk.Label(
        top_bar,
        text="拖动框选可添加多个高优先区域  滚轮缩放  按住空格拖动平移  Enter保存  BackSpace撤销  C清空  Esc取消",
        bg="#222",
        fg="#fff",
        padx=8,
        pady=6,
        anchor="w",
    )
    help_label.pack(fill=tk.X)
    status_var = tk.StringVar(value="区域: 0  缩放: 1.00x")
    status_label = tk.Label(top_bar, textvariable=status_var, bg="#222", fg="#8fd3ff", padx=8, pady=0, anchor="w")
    status_label.pack(fill=tk.X)

    canvas = tk.Canvas(selector, width=preview_w, height=preview_h, highlightthickness=0, cursor="cross")
    canvas.pack(fill=tk.BOTH, expand=True)

    state = {
        "scale": base_scale,
        "viewport_x": 0.0,
        "viewport_y": 0.0,
        "zoom_min": base_scale,
        "zoom_max": max(base_scale * 8.0, 2.0),
        "scaled_cache": None,
        "image_id": None,
        "tk_img": None,
        "space_down": False,
        "panning": False,
        "pan_start_x": 0,
        "pan_start_y": 0,
        "pan_origin_vx": 0.0,
        "pan_origin_vy": 0.0,
        "dragging": False,
        "start_x": 0,
        "start_y": 0,
        "end_x": 0,
        "end_y": 0,
        "regions": [],
        "confirmed": False,
    }

    for r in existing_regions:
        normalized = normalize_rect(r)
        if normalized is None:
            continue
        left = max(0, min(map_w - 1, normalized["left"]))
        top = max(0, min(map_h - 1, normalized["top"]))
        right = min(map_w, left + normalized["width"])
        bottom = min(map_h, top + normalized["height"])
        if right - left < 1 or bottom - top < 1:
            continue
        state["regions"].append({"left": left, "top": top, "width": right - left, "height": bottom - top})

    def get_scaled_size():
        return max(preview_w, int(map_w * state["scale"])), max(preview_h, int(map_h * state["scale"]))

    def clamp_viewport():
        scaled_w, scaled_h = get_scaled_size()
        max_vx = max(0.0, scaled_w - preview_w)
        max_vy = max(0.0, scaled_h - preview_h)
        state["viewport_x"] = max(0.0, min(state["viewport_x"], max_vx))
        state["viewport_y"] = max(0.0, min(state["viewport_y"], max_vy))

    def get_scaled_image():
        scaled_w, scaled_h = get_scaled_size()
        cache = state["scaled_cache"]
        if cache and cache["w"] == scaled_w and cache["h"] == scaled_h:
            return cache["img"], scaled_w, scaled_h
        scaled_img = source_img.resize((scaled_w, scaled_h), resample_high)
        state["scaled_cache"] = {"w": scaled_w, "h": scaled_h, "img": scaled_img}
        return scaled_img, scaled_w, scaled_h

    def map_to_canvas(mx, my):
        sx = mx * state["scale"] - state["viewport_x"]
        sy = my * state["scale"] - state["viewport_y"]
        return sx, sy

    def canvas_to_map(cx, cy):
        ccx = max(0, min(cx, preview_w))
        ccy = max(0, min(cy, preview_h))
        mx = (state["viewport_x"] + ccx) / state["scale"]
        my = (state["viewport_y"] + ccy) / state["scale"]
        return mx, my

    def redraw_view():
        clamp_viewport()
        scaled_img, scaled_w, scaled_h = get_scaled_image()
        vx = int(round(state["viewport_x"]))
        vy = int(round(state["viewport_y"]))
        vx = max(0, min(vx, max(0, scaled_w - preview_w)))
        vy = max(0, min(vy, max(0, scaled_h - preview_h)))
        state["viewport_x"] = float(vx)
        state["viewport_y"] = float(vy)

        view = scaled_img.crop((vx, vy, vx + preview_w, vy + preview_h))
        state["tk_img"] = ImageTk.PhotoImage(view)
        if state["image_id"] is None:
            state["image_id"] = canvas.create_image(0, 0, anchor=tk.NW, image=state["tk_img"])
        else:
            canvas.itemconfig(state["image_id"], image=state["tk_img"])
        canvas.image = state["tk_img"]

        canvas.delete("overlay")
        for rect in state["regions"]:
            x1, y1 = map_to_canvas(rect["left"], rect["top"])
            x2, y2 = map_to_canvas(rect["left"] + rect["width"], rect["top"] + rect["height"])
            if x2 < 0 or y2 < 0 or x1 > preview_w or y1 > preview_h:
                continue
            canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff7f", width=2, tags="overlay")

        if state["dragging"]:
            x1 = min(state["start_x"], state["end_x"])
            y1 = min(state["start_y"], state["end_y"])
            x2 = max(state["start_x"], state["end_x"])
            y2 = max(state["start_y"], state["end_y"])
            canvas.create_rectangle(x1, y1, x2, y2, outline="#ff3b30", width=2, tags="overlay")

        zoom_ratio = state["scale"] / max(base_scale, 1e-8)
        status_var.set(f"区域: {len(state['regions'])}  缩放: {zoom_ratio:.2f}x")
        canvas.config(cursor="fleur" if state["space_down"] or state["panning"] else "cross")

    def commit_region():
        x1 = min(state["start_x"], state["end_x"])
        y1 = min(state["start_y"], state["end_y"])
        x2 = max(state["start_x"], state["end_x"])
        y2 = max(state["start_y"], state["end_y"])
        mx1, my1 = canvas_to_map(x1, y1)
        mx2, my2 = canvas_to_map(x2, y2)
        left = int(max(0, min(mx1, mx2)))
        top = int(max(0, min(my1, my2)))
        right = int(min(map_w, max(mx1, mx2)))
        bottom = int(min(map_h, max(my1, my2)))
        width = right - left
        height = bottom - top
        if width < MIN_PRIORITY_SIZE or height < MIN_PRIORITY_SIZE:
            return

        rect = {"left": left, "top": top, "width": width, "height": height}
        state["regions"].append(rect)
        redraw_view()

    def on_press(event):
        if state["space_down"]:
            state["panning"] = True
            state["pan_start_x"] = max(0, min(event.x, preview_w))
            state["pan_start_y"] = max(0, min(event.y, preview_h))
            state["pan_origin_vx"] = state["viewport_x"]
            state["pan_origin_vy"] = state["viewport_y"]
            redraw_view()
            return

        state["dragging"] = True
        state["start_x"] = max(0, min(event.x, preview_w))
        state["start_y"] = max(0, min(event.y, preview_h))
        state["end_x"] = state["start_x"]
        state["end_y"] = state["start_y"]
        redraw_view()

    def on_drag(event):
        if state["panning"]:
            cur_x = max(0, min(event.x, preview_w))
            cur_y = max(0, min(event.y, preview_h))
            dx = cur_x - state["pan_start_x"]
            dy = cur_y - state["pan_start_y"]
            state["viewport_x"] = state["pan_origin_vx"] - dx
            state["viewport_y"] = state["pan_origin_vy"] - dy
            redraw_view()
            return

        if not state["dragging"]:
            return
        state["end_x"] = max(0, min(event.x, preview_w))
        state["end_y"] = max(0, min(event.y, preview_h))
        redraw_view()

    def on_release(_event):
        if state["panning"]:
            state["panning"] = False
            redraw_view()
            return

        if not state["dragging"]:
            return
        state["dragging"] = False
        commit_region()
        redraw_view()

    def zoom_at(canvas_x, canvas_y, zoom_in):
        zoom_factor = 1.15 if zoom_in else (1.0 / 1.15)
        old_scale = state["scale"]
        new_scale = max(state["zoom_min"], min(state["zoom_max"], old_scale * zoom_factor))
        if abs(new_scale - old_scale) < 1e-8:
            return

        cx = max(0, min(canvas_x, preview_w))
        cy = max(0, min(canvas_y, preview_h))
        map_x, map_y = canvas_to_map(cx, cy)

        state["scale"] = new_scale
        state["scaled_cache"] = None
        state["viewport_x"] = map_x * new_scale - cx
        state["viewport_y"] = map_y * new_scale - cy
        redraw_view()

    def on_mousewheel(event):
        if event.delta == 0:
            return
        zoom_at(event.x, event.y, zoom_in=(event.delta > 0))

    def on_zoom_button(event, zoom_in):
        zoom_at(event.x, event.y, zoom_in=zoom_in)

    def on_key(event):
        key = event.keysym
        if key == "space":
            state["space_down"] = True
            redraw_view()
            return
        if key == "Return":
            state["confirmed"] = True
            selector.destroy()
            return
        if key == "Escape":
            selector.destroy()
            return
        if key == "BackSpace":
            if state["regions"]:
                state["regions"].pop()
                redraw_view()
            return
        if key.lower() == "c":
            state["regions"].clear()
            redraw_view()
            return

    def on_key_release(event):
        if event.keysym != "space":
            return
        state["space_down"] = False
        if state["panning"]:
            state["panning"] = False
        redraw_view()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<MouseWheel>", on_mousewheel)
    canvas.bind("<Button-4>", lambda e: on_zoom_button(e, True))
    canvas.bind("<Button-5>", lambda e: on_zoom_button(e, False))
    selector.bind("<Key>", on_key)
    selector.bind("<KeyRelease>", on_key_release)
    selector.grab_set()
    selector.focus_force()
    redraw_view()
    parent.wait_window(selector)

    if not state["confirmed"]:
        return None

    return [r.copy() for r in state["regions"]]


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


def format_priority_text(regions):
    return f"已保存高优先区域: {len(regions)} 个"


class StartupApp:
    def __init__(self, root):
        self.root = root
        self.root.title("地图跟点启动器")
        self.root.geometry("560x320+900+220")
        self.root.attributes("-topmost", True)

        self.device_var = tk.StringVar(value="cpu")
        self.last_minimap = load_last_minimap()
        self.priority_regions = load_priority_regions()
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

        tk.Label(main_frame, text="3) 高优先匹配区域", font=("Microsoft YaHei", 10, "bold")).pack(anchor="w")
        priority_frame = tk.Frame(main_frame)
        priority_frame.pack(anchor="w", pady=(6, 12), fill=tk.X)
        self.priority_info = tk.Label(priority_frame, text=format_priority_text(self.priority_regions), anchor="w")
        self.priority_info.pack(side=tk.LEFT)
        tk.Button(priority_frame, text="设置区域", command=self.on_set_priority).pack(side=tk.RIGHT)

        tk.Label(main_frame, text="4) 当前将启动 AI LoFTR 跟踪器", font=("Microsoft YaHei", 10, "bold")).pack(
            anchor="w", pady=(0, 16)
        )
        tk.Button(main_frame, text="启动", command=self.on_start, width=18).pack()

    def on_set_priority(self):
        self.root.withdraw()
        try:
            regions = pick_priority_regions(self.root, self.priority_regions)
        finally:
            self.root.deiconify()
            self.root.lift()
            self.root.attributes("-topmost", True)

        if regions is None:
            return

        self.priority_regions = regions
        save_priority_regions(self.priority_regions)
        self.priority_info.config(text=format_priority_text(self.priority_regions))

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
        launch_tracker(self.device_var.get(), self.priority_regions)


def launch_tracker(device, priority_regions):
    root = tk.Tk()
    app = AIMapTrackerApp(root, device_preference=device, priority_regions=priority_regions)
    root.mainloop()
    return app


def main():
    root = tk.Tk()
    StartupApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
