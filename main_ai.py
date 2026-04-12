import queue
import ssl
import threading
import time
import math

import cv2
import kornia as K
import mss
import numpy as np
import tkinter as tk
import torch
from PIL import Image, ImageTk
from kornia.feature import LoFTR

import config
from minimap_heading import detect_minimap_arrow_heading
from runtime_metrics import ProcessResourceMonitor

ssl._create_default_https_context = ssl._create_unverified_context


class AIMapTrackerApp:
    def __init__(self, root, device_preference="auto", priority_regions=None):
        self.root = root
        self.root.title("AI 智能雷达跟点 (双图分离)")
        self.root.attributes("-topmost", True)
        self.root.geometry(config.WINDOW_GEOMETRY)

        print("正在加载 LoFTR AI 模型...")
        valid_preferences = {"auto", "cpu", "cuda"}
        if device_preference not in valid_preferences:
            raise ValueError(f"无效的 device_preference: {device_preference}")

        if device_preference == "auto":
            selected_device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device_preference == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("选择了 GPU 模式，但当前环境未检测到可用 CUDA 设备。")
            selected_device = "cuda"
        else:
            selected_device = "cpu"

        self.device = torch.device(selected_device)
        print(f"当前计算设备: {self.device}")
        self.matcher = LoFTR(pretrained="outdoor").to(self.device)
        self.matcher.eval()
        print("AI 模型加载完成！")

        print(f"正在加载逻辑大地图 ({config.LOGIC_MAP_PATH})...")
        self.logic_map_bgr = cv2.imread(config.LOGIC_MAP_PATH)
        if self.logic_map_bgr is None:
            raise FileNotFoundError(f"找不到逻辑地图: {config.LOGIC_MAP_PATH}！")
        self.map_height, self.map_width = self.logic_map_bgr.shape[:2]

        print(f"正在加载显示大地图 ({config.DISPLAY_MAP_PATH})...")
        self.display_map_bgr = cv2.imread(config.DISPLAY_MAP_PATH)
        if self.display_map_bgr is None:
            raise FileNotFoundError(f"找不到显示地图: {config.DISPLAY_MAP_PATH}！")

        dh, dw = self.display_map_bgr.shape[:2]
        if dh != self.map_height or dw != self.map_width:
            raise ValueError(
                f"严重错误：逻辑地图({self.map_width}x{self.map_height}) 与 显示地图({dw}x{dh}) 尺寸不一致！"
            )

        self.state = "GLOBAL_SCAN"
        self.last_x = self.map_width // 2
        self.last_y = self.map_height // 2
        self.last_heading = -math.pi / 2

        self.scan_size = config.AI_SCAN_SIZE
        self.scan_step = config.AI_SCAN_STEP
        self.priority_regions = self._normalize_priority_regions(priority_regions)
        self.global_tiles = []
        self.global_scan_idx = 0
        self._build_global_tiles(center_x=self.last_x, center_y=self.last_y)

        self.search_radius = config.AI_TRACK_RADIUS
        self.lost_frames = 0
        self.max_lost_frames = config.AI_MAX_LOST_FRAMES
        self.min_infer_interval = max(0.05, config.AI_MIN_INFER_INTERVAL_MS / 1000.0)
        self.max_infer_side = max(128, int(config.AI_MAX_INFER_SIDE))
        self.last_submit_time = 0.0

        self.sct = mss.mss()
        self.minimap_region = config.MINIMAP

        self.canvas = tk.Canvas(root, width=config.VIEW_SIZE, height=config.VIEW_SIZE, bg="#2b2b2b")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.image_on_canvas = None

        self.metrics_monitor = ProcessResourceMonitor()
        self.metrics_var = tk.StringVar(value=self.metrics_monitor.get_line())
        self.metrics_label = tk.Label(
            root,
            textvariable=self.metrics_var,
            anchor="w",
            bg="#1e1e1e",
            fg="#d9d9d9",
            padx=8,
            pady=4,
            font=("Consolas", 9),
        )
        self.metrics_label.pack(fill=tk.X, side=tk.BOTTOM)

        self.stop_event = threading.Event()
        self.request_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)
        self.pending_request = None
        self.request_counter = 0
        self.worker_thread = threading.Thread(target=self._inference_loop, daemon=True, name="loftr-worker")
        self.worker_thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_tracker()

    def on_close(self):
        self.stop_event.set()
        try:
            self.request_queue.put_nowait(None)
        except queue.Full:
            pass
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        self.metrics_monitor.close()
        self.root.destroy()

    def preprocess_image(self, img_bgr):
        orig_h, orig_w = img_bgr.shape[:2]
        h, w = orig_h, orig_w
        max_side = max(orig_h, orig_w)
        if max_side > self.max_infer_side:
            scale = self.max_infer_side / float(max_side)
            new_w = max(8, int(w * scale))
            new_h = max(8, int(h * scale))
            img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = img_gray.shape
        new_h = h - (h % 8)
        new_w = w - (w % 8)
        if new_h <= 0 or new_w <= 0:
            new_h = max(8, h)
            new_w = max(8, w)
            new_h -= new_h % 8
            new_w -= new_w % 8
        if new_w != w or new_h != h:
            img_gray = cv2.resize(img_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

        tensor = K.image_to_tensor(img_gray, False).float() / 255.0
        scale_x = new_w / float(orig_w)
        scale_y = new_h / float(orig_h)
        return tensor.to(self.device), scale_x, scale_y

    def _get_search_bounds(self):
        if self.state == "GLOBAL_SCAN":
            if not self.global_tiles:
                self._build_global_tiles(center_x=self.last_x, center_y=self.last_y)
            x1, y1 = self.global_tiles[self.global_scan_idx]
            x2 = min(self.map_width, x1 + self.scan_size)
            y2 = min(self.map_height, y1 + self.scan_size)
            return x1, y1, x2, y2

        x1 = max(0, self.last_x - self.search_radius)
        y1 = max(0, self.last_y - self.search_radius)
        x2 = min(self.map_width, self.last_x + self.search_radius)
        y2 = min(self.map_height, self.last_y + self.search_radius)
        return x1, y1, x2, y2

    def _normalize_priority_regions(self, regions):
        if not regions:
            return []
        normalized = []
        for r in regions:
            if not isinstance(r, dict):
                continue
            try:
                left = int(r["left"])
                top = int(r["top"])
                width = int(r["width"])
                height = int(r["height"])
            except (KeyError, TypeError, ValueError):
                continue
            if width <= 0 or height <= 0:
                continue
            right = min(self.map_width, left + width)
            bottom = min(self.map_height, top + height)
            left = max(0, left)
            top = max(0, top)
            width = right - left
            height = bottom - top
            if width <= 0 or height <= 0:
                continue
            normalized.append({"left": left, "top": top, "width": width, "height": height})
        return normalized

    def _advance_scan(self):
        if not self.global_tiles:
            return
        self.global_scan_idx = (self.global_scan_idx + 1) % len(self.global_tiles)

    def _build_global_tiles(self, center_x, center_y):
        tiles = []
        seen = set()
        priority_set = set()
        max_x_start = max(0, self.map_width - self.scan_size)
        max_y_start = max(0, self.map_height - self.scan_size)

        priority_pad = max(self.scan_step // 2, self.scan_size // 6)
        priority_step = max(1, self.scan_step // 2)

        def clamp_tile_start(x, y):
            clamped_x = max(0, min(max_x_start, int(x)))
            clamped_y = max(0, min(max_y_start, int(y)))
            return clamped_x, clamped_y

        def add_tile(x, y, is_priority=False):
            key = clamp_tile_start(x, y)
            if key not in seen:
                seen.add(key)
                tiles.append(key)
            if is_priority:
                priority_set.add(key)

        for region in self.priority_regions:
            ex1 = max(0, region["left"] - priority_pad)
            ey1 = max(0, region["top"] - priority_pad)
            ex2 = min(self.map_width, region["left"] + region["width"] + priority_pad)
            ey2 = min(self.map_height, region["top"] + region["height"] + priority_pad)

            cx_positions = list(range(ex1, ex2 + 1, priority_step))
            cy_positions = list(range(ey1, ey2 + 1, priority_step))
            if not cx_positions or cx_positions[-1] != ex2:
                cx_positions.append(ex2)
            if not cy_positions or cy_positions[-1] != ey2:
                cy_positions.append(ey2)

            for cy in cy_positions:
                for cx in cx_positions:
                    add_tile(cx - self.scan_size // 2, cy - self.scan_size // 2, is_priority=True)

        x_positions = list(range(0, max_x_start + 1, self.scan_step))
        y_positions = list(range(0, max_y_start + 1, self.scan_step))

        if not x_positions or x_positions[-1] != max_x_start:
            x_positions.append(max_x_start)
        if not y_positions or y_positions[-1] != max_y_start:
            y_positions.append(max_y_start)

        for y in y_positions:
            for x in x_positions:
                add_tile(x, y, is_priority=False)

        if not tiles:
            tiles = [(0, 0)]

        priority_tiles = [tile for tile in tiles if tile in priority_set]
        normal_tiles = [tile for tile in tiles if tile not in priority_set]
        self.global_tiles = priority_tiles + normal_tiles
        self.global_scan_idx = 0

    def _build_global_display(self, x1, y1, x2, y2, status_text="Global Scan"):
        if x2 <= x1 or y2 <= y1:
            display_crop = np.zeros((config.VIEW_SIZE, config.VIEW_SIZE, 3), dtype=np.uint8)
            cv2.putText(
                display_crop,
                "Radar Initializing...",
                (50, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            return display_crop

        display_crop = self.display_map_bgr[y1:y2, x1:x2].copy()
        resized_h = int(config.VIEW_SIZE * (y2 - y1) / max(1, (x2 - x1)))
        display_crop = cv2.resize(display_crop, (config.VIEW_SIZE, max(1, resized_h)))
        cv2.putText(
            display_crop,
            f"{status_text}: X:{x1} Y:{y1}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        return display_crop

    def _build_center_display(self, center_x, center_y, fill_color, ring_color):
        half_view = config.VIEW_SIZE // 2
        vy1 = max(0, center_y - half_view)
        vy2 = min(self.map_height, center_y + half_view)
        vx1 = max(0, center_x - half_view)
        vx2 = min(self.map_width, center_x + half_view)
        display_crop = self.display_map_bgr[vy1:vy2, vx1:vx2].copy()

        local_cx = center_x - vx1
        local_cy = center_y - vy1
        self._draw_heading_arrow(display_crop, local_cx, local_cy, self.last_heading, fill_color, ring_color)
        return display_crop

    def _draw_heading_arrow(self, img, x, y, heading, fill_color, outline_color):
        dx = math.cos(heading)
        dy = math.sin(heading)
        start = (int(x - dx * 10), int(y - dy * 10))
        end = (int(x + dx * 18), int(y + dy * 18))
        cv2.arrowedLine(img, start, end, outline_color, 6, tipLength=0.45)
        cv2.arrowedLine(img, start, end, fill_color, 3, tipLength=0.45)

    def _push_latest_result(self, result):
        try:
            while True:
                self.result_queue.get_nowait()
        except queue.Empty:
            pass
        self.result_queue.put_nowait(result)

    def _submit_request(self, minimap_bgr, x1, y1, x2, y2):
        self.request_counter += 1
        request_id = self.request_counter

        payload = {
            "id": request_id,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "minimap_bgr": minimap_bgr,
            "local_logic_map": self.logic_map_bgr[y1:y2, x1:x2],
        }

        try:
            self.request_queue.put_nowait(payload)
        except queue.Full:
            return None

        self.pending_request = {"id": request_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        return request_id

    def _pop_latest_result(self):
        latest = None
        while True:
            try:
                latest = self.result_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def _inference_loop(self):
        while not self.stop_event.is_set():
            try:
                task = self.request_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if task is None:
                break

            result = {
                "id": task["id"],
                "x1": task["x1"],
                "y1": task["y1"],
                "x2": task["x2"],
                "y2": task["y2"],
                "found": False,
                "center_x": None,
                "center_y": None,
                "heading": None,
                "error": None,
            }

            try:
                local_logic_map = task["local_logic_map"]
                minimap_bgr = task["minimap_bgr"]

                if local_logic_map.shape[0] >= 16 and local_logic_map.shape[1] >= 16:
                    tensor_mini, mini_scale_x, mini_scale_y = self.preprocess_image(minimap_bgr)
                    tensor_big_local, local_scale_x, local_scale_y = self.preprocess_image(local_logic_map)
                    input_dict = {"image0": tensor_mini, "image1": tensor_big_local}

                    with torch.no_grad():
                        correspondences = self.matcher(input_dict)

                    mkpts0 = correspondences["keypoints0"].cpu().numpy()
                    mkpts1 = correspondences["keypoints1"].cpu().numpy()
                    confidence = correspondences["confidence"].cpu().numpy()

                    valid_idx = confidence > config.AI_CONFIDENCE_THRESHOLD
                    mkpts0 = mkpts0[valid_idx]
                    mkpts1 = mkpts1[valid_idx]

                    if len(mkpts0) >= config.AI_MIN_MATCH_COUNT:
                        M, _ = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, config.AI_RANSAC_THRESHOLD)
                        if M is not None:
                            h, w = minimap_bgr.shape[:2]
                            center_pt = np.float32([[[w * mini_scale_x / 2.0, h * mini_scale_y / 2.0]]])
                            dst_center_local = cv2.perspectiveTransform(center_pt, M)
                            local_x = dst_center_local[0][0][0] / max(local_scale_x, 1e-6)
                            local_y = dst_center_local[0][0][1] / max(local_scale_y, 1e-6)
                            center_x = int(local_x + task["x1"])
                            center_y = int(local_y + task["y1"])

                            heading = None
                            local_heading = detect_minimap_arrow_heading(minimap_bgr)
                            if local_heading is not None:
                                local_center_pt = np.float32([[[w * mini_scale_x / 2.0, h * mini_scale_y / 2.0]]])
                                arrow_len = max(10.0, min(w, h) * 0.28)
                                local_forward_pt = np.float32(
                                    [
                                        [[
                                            w * mini_scale_x / 2.0 + arrow_len * mini_scale_x * math.cos(local_heading),
                                            h * mini_scale_y / 2.0 + arrow_len * mini_scale_y * math.sin(local_heading),
                                        ]]
                                    ]
                                )
                                world_center = cv2.perspectiveTransform(local_center_pt, M)
                                world_forward = cv2.perspectiveTransform(local_forward_pt, M)
                                vx = world_forward[0][0][0] - world_center[0][0][0]
                                vy = world_forward[0][0][1] - world_center[0][0][1]
                                if vx * vx + vy * vy > 4:
                                    heading = math.atan2(vy, vx)

                            if 0 <= center_x < self.map_width and 0 <= center_y < self.map_height:
                                result["found"] = True
                                result["center_x"] = center_x
                                result["center_y"] = center_y
                                result["heading"] = heading
            except Exception as err:
                result["error"] = str(err)

            self._push_latest_result(result)

    def _apply_result(self, result):
        if result["error"]:
            print(f"[AI 推理错误] {result['error']}")

        if result["found"]:
            self.last_x = result["center_x"]
            self.last_y = result["center_y"]
            if result["heading"] is not None:
                self.last_heading = result["heading"]
            self.state = "LOCAL_TRACK"
            self.lost_frames = 0
            return self._build_center_display(self.last_x, self.last_y, (0, 0, 255), (255, 255, 255))

        if self.state == "LOCAL_TRACK":
            self.lost_frames += 1
            if self.lost_frames <= self.max_lost_frames:
                return self._build_center_display(self.last_x, self.last_y, (0, 255, 255), (0, 150, 150))

            print("彻底丢失目标，启动全局雷达扫描...")
            self.state = "GLOBAL_SCAN"
            self._build_global_tiles(center_x=self.last_x, center_y=self.last_y)
            display_crop = np.zeros((config.VIEW_SIZE, config.VIEW_SIZE, 3), dtype=np.uint8)
            cv2.putText(
                display_crop,
                "Radar Initializing...",
                (50, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            return display_crop

        scanned_display = self._build_global_display(
            result["x1"], result["y1"], result["x2"], result["y2"], status_text="Global Scan"
        )
        self._advance_scan()
        return scanned_display

    def _build_waiting_display(self):
        if self.state == "GLOBAL_SCAN":
            if self.pending_request:
                return self._build_global_display(
                    self.pending_request["x1"],
                    self.pending_request["y1"],
                    self.pending_request["x2"],
                    self.pending_request["y2"],
                    status_text="AI Thinking",
                )
            x1, y1, x2, y2 = self._get_search_bounds()
            return self._build_global_display(x1, y1, x2, y2, status_text="Global Scan")

        return self._build_center_display(self.last_x, self.last_y, (0, 255, 255), (0, 150, 150))

    def update_tracker(self):
        display_crop = None

        result = self._pop_latest_result()
        if result is not None and self.pending_request and result["id"] == self.pending_request["id"]:
            display_crop = self._apply_result(result)
            self.pending_request = None

        if display_crop is None:
            display_crop = self._build_waiting_display()

        if self.pending_request is None and not self.stop_event.is_set():
            now = time.monotonic()
            if now - self.last_submit_time < self.min_infer_interval:
                self.metrics_var.set(self.metrics_monitor.get_line())
                self.root.after(config.AI_REFRESH_RATE, self.update_tracker)
                return

            screenshot = self.sct.grab(self.minimap_region)
            minimap_bgr = np.array(screenshot)[:, :, :3]
            x1, y1, x2, y2 = self._get_search_bounds()
            submitted = self._submit_request(minimap_bgr, x1, y1, x2, y2)
            if submitted is None:
                # 理论上不会触发，作为保底不改变主流程
                pass
            else:
                self.last_submit_time = now

        display_rgb = cv2.cvtColor(display_crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(display_rgb)

        half_view = config.VIEW_SIZE // 2
        final_img = Image.new("RGB", (config.VIEW_SIZE, config.VIEW_SIZE), (43, 43, 43))
        final_img.paste(
            pil_image,
            (max(0, half_view - pil_image.width // 2), max(0, half_view - pil_image.height // 2)),
        )

        self.tk_image = ImageTk.PhotoImage(final_img)
        if self.image_on_canvas is None:
            self.image_on_canvas = self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        else:
            self.canvas.itemconfig(self.image_on_canvas, image=self.tk_image)

        self.metrics_var.set(self.metrics_monitor.get_line())
        self.root.after(config.AI_REFRESH_RATE, self.update_tracker)


if __name__ == "__main__":
    root = tk.Tk()
    app = AIMapTrackerApp(root)
    root.mainloop()
