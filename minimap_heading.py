import math
import os
from pathlib import Path

import cv2
import numpy as np

import config


SUPPORTED_TEMPLATE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

_TEMPLATES_CACHE = None
_TEMPLATES_MTIME = None
_TEMPLATE_DIR_PATH = None


def _resolve_template_dir():
    base = Path(__file__).resolve().parent
    return (base / config.MINIMAP_ARROW_TEMPLATE_DIR).resolve()


def _collect_dir_signature(dir_path):
    if not dir_path.exists():
        return None
    files = []
    for p in sorted(dir_path.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in SUPPORTED_TEMPLATE_EXTS:
            continue
        stat = p.stat()
        files.append((str(p), stat.st_mtime_ns, stat.st_size))
    return tuple(files)


def _prepare_template_masks(template_bgr):
    gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_inv = cv2.bitwise_not(binary)

    if np.mean(binary) > np.mean(binary_inv):
        fg = binary
    else:
        fg = binary_inv

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    all_points = np.vstack(contours)
    x, y, w, h = cv2.boundingRect(all_points)
    if w < 6 or h < 6:
        return None

    fg_crop = fg[y : y + h, x : x + w]
    mask = (fg_crop > 0).astype(np.uint8) * 255

    gray_crop = gray[y : y + h, x : x + w]
    tmpl = cv2.bitwise_and(gray_crop, gray_crop, mask=mask)

    return {"gray": tmpl, "mask": mask}


def _load_templates():
    global _TEMPLATES_CACHE, _TEMPLATES_MTIME, _TEMPLATE_DIR_PATH

    template_dir = _resolve_template_dir()
    signature = _collect_dir_signature(template_dir)
    if (
        _TEMPLATES_CACHE is not None
        and _TEMPLATES_MTIME == signature
        and _TEMPLATE_DIR_PATH == str(template_dir)
    ):
        return _TEMPLATES_CACHE

    templates = []
    if signature:
        for file_path, _, _ in signature:
            img = cv2.imread(file_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            prepared = _prepare_template_masks(img)
            if prepared is None:
                continue
            templates.append(prepared)

    _TEMPLATES_CACHE = templates
    _TEMPLATES_MTIME = signature
    _TEMPLATE_DIR_PATH = str(template_dir)
    return templates


def _rotate_image(img, angle_deg):
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated


def _match_with_template(roi_gray, template_gray, template_mask, step_deg, threshold):
    h, w = roi_gray.shape
    th, tw = template_gray.shape
    if th > h or tw > w:
        return None

    best_score = float("-inf")
    best_heading = None

    for angle in range(0, 360, step_deg):
        rotated_t = _rotate_image(template_gray, angle)
        rotated_m = _rotate_image(template_mask, angle)
        if np.count_nonzero(rotated_m) < 12:
            continue

        result = cv2.matchTemplate(roi_gray, rotated_t, cv2.TM_CCOEFF_NORMED, mask=rotated_m)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        if max_val > best_score:
            best_score = max_val
            best_heading = math.radians(float(angle))

    if best_heading is None or best_score < threshold:
        return None
    return best_heading


def _detect_heading_by_template(minimap_bgr):
    templates = _load_templates()
    if not templates:
        return None

    h, w = minimap_bgr.shape[:2]
    roi_ratio = float(config.MINIMAP_ARROW_ROI_RATIO)
    roi_half = max(20, int(min(h, w) * roi_ratio))
    cx, cy = w // 2, h // 2
    x1 = max(0, cx - roi_half)
    y1 = max(0, cy - roi_half)
    x2 = min(w, cx + roi_half)
    y2 = min(h, cy + roi_half)
    roi = minimap_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_gray = cv2.GaussianBlur(roi_gray, (3, 3), 0)

    step_deg = max(1, int(config.MINIMAP_ARROW_MATCH_STEP_DEG))
    threshold = float(config.MINIMAP_ARROW_MATCH_THRESHOLD)

    best_score = float("-inf")
    best_heading = None
    for tmpl in templates:
        heading = _match_with_template(
            roi_gray,
            tmpl["gray"],
            tmpl["mask"],
            step_deg=step_deg,
            threshold=threshold,
        )
        if heading is None:
            continue

        # 重新计算该角度的实际分数用于模板间竞争
        rotated_t = _rotate_image(tmpl["gray"], math.degrees(heading))
        rotated_m = _rotate_image(tmpl["mask"], math.degrees(heading))
        result = cv2.matchTemplate(roi_gray, rotated_t, cv2.TM_CCOEFF_NORMED, mask=rotated_m)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        if max_val > best_score:
            best_score = max_val
            best_heading = heading

    return best_heading


def _detect_heading_by_color(minimap_bgr):
    h, w = minimap_bgr.shape[:2]
    roi_half = max(24, min(h, w) // 3)
    cx, cy = w // 2, h // 2
    x1 = max(0, cx - roi_half)
    y1 = max(0, cy - roi_half)
    x2 = min(w, cx + roi_half)
    y2 = min(h, cy + roi_half)

    roi = minimap_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 100, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([12, 50, 90]), np.array([45, 255, 255]))
    mask = cv2.bitwise_or(white_mask, yellow_mask)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    roi_center = np.array([(roi.shape[1] - 1) / 2.0, (roi.shape[0] - 1) / 2.0], dtype=np.float32)
    max_center_dist = min(roi.shape[0], roi.shape[1]) * 0.45

    best_contour = None
    best_score = float("-inf")
    best_centroid = None

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 18 or area > roi.shape[0] * roi.shape[1] * 0.35:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue

        centroid = np.array(
            [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
            dtype=np.float32,
        )
        center_dist = float(np.linalg.norm(centroid - roi_center))
        if center_dist > max_center_dist:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.08 * perimeter, True) if perimeter > 0 else contour
        triangle_bias = abs(len(approx) - 3) * 8.0

        score = area * 2.0 - center_dist * 15.0 - triangle_bias
        if score > best_score:
            best_score = score
            best_contour = contour
            best_centroid = centroid

    if best_contour is None:
        return None

    points = best_contour.reshape(-1, 2).astype(np.float32)
    if points.shape[0] < 3:
        return None

    vecs = points - best_centroid
    d2 = np.sum(vecs * vecs, axis=1)
    tip = points[int(np.argmax(d2))]
    direction = tip - best_centroid
    norm = float(np.linalg.norm(direction))
    if norm < 2.0:
        return None

    return math.atan2(float(direction[1]), float(direction[0]))


def detect_minimap_arrow_heading(minimap_bgr):
    if minimap_bgr is None or minimap_bgr.size == 0:
        return None

    heading = _detect_heading_by_template(minimap_bgr)
    if heading is not None:
        return heading

    return _detect_heading_by_color(minimap_bgr)

