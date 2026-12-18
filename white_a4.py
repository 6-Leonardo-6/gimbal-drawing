"""香橙派纯白 A4 纸检测。运行 python3 white_a4.py，按 q 或 Esc 退出。"""

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np


# 摄像头与识别参数
CAMERA_ID = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
CAMERA_FPS = 15
A4_WIDTH_MM, A4_HEIGHT_MM = 210.0, 297.0
A4_RATIO = A4_HEIGHT_MM / A4_WIDTH_MM
# 等比投影下 P 随尺度 k 变，A 随 k² 变，此比例保持不变。
A4_AREA_PER_P2 = A4_WIDTH_MM * A4_HEIGHT_MM / (2 * (A4_WIDTH_MM + A4_HEIGHT_MM))**2
A4_SHAPE_TOLERANCE = 0.12  # 拟合外边界 A/P² 相对理想值的容差，允许中等斜拍
MIN_AREA_RATIO = 0.025
MAX_WHITE_S = 85
TUNE_MIN_V = 145
KERNEL = np.ones((3, 3), np.uint8)


def make_white_masks(image, min_v, max_s):
    """白色候选像素取 255。自动模式兼顾偏暗纸面及紧邻纸边的亮物。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    neutral = cv2.inRange(hsv[:, :, 1], 0, max_s)
    value = cv2.GaussianBlur(hsv[:, :, 2], (5, 5), 0)
    if min_v is None:
        level, _ = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        levels = [int(level) + 1]
        for samples in (value[value <= level], value[value > level]):
            if samples.size >= MIN_AREA_RATIO * value.size and np.ptp(samples) >= 15:
                split, _ = cv2.threshold(samples, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                levels.append(int(split) + 1)
    else:
        levels = [min_v]
    masks = []
    for cutoff in dict.fromkeys(levels):
        bright = cv2.inRange(value, cutoff, 255)
        white = cv2.bitwise_and(bright, neutral)
        masks.append(cv2.morphologyEx(white, cv2.MORPH_CLOSE, KERNEL))
    return masks, hsv


def recover_paper_quad(contour, area):
    """在有小缺口或圆角的轮廓上拟合四条直线，用相邻直线交点恢复纸角。"""
    hull = cv2.convexHull(contour)
    if area < 0.83 * cv2.contourArea(hull):
        return None
    # 凸包保留斜拍的透视形状。遇到圆角时，旋转外接矩形只用来定位边。
    seed = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
    if len(seed) == 4:
        seed = seed.reshape(4, 2)
    else:
        seed = cv2.boxPoints(cv2.minAreaRect(hull))
    pts = contour.reshape(-1, 2).astype(np.float32)
    sides = np.roll(seed, -1, axis=0) - seed
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 18:
        return None
    tolerance = max(2.5, 0.035 * lengths.min())
    lines = []
    for start, side, length in zip(seed, sides, lengths):
        direction = side / length
        normal = np.array([-direction[1], direction[0]])
        delta = pts - start
        along = (delta @ direction) / length
        valid = (along >= 0.05) & (along < 0.95) & (np.abs(delta @ normal) <= tolerance)
        bins = ((along[valid] - 0.05) * (10 / 0.90)).astype(int)
        # 每条边至少七成区段必须有真实轮廓点支撑，避免用孤立点补出纸边。
        if np.unique(bins).size < 7:
            return None
        vx, vy, x, y = cv2.fitLine(pts[valid], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append([-vy, vx, vy*x - vx*y])
    lines = np.asarray(lines, dtype=np.float64)
    crossings = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(np.abs(crossings[:, 2]) < 0.4):
        return None
    corners = crossings[:, :2] / crossings[:, 2, None]
    if np.any(np.linalg.norm(corners - seed, axis=1) > 3 * tolerance):
        return None
    quad = np.rint(corners).astype(np.int32).reshape(4, 1, 2)
    if not cv2.isContourConvex(quad) or not 0.82 <= area / max(1, cv2.contourArea(quad)) <= 1.06:
        return None
    return quad


def outline_metrics(contour):
    """闭合投影外边界的周长、面积和无量纲的 A/P²。"""
    perimeter = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)
    return perimeter, area, area / perimeter**2 if perimeter > 0 else 0.0


def find_quads(binary, *, recover=False):
    """优先直接近似四角。兜底使用外轮廓的原始采样点拟合纸边。"""
    h, w = binary.shape
    mode = cv2.RETR_EXTERNAL if recover else cv2.RETR_LIST
    method = cv2.CHAIN_APPROX_NONE if recover else cv2.CHAIN_APPROX_SIMPLE
    contours, _ = cv2.findContours(binary, mode, method)
    for contour in contours:
        perimeter, area, observed_ratio = outline_metrics(contour)
        if area < MIN_AREA_RATIO * w * h:
            continue
        # 原始像素轮廓的锯齿和小缺口会增加周长。兜底允许两侧局部遮挡；
        # 拟合出来的完整纸边随后仍需单独通过更严格的 A4 比例判断。
        min_relative_ratio = 0.52 if recover else 0.70
        if not min_relative_ratio <= observed_ratio / A4_AREA_PER_P2 <= 1.12:
            continue
        if recover:
            x, y, cw, ch = cv2.boundingRect(contour)
            if x < 2 or y < 2 or x+cw > w-2 or y+ch > h-2:
                continue
            quad = recover_paper_quad(contour, area)
            if quad is None:
                continue
        else:
            for eps in (0.012, 0.025, 0.04):
                quad = cv2.approxPolyDP(contour, eps * perimeter, True)
                if len(quad) <= 4:
                    break
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            if abs(cv2.contourArea(quad) - area) > 0.10 * area:
                continue
        corners = quad.reshape(4, 2)
        if (corners.min() < 2 or corners[:, 0].max() >= w - 2
                or corners[:, 1].max() >= h - 2):
            continue
        if cv2.contourArea(corners, oriented=True) < 0:
            corners = corners[::-1]
        yield np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)


def blank_paper_score(corners, gray, saturation, max_s):
    _, area, shape_ratio = outline_metrics(corners)
    if abs(shape_ratio / A4_AREA_PER_P2 - 1) > A4_SHAPE_TOLERANCE:
        return 0.0
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 18:
        return 0.0
    units = sides / lengths[:, None]
    angle_error = np.max(np.abs(np.sum(units * np.roll(units, 1, axis=0), axis=1)))
    opposite = lengths[:2] + lengths[2:]
    ratio = opposite.max() / opposite.min()
    taper = np.max(np.abs(lengths[:2] - lengths[2:]) / opposite)
    ratio_error = abs(np.log(ratio / A4_RATIO))
    if angle_error > 0.68 or not 1.07 <= ratio <= 1.98 or ratio_error > 0.13 + taper + 0.40 * angle_error:
        return 0.0

    # 仅在候选内校验内容。小图四周保留背景，比较每条边内外的亮度。
    w, h = (110, 156) if opposite[0] <= opposite[1] else (156, 110)
    pad = 6
    target = np.float32([[pad, pad], [pad+w-1, pad], [pad+w-1, pad+h-1], [pad, pad+h-1]])
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    size = (w + 2*pad, h + 2*pad)
    patch = cv2.warpPerspective(gray, matrix, size, borderMode=cv2.BORDER_REPLICATE)
    page = patch[pad:pad+h, pad:pad+w]
    middle_x = slice(pad+w//6, pad+w-w//6)
    middle_y = slice(pad+h//6, pad+h-h//6)
    contrasts = []
    for inside, outside in (
        (patch[pad+2, middle_x], patch[pad-4, middle_x]),
        (patch[pad+h-3, middle_x], patch[pad+h+3, middle_x]),
        (patch[middle_y, pad+2], patch[middle_y, pad-4]),
        (patch[middle_y, pad+w-3], patch[middle_y, pad+w+3]),
    ):
        contrasts.append(np.median(inside.astype(np.int16) - outside))
    contrasts = np.asarray(contrasts)
    if np.count_nonzero(contrasts > 5) < 2 or np.count_nonzero(np.abs(contrasts) > 5) < 3:
        return 0.0
    sat = cv2.warpPerspective(saturation, matrix, size)[pad+2:pad+h-2, pad+2:pad+w-2]
    neutral_fraction = np.mean(sat <= max_s)
    inside = page[2:-2, 2:-2]
    level = np.median(inside)
    if neutral_fraction < 0.87 or level < 65:
        return 0.0

    # 阴影常从纸边延伸进来。单独检查纸内连通的深色笔迹，保留小铅笔点。
    dark = cv2.inRange(inside, 0, int(min(105, 0.58 * level)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    ih, iw = inside.shape
    ink = 0
    for x, y, bw, bh, pixels in stats[1:count]:
        touches_edge = x == 0 or y == 0 or x + bw == iw or y + bh == ih
        if not touches_edge:
            ink += pixels
            if pixels > 0.002 * dark.size:
                return 0.0
    if ink > 0.009 * dark.size or np.mean(inside < 48) > 0.09:
        return 0.0
    return np.sqrt(area) * neutral_fraction / (1 + 2*ratio_error + 0.4*angle_error)


def detect_rectangle(frame, min_v=None, max_s=MAX_WHITE_S):
    """返回原图四角、纸心像素坐标和二值图。无完整候选时前两项为 None。"""
    height, width = frame.shape[:2]
    scale = min(1.0, 800 / max(width, height))
    image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    masks, hsv = make_white_masks(image, min_v, max_s)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 20, 60)
    boundaries = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, KERNEL)
    chosen_mask = masks[0]
    best = None
    best_score = 0.0
    seen = set()

    # 宽紫带会将完整纸面截成两段，色带边缘可能成为假纸边。
    purple = cv2.inRange(hsv, (135, 100, 90), (174, 255, 255))
    band = False
    for axis in (0, 1):
        coverage = np.mean(purple != 0, axis=axis)
        if np.mean(coverage > 0.55) > 0.025 and np.mean(coverage < 0.08) > 0.45:
            band = True
            break
    for stage in ("direct", "recover", "adaptive"):
        if band or best is not None:
            break
        if stage == "adaptive":
            if min_v is not None:
                break
            # 局部阈值在纸边的暗侧形成窄带，内圈仍须通过原图白度与纸形检查。
            local = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)
            candidates = (cv2.morphologyEx(local, cv2.MORPH_OPEN, KERNEL),)
        else:
            candidates = (*masks, boundaries)
        for binary in candidates:
            for corners in find_quads(binary, recover=(stage == "recover")):
                key = corners.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                score = blank_paper_score(corners, gray, hsv[:, :, 1], max_s)
                if score > best_score:
                    best, best_score = corners, score
                    chosen_mask = masks[0] if binary is boundaries else binary
    if scale < 1:
        chosen_mask = cv2.resize(chosen_mask, (width, height), interpolation=cv2.INTER_NEAREST)
    if best is None:
        return None, None, chosen_mask

    factors = np.array([width / gray.shape[1], height / gray.shape[0]])
    points = (best + 0.5) * factors - 0.5
    a, b, c, d = points
    # 透视下纸面中心在两条对角线的交点。
    t, _ = np.linalg.solve(np.column_stack((c-a, b-d)), b-a)
    cx, cy = a + t * (c-a)
    return np.rint(points).astype(np.int32), (float(cx), float(cy)), chosen_mask


def detect_in_roi(frame, roi, min_v, max_s):
    if roi is None:
        return detect_rectangle(frame, min_v, max_s)
    x, y, w, h = roi
    if x + w > frame.shape[1] or y + h > frame.shape[0]:
        raise ValueError(f"ROI 超出实际画面 {frame.shape[1]}×{frame.shape[0]}，请调整 --roi")
    corners, center, cropped_mask = detect_rectangle(frame[y:y+h, x:x+w], min_v, max_s)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[y:y+h, x:x+w] = cropped_mask
    if corners is not None:
        corners = corners + np.array([x, y], dtype=np.int32)
        center = (center[0] + x, center[1] + y)
    return corners, center, mask


def frontal_short_edge(corners):
    """两条短边的平均像素长度。透视变形明显时仍可定位，但暂停测距。"""
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 1:
        return None
    pair = (lengths[:2] + lengths[2:]) / 2
    units = sides / lengths[:, None]
    skew = np.max(np.abs(np.sum(units * np.roll(units, 1, axis=0), axis=1)))
    if (np.max(np.abs(lengths[:2] - lengths[2:]) / pair) > 0.14
            or abs(pair.max() / pair.min() / A4_RATIO - 1) > 0.09 or skew > 0.16):
        return None
    return float(pair.min())


class PaperRuler:
    """以实际采集分辨率绑定焦距，按当前纸张的连续观测计算距离。"""

    def __init__(self, path, camera_id, size, reference_cm):
        self.path = path
        self.mode = {"camera": camera_id, "size": list(size)}
        self.references = reference_cm or []
        self.samples = []
        self.history = deque(maxlen=5)
        self.last_center = None
        self.last_width = None
        self.focal_px = None
        if not self.references and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                focal = float(data["focal_px"])
                if not np.isfinite(focal) or focal <= 0:
                    raise ValueError("无效的焦距")
                if all(data[key] == val for key, val in self.mode.items()):
                    self.focal_px = focal
                else:
                    print("当前摄像头或实际分辨率与焦距文件不符，请用当前模式重新校准。", flush=True)
            except (OSError, KeyError, TypeError, ValueError) as error:
                print(f"无法读取焦距，继续识别白纸：{error}", flush=True)

    def capture(self, width_px):
        if len(self.samples) >= len(self.references) or width_px is None:
            return
        distance_mm = self.references[len(self.samples)] * 10.0
        self.samples.append(width_px * distance_mm / A4_WIDTH_MM)
        print(f"已采样 {len(self.samples)}/{len(self.references)}：{distance_mm/10:g} cm，短边 {width_px:.1f} px", flush=True)
        if len(self.samples) == len(self.references):
            focal = float(np.mean(self.samples))
            data = dict(self.mode, focal_px=focal)
            output = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                                 delete=False)
            tmp = Path(output.name)
            try:
                with output:
                    json.dump(data, output, allow_nan=False)
                tmp.replace(self.path)
            finally:
                tmp.unlink(missing_ok=True)
            self.focal_px = focal
            print(f"已保存焦距 {focal:.1f} px 到 {self.path}", flush=True)

    def reading(self, width_px, center):
        if width_px is None:
            self.history.clear()
            self.last_center = self.last_width = None
        if len(self.samples) < len(self.references):
            distance_cm = self.references[len(self.samples)]
            return f"Set {distance_cm:g} cm, face camera, press C" if width_px is not None else f"Set {distance_cm:g} cm, align entire A4"
        if center is None:
            return ""
        if width_px is None:
            return "Face paper toward camera to measure"
        if self.focal_px is None:
            return f"Short edge {width_px:.1f} px | Focal uncalibrated"
        if self.last_center is not None:
            shift = np.hypot(center[0]-self.last_center[0], center[1]-self.last_center[1])
            if shift > 0.5 * width_px or abs(width_px / self.last_width - 1) > 0.25:
                self.history.clear()
        self.last_center, self.last_width = center, width_px
        self.history.append(A4_WIDTH_MM * self.focal_px / width_px / 10.0)
        distance_cm = float(np.mean(self.history))
        status = "" if 20 <= distance_cm <= 50 else " | outside 20-50 cm"
        return f"Distance {distance_cm:.1f} cm{status}"


def draw_result(frame, corners, center, fps=None, *, reading="", roi=None):
    result = frame.copy()
    h, w = frame.shape[:2]
    origin = (w // 2, h // 2)
    if roi is not None:
        x, y, rw, rh = roi
        cv2.rectangle(result, (x, y), (x+rw-1, y+rh-1), (255, 170, 0), 1)
    cv2.drawMarker(result, origin, (255, 200, 0), cv2.MARKER_CROSS, 12, 1)
    lines = ["No blank A4"]
    if center is not None:
        cx, cy = center
        cv2.polylines(result, [corners], True, (0, 230, 0), 2)
        for label, (x, y) in zip(("TL", "TR", "BR", "BL"), corners):
            cv2.circle(result, (x, y), 3, (0, 0, 255), -1)
            cv2.putText(result, label, (x+3, y-2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
        cv2.drawMarker(result, (round(cx), round(cy)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        perimeter, area, shape_ratio = outline_metrics(corners)
        lines = [f"A4 center ({cx:.0f}, {cy:.0f}) px",
                 f"Offset ({cx-origin[0]:+.0f}, {origin[1]-cy:+.0f}) px",
                 f"P {perimeter:.0f} px   A {area:.0f} px^2   A/P^2 {shape_ratio:.4f}"]
    if reading:
        lines.append(reading)
    if fps is not None:
        lines.append(f"FPS {fps:.1f}")
    for index, line in enumerate(lines):
        pos = (8, 22 + 22*index)
        cv2.putText(result, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.57, (0, 0, 0), 3)
        cv2.putText(result, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.57, (255, 255, 255), 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=CAMERA_ID)
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        default=(FRAME_WIDTH, FRAME_HEIGHT), help="请求摄像头分辨率")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="原始画面中参与检测的区域，默认全画面")
    parser.add_argument("--calibrate-cm", type=float, nargs="+", metavar="CM",
                        help="依次输入实测距离（厘米），在每个位置按 C 采样焦距")
    parser.add_argument("--calibration-file", type=Path, default=Path(__file__).with_name("a4_focal.json"),
                        help="焦距保存路径，默认在脚本同目录")
    parser.add_argument("--min-v", type=int, help="固定白色最低亮度，默认自动二值化")
    parser.add_argument("--max-s", type=int, default=MAX_WHITE_S, help="白色最高饱和度")
    parser.add_argument("--mask", action="store_true", help="额外显示黑白掩膜")
    parser.add_argument("--binary", action="store_true", help="在黑白底图上显示检测结果")
    parser.add_argument("--fullscreen", action="store_true", help="全屏显示结果")
    parser.add_argument("--tune", action="store_true", help="在 HDMI 预览窗口拖动亮度和饱和度滑块，实时查看二值图")
    args = parser.parse_args()
    if min(args.size) <= 0:
        parser.error("分辨率必须大于零")
    if args.roi and (min(args.roi[:2]) < 0 or min(args.roi[2:]) < 2):
        parser.error("ROI 起点必须在画面内，宽高至少 2 像素")
    if args.calibrate_cm and any(not np.isfinite(cm) or cm <= 0 for cm in args.calibrate_cm):
        parser.error("校准距离必须为正的有限数值，单位为厘米")
    if not 0 <= args.max_s <= 255 or (args.min_v is not None and not 0 <= args.min_v <= 255):
        parser.error("亮度和饱和度必须在 0 到 255 之间")

    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise OSError(f"无法打开摄像头 {args.camera}，请检查设备编号以及摄像头是否被占用")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.size[1])
        camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w, h, rate, fmt = [camera.get(prop) for prop in (cv2.CAP_PROP_FRAME_WIDTH,
                            cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FOURCC)]
        fourcc = int(fmt).to_bytes(4, "little").decode("ascii", errors="replace").strip("\0") if fmt > 0 else "?"
        print(f"摄像头 {args.camera} 实际协商值 {w:.0f}x{h:.0f}，{rate:.1f} FPS，{fourcc}", flush=True)
        min_v, max_s = args.min_v, args.max_s
        cv2.namedWindow("result", cv2.WINDOW_NORMAL)
        if args.tune:
            if min_v is None:
                min_v = TUNE_MIN_V
            # 在主窗口创建一次。每次取图再读取两个滑块的当前位置。
            cv2.createTrackbar("V min", "result", min_v, 255, lambda _: None)
            cv2.createTrackbar("S max", "result", max_s, 255, lambda _: None)
        if args.fullscreen:
            cv2.setWindowProperty("result", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        separate_mask = args.mask and not (args.binary or args.tune)
        if separate_mask:
            cv2.namedWindow("white_mask", cv2.WINDOW_NORMAL)
        fps, frames, failures = 0.0, 0, 0
        start = time.monotonic()
        ruler = None
        active_size = None
        while True:
            ok, frame = camera.read()
            width_px = None
            if ok and frame is not None:
                failures = 0
                size = (frame.shape[1], frame.shape[0])
                if size != active_size:
                    ruler = PaperRuler(args.calibration_file, args.camera, size, args.calibrate_cm)
                    active_size = size
                if args.tune:
                    min_v = cv2.getTrackbarPos("V min", "result")
                    max_s = cv2.getTrackbarPos("S max", "result")
                corners, center, mask = detect_in_roi(frame, args.roi, min_v, max_s)
                if corners is not None:
                    width_px = frontal_short_edge(corners)
                reading = ruler.reading(width_px, center)
                frames += 1
                elapsed = time.monotonic() - start
                if elapsed >= 1:
                    fps, frames, start = frames / elapsed, 0, time.monotonic()
                base = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if args.binary else frame
                preview = draw_result(base, corners, center, fps, reading=reading, roi=args.roi)
                if args.tune and not args.binary:
                    preview = np.hstack((preview, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)))
                cv2.imshow("result", preview)
                if separate_mask:
                    cv2.imshow("white_mask", mask)
            else:
                failures += 1
                if ruler is not None:
                    ruler.reading(None, None)
                if failures >= 30:
                    raise OSError("连续 30 次读取摄像头失败")
                time.sleep(0.05)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("c"), ord("C")) and ruler is not None:
                ruler.capture(width_px)
            if key in (27, ord("q")):
                if args.tune:
                    min_v = cv2.getTrackbarPos("V min", "result")
                    max_s = cv2.getTrackbarPos("S max", "result")
                    print(f"下次运行可使用 --min-v {min_v} --max-s {max_s}", flush=True)
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, cv2.error) as error:
        sys.exit(str(error))
