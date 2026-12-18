"""按七份文档实现的香橙派 A4 白纸测距程序。按 q 退出。"""

import argparse
from collections import deque
from time import perf_counter

import cv2
import numpy as np


A4_SHORT_MM = 210.0
A4_RATIO = 1.414
A4_RATIO_TOLERANCE = 0.5
MIN_AREA_PX = 10000
MAX_WHITE_S = 75       # HSV 饱和度上限
MIN_WHITE_V = 105      # HSV 亮度下限
MIN_WHITE_FRACTION = 0.85
MIN_DISTANCE_MM, MAX_DISTANCE_MM = 200.0, 500.0
SOBEL_THRESHOLD = 14
SOBEL_NEIGHBORS = np.ones((1, 3), np.uint8)
EDGE_CLOSE_KERNEL = np.ones((3, 3), np.uint8)
SOBEL_WINDOW = "Sobel Edges"
CANNY_WINDOW = "Canny Edges"
PREVIEW_SCALE = 1 / 3


def sobel_edges(gray, threshold):
    if min(gray.shape) == 1:
        return np.zeros_like(gray)
    dx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    abs_dx = cv2.absdiff(dx, 0)
    abs_dy = cv2.absdiff(dy, 0)
    strength = cv2.add(abs_dx, abs_dy)

    # 沿主梯度方向保留峰值，减少粗边缘对纸张尺寸的影响。
    along_x = cv2.compare(abs_dx, abs_dy, cv2.CMP_GE)
    peaks_x = cv2.compare(strength, cv2.dilate(strength, SOBEL_NEIGHBORS), cv2.CMP_EQ)
    peaks_y = cv2.compare(strength, cv2.dilate(strength, SOBEL_NEIGHBORS.T), cv2.CMP_EQ)
    peaks = cv2.copyTo(peaks_x, along_x, peaks_y)
    # 3×3 Sobel 的 |dx| + |dy| 最大为 6×255。滑块按 0～255 调节强度。
    strong = cv2.compare(strength, 6 * threshold, cv2.CMP_GT)
    return cv2.morphologyEx(cv2.bitwise_and(peaks, strong), cv2.MORPH_CLOSE, EDGE_CLOSE_KERNEL)


def find_paper(image, detect_width=640):
    """在传入区域内查找白色 A4，返回局部坐标的外框和短边像素数。"""
    box, short, _ = detect_with_edges(image, detect_width)
    return box, short


def detect_with_edges(image, detect_width=640, canny_thresholds=None, *,
                      sobel_threshold=SOBEL_THRESHOLD, center_region=None, focal_px=None):
    """返回原图坐标的纸框、短边像素数和边缘图。给定焦距时仅显示通过筛选的轮廓。"""
    src_h, src_w = image.shape[:2]
    if src_w > detect_width:
        height = max(1, round(src_h * detect_width / src_w))
        work = cv2.resize(image, (detect_width, height), interpolation=cv2.INTER_AREA)
    else:
        work = image
    height, width = work.shape[:2]
    scale = np.float32([src_w / width, src_h / height])
    min_area = MIN_AREA_PX * (width * height) / (src_w * src_h)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if canny_thresholds is None:
        edges = sobel_edges(blurred, sobel_threshold)
    else:
        edges = cv2.Canny(blurred, *canny_thresholds)
    edge_view = np.zeros_like(edges) if focal_px is not None else edges
    if center_region is not None:
        left, top, right, bottom = center_region
        focus_x, focus_y = (left + right) / 2, (top + bottom) / 2

    # 优先用真实亮度边缘。光照不均而找不到纸时，再从局部二值图提轮廓。
    for use_local_threshold in (False, True):
        binary = edges
        if use_local_threshold:
            # 缩图平均会减弱弱对比边缘，减小偏移量以保留连续纸边。
            offset = 2 if work is image else 1
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 11, offset)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            signed_area = cv2.contourArea(contour, oriented=True)
            # 先排除小轮廓及局部二值图的暗环，再按面积排序。
            if abs(signed_area) >= min_area and not (use_local_threshold and signed_area > 0):
                candidates.append((abs(signed_area), contour))
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_box = None
        best_center_error = float("inf")
        for area, contour in candidates:
            x, y, w, h = cv2.boundingRect(contour)
            if x == 0 or y == 0 or x + w >= width or y + h >= height:
                continue  # 图像边界或纸张被截断时，短边长度不可信
            rect = cv2.minAreaRect(contour)
            short, long = sorted(rect[1])
            if short <= 0:
                continue
            ratio = long / short
            if not A4_RATIO - A4_RATIO_TOLERANCE <= ratio <= A4_RATIO + A4_RATIO_TOLERANCE:
                continue
            if area < 0.90 * short * long:
                continue
            if center_region is not None:
                cx, cy = (np.array(rect[0]) + 0.5) * scale - 0.5
                if not (left <= cx <= right and top <= cy <= bottom):
                    continue
                center_error = (cx - focus_x)**2 + (cy - focus_y)**2
                if center_error >= best_center_error:
                    continue

            source_rect = rect
            if work is not image:
                # 测距用拍摄图里的像素短边，检测和预览缩放不参与。
                original = (contour.astype(np.float32) + 0.5) * scale - 0.5
                source_rect = cv2.minAreaRect(original)
            short_px = float(min(source_rect[1]))
            if focal_px is not None:
                # 消除外接矩形单精度计算在距离边界上的舍入误差。
                distance_mm = round(A4_SHORT_MM * focal_px / short_px, 3)
                if not MIN_DISTANCE_MM <= distance_mm <= MAX_DISTANCE_MM:
                    continue

            box = np.rint(cv2.boxPoints(rect)).astype(np.int32)
            box_mask = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(box_mask, box - np.int32([x, y]), 255)
            hsv = cv2.cvtColor(work[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
            white = cv2.inRange(hsv, (0, 0, MIN_WHITE_V), (179, MAX_WHITE_S, 255))
            white_fraction = cv2.mean(white, mask=box_mask)[0] / 255
            if white_fraction >= MIN_WHITE_FRACTION:
                best_box = box if work is image else np.rint(cv2.boxPoints(source_rect)).astype(np.int32)
                best_short_px = short_px
                best_contour = contour
                if center_region is None:
                    break
                best_center_error = center_error
        if best_box is not None:
            if focal_px is not None:
                cv2.drawContours(edge_view, [best_contour], -1, 255, 1)
            return best_box, best_short_px, edge_view
    return None, None, edge_view


def read_canny_sliders(previous):
    low = cv2.getTrackbarPos("Low", CANNY_WINDOW)
    high = cv2.getTrackbarPos("High", CANNY_WINDOW)
    if low >= high:
        # 把被拖动的滑块停在另一阈值旁，控件上显示的值就是实际使用的值。
        if low != previous[0] and high > 0:
            low = high - 1
            cv2.setTrackbarPos("Low", CANNY_WINDOW, low)
        else:
            high = low + 1
            cv2.setTrackbarPos("High", CANNY_WINDOW, high)
    return low, high


def resize_preview(image):
    height, width = image.shape[:2]
    size = (max(1, round(width * PREVIEW_SCALE)), max(1, round(height * PREVIEW_SCALE)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--detect-width", type=int, default=640,
                        help="轮廓检测的最大宽度，默认 640 像素，预览和测距仍用原图坐标")
    parser.add_argument("--fps", type=int, default=30, help="请求的摄像头帧率，默认 30")
    parser.add_argument("--edges", action="store_true", help="显示边缘图和阈值滑块，校准后只显示筛选通过的轮廓")
    edge_options = parser.add_mutually_exclusive_group()
    edge_options.add_argument("--sobel-threshold", type=int, default=SOBEL_THRESHOLD, metavar="T",
                              help="Sobel 初始强度阈值（0～255，默认 %(default)s）")
    edge_options.add_argument("--canny", type=int, nargs=2, metavar=("LOW", "HIGH"),
                              help="切换至 Canny 并指定初始低、高阈值，如 50 150")
    parser.add_argument("--fourcc", choices=("MJPG", "YUYV", "auto"), default="MJPG",
                        help="采集格式，默认 MJPG；auto 沿用驱动默认格式")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="只在原图指定区域内查找，默认全画面")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--sample-mm", type=float, nargs=2, action="append",
                             metavar=("DIST_MM", "SHORT_PX"),
                             help="一组实测距离(mm)和短边(px)，可重复传入多组")
    calibration.add_argument("--focal-px", type=float, help="已知的实测像素焦距")
    args = parser.parse_args()
    if not 0 <= args.sobel_threshold <= 255:
        parser.error("Sobel 阈值必须在 0 到 255 之间")
    if args.canny and not 0 <= args.canny[0] < args.canny[1]:
        parser.error("Canny 阈值须满足 0 ≤ LOW < HIGH")
    if min(args.detect_width, args.fps) <= 0:
        parser.error("检测宽度和摄像头帧率必须大于零")
    if args.roi and (min(args.roi[:2]) < 0 or min(args.roi[2:]) < 1):
        parser.error("ROI 起点必须非负，宽高必须大于零")

    focal_px = args.focal_px
    if args.sample_mm:
        samples = np.asarray(args.sample_mm)
        if not np.isfinite(samples).all() or samples.min() <= 0:
            parser.error("每组实测距离和像素短边都必须是正数")
        focal_px = float(np.mean(samples[:, 0] * samples[:, 1] / A4_SHORT_MM))
    if focal_px is not None:
        if not np.isfinite(focal_px) or focal_px <= 0:
            parser.error("像素焦距必须是有限的正数")
        print(f"使用焦距 {focal_px:.2f} px", flush=True)
    else:
        print("校准模式。请记录纸张短边像素和实测毫米数，用 --sample-mm DIST_MM SHORT_PX 启用 20–50 cm 筛选。",
              flush=True)

    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise SystemExit(f"无法打开摄像头 {args.camera}")
        if args.fourcc != "auto":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        fmt = "".join(chr((code >> n) & 255) for n in (0, 8, 16, 24))
        print(f"驱动报告 {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
              f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, "
              f"{fmt if fmt.isprintable() else '?'} "
              f"{cap.get(cv2.CAP_PROP_FPS):g} FPS", flush=True)
        history_mm = deque(maxlen=5)
        canny = args.canny
        sobel_threshold = args.sobel_threshold
        edge_window = CANNY_WINDOW if canny else SOBEL_WINDOW
        if args.edges:
            cv2.namedWindow("Camera Ruler", cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow(edge_window, cv2.WINDOW_AUTOSIZE)
            if canny:
                slider_max = max(255, canny[1])
                cv2.createTrackbar("Low", edge_window, canny[0], slider_max - 1, lambda _: None)
                cv2.createTrackbar("High", edge_window, canny[1], slider_max, lambda _: None)
            else:
                cv2.createTrackbar("Threshold", edge_window, sobel_threshold, 255, lambda _: None)
        fps_since = perf_counter()
        frame_count = 0
        fps_text = "--"
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise SystemExit("读取摄像头画面失败")
            height, width = frame.shape[:2]
            x, y, w, h = args.roi or (0, 0, width, height)
            if x + w > width or y + h > height:
                raise SystemExit(f"ROI 超出实际画面 {width}x{height}")
            # 以整个摄像头画面为基准，取正中间 50% 的宽和高。
            left, top, right, bottom = width // 4, height // 4, 3 * width // 4, 3 * height // 4
            if args.edges:
                if canny:
                    canny = read_canny_sliders(canny)
                else:
                    sobel_threshold = cv2.getTrackbarPos("Threshold", edge_window)
            box, short_px, edges = detect_with_edges(
                frame[y:y+h, x:x+w], args.detect_width, canny,
                sobel_threshold=sobel_threshold,
                center_region=(left - x, top - y, right - x, bottom - y),
                focal_px=focal_px)
            cv2.rectangle(frame, (left, top), (right, bottom), (255, 200, 45), 2)
            if box is None:
                history_mm.clear()
                label = "No A4 in 20-50 cm" if focal_px is not None else "Calibrate: center A4"
            elif focal_px is None:
                cv2.drawContours(frame, [box + np.int32([x, y])], -1, (0, 200, 255), 2)
                label = f"Sample: {short_px:.1f} px"
            else:
                cv2.drawContours(frame, [box + np.int32([x, y])], -1, (0, 255, 0), 2)
                history_mm.append(A4_SHORT_MM * focal_px / short_px)
                label = f"A4  {np.mean(history_mm) / 10:.1f} cm"
            if args.roi:
                cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), (255, 180, 0), 1)
            frame_count += 1
            now = perf_counter()
            if now - fps_since >= 1.0:
                fps_text = f"{frame_count / (now - fps_since):.1f}"
                fps_since, frame_count = now, 0
            label += f"   FPS {fps_text}"
            preview = resize_preview(frame)
            cv2.putText(preview, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 3)
            cv2.putText(preview, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 1)
            cv2.imshow("Camera Ruler", preview)
            if args.edges:
                cv2.imshow(edge_window, resize_preview(edges))
            if cv2.waitKey(1) & 0xff == ord("q"):
                if args.edges and canny:
                    low, high = read_canny_sliders(canny)
                    print(f"下次运行可使用 --canny {low} {high}", flush=True)
                elif args.edges:
                    threshold = cv2.getTrackbarPos("Threshold", edge_window)
                    print(f"下次运行可使用 --sobel-threshold {threshold}", flush=True)
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
