"""Detect a fully visible, plain white A4 sheet in a camera frame."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np


@dataclass
class PaperDetection:
    # Clockwise image coordinates, starting at the corner with the smallest x+y.
    corners: np.ndarray
    center: tuple[float, float]
    distance_mm: float | None = None

    @property
    def in_range(self) -> bool | None:
        if self.distance_mm is None:
            return None
        return MIN_DISTANCE_MM <= self.distance_mm <= MAX_DISTANCE_MM


@dataclass(frozen=True)
class CameraCalibration:
    matrix: np.ndarray
    distortion: np.ndarray
    size: tuple[int, int]  # Width, height in pixels.


A4_RATIO = 297 / 210
A4_POINTS = np.array([
    [-105.0, -148.5, 0.0], [105.0, -148.5, 0.0],
    [105.0, 148.5, 0.0], [-105.0, 148.5, 0.0],
])
MIN_DISTANCE_MM = 200.0
MAX_DISTANCE_MM = 500.0
MAX_POSE_RMS_PX = 3.0
DETECTION_LONG_SIDE = 800
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
PREVIEW_WINDOW = "A4 detection"
MASK_WINDOW = "White mask"


def load_calibration(path: Path) -> CameraCalibration:
    with np.load(path, allow_pickle=False) as data:
        matrix = np.asarray(data["matrix"], dtype=np.float64)
        distortion = np.asarray(data["distortion"], dtype=np.float64).ravel()
        size = np.asarray(data["size"], dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
            matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or
            distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all() or
            size.shape != (2,) or not np.isfinite(size).all() or
            np.any(size <= 0) or not np.array_equal(size, np.floor(size))):
        raise ValueError(f"invalid camera calibration: {path}")
    return CameraCalibration(matrix, distortion, (int(size[0]), int(size[1])))


def estimate_pose(
    corners: np.ndarray, matrix: np.ndarray, distortion: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Return reprojection RMS, center and TL/TR/BR/BL in camera coordinates (mm)."""
    pixel_orders = []
    for index in range(4):
        pixels = np.ascontiguousarray(np.roll(corners, -index, axis=0), dtype=np.float64)
        # The paper is portrait and the camera is mounted upright.
        if pixels[0, 0] < pixels[1, 0] and pixels[:2, 1].sum() < pixels[2:, 1].sum():
            pixel_orders.append(pixels)

    best = None
    # Nearly frontal rounded rectangles can yield NaNs or a spurious tilt
    # with IPPE. Only retry with iterative PnP when the initial fit is poor.
    for solver in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        for pixels in pixel_orders:
            _, rotations, translations, _ = cv2.solvePnPGeneric(
                A4_POINTS, pixels, matrix, distortion, flags=solver,
            )
            for rotation, translation in zip(rotations, translations):
                orientation, _ = cv2.Rodrigues(rotation)
                center = translation.reshape(3)
                points = A4_POINTS @ orientation.T + center
                if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
                    continue
                projected, _ = cv2.projectPoints(A4_POINTS, rotation, translation, matrix, distortion)
                residuals = projected.reshape(4, 2) - pixels
                rms = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
                if np.isfinite(rms) and (best is None or rms < best[0]):
                    best = rms, center, points
        if best is not None and best[0] <= MAX_POSE_RMS_PX:
            break
    return best


def paper_quads(binary: np.ndarray, min_pixels: float):
    """Propose four-sided boundaries, including paper enclosed by background edges."""
    height, width = binary.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_pixels:
            continue
        perimeter = cv2.arcLength(contour, True)
        for tolerance in (0.012, 0.025, 0.045):
            quad = cv2.approxPolyDP(contour, tolerance * perimeter, True)
            if len(quad) == 4:
                break
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        if abs(cv2.contourArea(quad) - area) > 0.12 * area:
            continue
        corners = quad.reshape(4, 2)
        if (corners.min() < 2 or corners[:, 0].max() >= width - 2
                or corners[:, 1].max() >= height - 2):
            continue
        if cv2.contourArea(quad, oriented=True) < 0:
            corners = corners[::-1]
        yield np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)


def paper_score(corners: np.ndarray, mask: np.ndarray, neutral: np.ndarray,
                edges: np.ndarray, gray: np.ndarray) -> float:
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 12:
        return 0.0
    directions = sides / lengths[:, None]
    angle_error = np.max(np.abs(np.sum(directions * np.roll(directions, 1, axis=0), axis=1)))
    opposite = lengths[:2] + lengths[2:]
    ratio = opposite.max() / opposite.min()
    if angle_error > 0.68 or not 1.08 <= ratio <= 1.95:
        return 0.0
    # A nearly rectangular outline should have proportions close to A4.
    # Allow more foreshortening when the opposite sides visibly converge.
    taper = np.max(np.abs(lengths[:2] - lengths[2:]) / opposite)
    if abs(np.log(ratio / A4_RATIO)) > 0.13 + taper + 0.40 * angle_error:
        return 0.0

    # Sample inside the boundary so the rim of a screen or a picture frame
    # cannot supply all the white pixels. A hard shadow can split a real page.
    x, y, w, h = cv2.boundingRect(corners)
    core = np.zeros((h, w), np.uint8)
    inner = np.rint(0.90 * corners + 0.10 * corners.mean(axis=0)).astype(np.int32)
    cv2.fillConvexPoly(core, inner - (x, y), 255)
    roi = np.s_[y:y+h, x:x+w]
    bright_fraction = cv2.mean(mask[roi], core)[0] / 255
    neutral_fraction = cv2.mean(neutral[roi], core)[0] / 255
    texture = cv2.mean(edges[roi], core)[0] / 255
    if neutral_fraction < 0.76 or texture > 0.055:
        return 0.0

    # Compare corresponding samples just inside/outside each side. This also
    # lets a shadowed sheet qualify when global binarization misses its interior.
    offsets = np.linspace(0.12, 0.88, 21)[None, :, None]
    rim = corners[:, None, :] + offsets * sides[:, None, :]
    normals = directions[:, ::-1] * np.array([-1, 1])
    step = np.clip(lengths.min() * 0.035, 3, 10)
    bounds = np.array([gray.shape[1] - 1, gray.shape[0] - 1])
    inside = np.clip(np.rint(rim + step * normals[:, None]), 0, bounds).astype(int)
    outside = np.clip(np.rint(rim - step * normals[:, None]), 0, bounds).astype(int)
    contrast = (gray[inside[..., 1], inside[..., 0]].astype(float)
                - gray[outside[..., 1], outside[..., 0]])
    side_contrast = np.median(contrast, axis=1)
    if np.count_nonzero(np.abs(side_contrast) >= 6) < 3:
        return 0.0
    if bright_fraction < 0.45 and np.count_nonzero(side_contrast >= 8) < 3:
        return 0.0
    if np.count_nonzero(side_contrast >= 6) < 2:
        return 0.0
    area = cv2.contourArea(corners)
    shape = 1 / (1 + 2 * abs(ratio - A4_RATIO) + 0.5 * angle_error)
    return np.sqrt(area) * shape * neutral_fraction * (1 - 8 * texture) * (0.7 + 0.3 * bright_fraction)


def split_brightness(value: np.ndarray, region: np.ndarray, neutral: np.ndarray,
                     min_pixels: float) -> np.ndarray | None:
    samples = value[region != 0]
    if samples.size < min_pixels or np.ptp(samples) < 12:
        return None
    threshold, _ = cv2.threshold(samples, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return cv2.bitwise_and(neutral, cv2.compare(value, threshold, cv2.CMP_GT))


def detect_a4(
    frame: np.ndarray, min_v: int | None = None, max_s: int = 85, min_area: float = 0.02,
    *, calibration: CameraCalibration | None = None,
) -> tuple[PaperDetection | None, np.ndarray]:
    """Binarize, locate a plain quadrilateral by its boundaries, then measure it."""
    height, width = frame.shape[:2]
    scale = min(1.0, DETECTION_LONG_SIDE / max(width, height))
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    value = cv2.GaussianBlur(hsv[:, :, 2], (5, 5), 0)
    if min_v is None:
        _, bright = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    else:
        bright = cv2.inRange(value, min_v, 255)
    neutral = cv2.inRange(hsv[:, :, 1], 0, max_s)
    mask = cv2.morphologyEx(cv2.bitwise_and(bright, neutral), cv2.MORPH_CLOSE, CLOSE_KERNEL)

    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(enhanced, (5, 5), 0), 18, 55)
    boundaries = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, CLOSE_KERNEL)
    min_pixels = min_area * gray.size
    proposals = [(boundaries, mask), (mask, mask)]
    if min_v is None:
        # Look below the first threshold for shadowed paper and above it for
        # paper touching another bright surface. Keep the complete sheet in
        # competition even when a lit fragment already looks rectangular.
        for region in (cv2.bitwise_not(bright), bright):
            layer = split_brightness(value, region, neutral, min_pixels)
            if layer is not None:
                proposals.append((layer, layer))

    best_corners = None
    best_score = 0.0
    for binary, white_mask in proposals:
        for candidate in paper_quads(binary, min_pixels):
            score = paper_score(candidate, white_mask, neutral, edges, gray)
            if score > best_score:
                best_corners, best_score, mask = candidate, score, white_mask

    if scale < 1:
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    if best_corners is None:
        return None, mask

    # Restore full camera coordinates before pose estimation. Refine against
    # the original pixels so resizing does not set the accuracy of ranging.
    factors = np.array([width / gray.shape[1], height / gray.shape[0]])
    initial = ((best_corners + 0.5) * factors - 0.5).astype(np.float32)
    refined = initial.copy()
    radius = max(3, round(3 * max(factors)))
    if min(gray.shape) > 12:
        full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if scale < 1 else gray
        cv2.cornerSubPix(full_gray, refined.reshape(4, 1, 2), (radius, radius), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.05))
        moved = np.linalg.norm(refined - initial, axis=1) > radius
        refined[moved] = initial[moved]
    corners = np.rint(refined).astype(np.int32)
    p0, p1, p2, p3 = corners.astype(np.float64)
    diagonal = p2 - p0
    t, _ = np.linalg.solve(np.column_stack((diagonal, p1 - p3)), p1 - p0)
    cx, cy = p0 + t * diagonal
    best = PaperDetection(corners, (float(cx), float(cy)))
    if calibration is not None and calibration.size == (width, height):
        pose = estimate_pose(corners, calibration.matrix, calibration.distortion)
        if pose is not None and pose[0] <= MAX_POSE_RMS_PX:
            best.distance_mm = float(np.linalg.norm(pose[1]))
    return best, mask


def detection_labels(paper: PaperDetection | None, show_distance: bool) -> list[str]:
    if paper is None:
        return ["A4 not found"]
    cx, cy = paper.center
    labels = [f"A4 center: ({cx:.1f}, {cy:.1f}) px"]
    if paper.distance_mm is not None:
        distance = f"Distance: {paper.distance_mm / 10:.1f} cm"
        labels.append(distance if paper.in_range else f"{distance} (outside 20-50 cm)")
    elif show_distance:
        labels.append("Distance unavailable")
    return labels


def draw_detection(
    frame: np.ndarray, paper: PaperDetection | None, *, show_distance: bool = False
) -> np.ndarray:
    preview = frame.copy()
    if paper is None:
        color = (0, 100, 255)
    else:
        color = (0, 230, 0)
        cv2.polylines(preview, [paper.corners], True, color, 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(paper.corners.tolist()):
            cv2.circle(preview, (x, y), 4, color, -1, cv2.LINE_AA)
            cv2.putText(preview, str(i), (x + 5, y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        cx, cy = paper.center
        cv2.drawMarker(preview, (round(cx), round(cy)), (0, 0, 255),
                       cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)

    for row, label in enumerate(detection_labels(paper, show_distance), start=1):
        cv2.putText(preview, label, (10, row * 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2, cv2.LINE_AA)
    return preview


def draw_binary_detection(
    mask: np.ndarray, paper: PaperDetection | None, *, show_distance: bool = False
) -> np.ndarray:
    preview = mask.copy()
    # Black outlines keep the white marks readable on both mask values.
    strokes = ((0, 5), (255, 2))
    if paper is not None:
        cx, cy = paper.center
        center = (round(cx), round(cy))
        for color, thickness in strokes:
            cv2.polylines(preview, [paper.corners], True, color, thickness, cv2.LINE_8)
            cv2.drawMarker(preview, center, color, cv2.MARKER_CROSS, 18, thickness, cv2.LINE_8)
    for row, label in enumerate(detection_labels(paper, show_distance), start=1):
        for color, thickness in strokes:
            cv2.putText(preview, label, (10, row * 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, color, thickness, cv2.LINE_8)
    return preview


def print_detection(paper: PaperDetection | None, *, include_distance: bool = False) -> None:
    result = {"found": paper is not None, "corners": None, "center": None}
    if paper is not None:
        result["corners"] = paper.corners.tolist()
        result["center"] = [round(value, 2) for value in paper.center]
    if include_distance:
        distance_mm = paper.distance_mm if paper is not None else None
        result["distance_cm"] = round(distance_mm / 10, 1) if distance_mm is not None else None
        result["in_range"] = paper.in_range if paper is not None else None
    print(json.dumps(result), flush=True)


def open_preview(*, fullscreen: bool, show_mask: bool) -> None:
    if show_mask:
        cv2.namedWindow(MASK_WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    if fullscreen:
        try:
            cv2.setWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except cv2.error:
            print("Fullscreen is unavailable; using a resizable preview window.", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    source.add_argument("--image", type=Path, help="detect from a single image")
    parser.add_argument("--calibration", type=Path, help="camera_a4.npz; measure the detected paper and check 20–50 cm")
    parser.add_argument("--mjpg", action="store_true", help="request the camera's MJPG capture format")
    parser.add_argument("--min-v", type=int, help="override the automatic Otsu brightness threshold, 0-255")
    parser.add_argument("--max-s", type=int, default=85, help="maximum paper saturation, 0-255")
    parser.add_argument("--min-area", type=float, default=0.02, help="minimum fraction of frame area")
    parser.add_argument("--headless", action="store_true", help="print JSON without opening windows")
    parser.add_argument("--fullscreen", action="store_true", help="show the camera or image preview fullscreen")
    parser.add_argument("--binary", action="store_true", help="show the binary mask with detection results")
    parser.add_argument("--mask", action="store_true", help="show the binary mask in a second window")
    parser.add_argument("--output", type=Path, help="save the annotated image (with --image)")
    args = parser.parse_args()
    if (args.min_v is not None and not 0 <= args.min_v <= 255) or not 0 <= args.max_s <= 255:
        parser.error("--min-v and --max-s must be between 0 and 255")
    if not 0 < args.min_area < 1:
        parser.error("--min-area must be between 0 and 1, exclusive")
    if args.output and not args.image:
        parser.error("--output requires --image")
    if args.mask and args.headless:
        parser.error("--mask requires a display")
    if args.fullscreen and args.headless:
        parser.error("--fullscreen requires a display")
    if args.binary and args.headless:
        parser.error("--binary requires a display")

    thresholds = (args.min_v, args.max_s, args.min_area)
    show_distance = args.calibration is not None
    calibration = None
    if show_distance:
        try:
            calibration = load_calibration(args.calibration)
        except (OSError, ValueError, KeyError) as error:
            print(f"Distance unavailable: {error}. Continuing with A4 detection.", file=sys.stderr)
    show_mask = args.mask and not args.binary
    if args.image:
        # Decode from bytes to support paths with Chinese characters on Windows.
        frame = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"cannot decode image: {args.image}")
        paper, mask = detect_a4(frame, *thresholds, calibration=calibration)
        print_detection(paper, include_distance=show_distance)
        if args.output or not args.headless:
            preview = draw_detection(frame, paper, show_distance=show_distance)
        if args.output:
            ok, encoded = cv2.imencode(args.output.suffix, preview)
            if not ok:
                raise ValueError(f"cannot encode image: {args.output}")
            args.output.write_bytes(encoded.tobytes())
        if not args.headless:
            try:
                open_preview(fullscreen=args.fullscreen, show_mask=show_mask)
                display = draw_binary_detection(mask, paper, show_distance=show_distance) if args.binary else preview
                cv2.imshow(PREVIEW_WINDOW, display)
                if show_mask:
                    cv2.imshow(MASK_WINDOW, mask)
                cv2.waitKey(0)
            finally:
                cv2.destroyAllWindows()
        return 0

    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise OSError(f"cannot open camera {args.camera}")
        if args.mjpg:
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if calibration is not None:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, calibration.size[0])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, calibration.size[1])
        if not args.headless:
            open_preview(fullscreen=args.fullscreen, show_mask=show_mask)
        next_report = 0.0
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise OSError(f"cannot read a frame from camera {args.camera}")
            paper, mask = detect_a4(frame, *thresholds, calibration=calibration)
            if args.headless:
                now = time.monotonic()
                if now >= next_report:
                    print_detection(paper, include_distance=show_distance)
                    next_report = now + 0.2
            else:
                if args.binary:
                    preview = draw_binary_detection(mask, paper, show_distance=show_distance)
                else:
                    preview = draw_detection(frame, paper, show_distance=show_distance)
                cv2.imshow(PREVIEW_WINDOW, preview)
                if show_mask:
                    cv2.imshow(MASK_WINDOW, mask)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break
    finally:
        camera.release()
        if not args.headless:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, cv2.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(0)
