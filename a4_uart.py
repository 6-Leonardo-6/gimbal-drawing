"""Measure a portrait A4 sheet with a calibrated camera and report it over UART."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from detect_a4 import detect_a4, draw_detection, estimate_pose


LOST = b"A4,LOST\n"


def calibrate(args: argparse.Namespace) -> None:
    pattern = (args.cols, args.rows)
    board = np.zeros((args.cols * args.rows, 3), dtype=np.float32)
    board[:, :2] = np.indices(pattern).T.reshape(-1, 2) * args.square_mm
    object_points, image_points = [], []
    size = None
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot read calibration image {path}")
        if size is not None and size != gray.shape[::-1]:
            raise ValueError("Calibration images must share the camera's capture resolution")
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCornersSB(gray, pattern)
        if found:
            object_points.append(board)
            image_points.append(corners)
        print(f"{path.name}: {'OK' if found else 'checkerboard not found'}")
    if len(image_points) < 8:
        raise ValueError(f"Need at least 8 valid checkerboard views, got {len(image_points)}")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
    if not np.isfinite(rms) or not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
        raise ValueError("Camera calibration did not converge to finite parameters")
    with args.output.open("wb") as output:
        np.savez(output, matrix=matrix, distortion=distortion, size=np.array(size))
    print(f"{args.output}: {len(image_points)} views, reprojection RMS {rms:.2f} px")


def encode_pose(pixels: tuple[float, float], center: np.ndarray, corners: np.ndarray) -> bytes:
    fields = (*pixels, np.linalg.norm(center), *center, *corners.ravel())
    return ("A4," + ",".join(str(round(float(value))) for value in fields) + "\n").encode("ascii")


def run(args: argparse.Namespace) -> None:
    with np.load(args.calibration) as calibration:
        matrix = calibration["matrix"]
        distortion = calibration["distortion"]
        width, height = map(int, calibration["size"])

    camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
    port = None
    try:
        if not camera.isOpened():
            raise OSError(f"Cannot open camera {args.camera}")
        if args.mjpg:
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if args.serial:
            import serial

            port = serial.Serial(args.serial, 115200, write_timeout=0.3)

        next_report = 0.0
        while True:
            okay, frame = camera.read()
            if not okay or frame is None:
                raise OSError(f"Cannot read a frame from camera {args.camera}")
            if frame.shape[:2] != (height, width):
                raise ValueError(f"Camera returned {frame.shape[1]}x{frame.shape[0]}, calibration is {width}x{height}")

            paper, mask = detect_a4(frame, args.min_v, args.max_s, args.min_area)
            pose = estimate_pose(paper.corners, matrix, distortion) if paper is not None else None
            packet = LOST
            if pose is not None and pose[0] <= args.max_rms:
                _, center, corners = pose
                packet = encode_pose(paper.center, center, corners)
            now = time.monotonic()
            if now >= next_report:
                if port is not None:
                    port.write(packet)
                if args.headless or port is None:
                    print(packet.decode("ascii"), end="", flush=True)
                next_report = now + 0.1

            if not args.headless:
                preview = draw_detection(frame, paper if packet != LOST else None)
                if packet != LOST:
                    cv2.putText(preview, f"Camera range: {np.linalg.norm(center):.0f} mm", (10, 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 0), 1, cv2.LINE_AA)
                cv2.imshow("A4 pose", preview)
                if args.mask:
                    cv2.imshow("A4 binary mask", mask)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    break
    finally:
        camera.release()
        if port is not None:
            try:
                port.write(LOST)
            except OSError:
                pass
            finally:
                port.close()
        if not args.headless:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    calibration = subparsers.add_parser("calibrate")
    calibration.add_argument("--images", type=Path, required=True)
    calibration.add_argument("--cols", type=int, required=True, help="checkerboard inner corners across")
    calibration.add_argument("--rows", type=int, required=True, help="checkerboard inner corners down")
    calibration.add_argument("--square-mm", type=float, required=True, help="actual square side length")
    calibration.add_argument("--output", type=Path, default=Path("camera_a4.npz"))
    capture = subparsers.add_parser("run")
    capture.add_argument("--calibration", type=Path, default=Path("camera_a4.npz"))
    capture.add_argument("--camera", type=int, default=0)
    capture.add_argument("--serial", help="USB-to-TTL serial device, such as /dev/ttyUSB0")
    capture.add_argument("--mjpg", action="store_true", help="request MJPG camera format")
    capture.add_argument("--headless", action="store_true")
    capture.add_argument("--mask", action="store_true")
    capture.add_argument("--min-v", type=int, help="override the automatic Otsu brightness threshold, 0-255")
    capture.add_argument("--max-s", type=int, default=85)
    capture.add_argument("--min-area", type=float, default=0.015)
    capture.add_argument("--max-rms", type=float, default=3.0, help="maximum pose reprojection error in px")
    args = parser.parse_args()
    if args.command == "calibrate":
        if args.cols < 3 or args.rows < 3 or not np.isfinite(args.square_mm) or args.square_mm <= 0:
            parser.error("Use at least 3 x 3 inner corners and a positive square size")
        calibrate(args)
    else:
        if ((args.min_v is not None and not 0 <= args.min_v <= 255)
                or not (0 <= args.max_s <= 255 and 0 < args.min_area < 1)):
            parser.error("Invalid binary mask thresholds")
        if not np.isfinite(args.max_rms) or args.max_rms <= 0 or (args.mask and args.headless):
            parser.error("Use a positive pose error threshold and request --mask with a display")
        run(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, ImportError, cv2.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
