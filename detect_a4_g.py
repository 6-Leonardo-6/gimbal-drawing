
import cv2
import numpy as np
import os
import time


# ==========================================
# 1. 基本参数配置
# ==========================================

# MF500摄像头设备路径
CAMERA_LIST = [
    "/dev/video1",
    "/dev/video2"
]

# A4纸长宽比
A4_RATIO = 297 / 210

# 长宽比允许误差范围
RATIO_MIN = 1.25
RATIO_MAX = 1.65

# 白色区域HSV阈值
LOWER_WHITE = np.array([0, 0, 160])
UPPER_WHITE = np.array([180, 70, 255])

# 最小轮廓面积比例
MIN_AREA_RATIO = 0.05

# 最大轮廓面积比例
MAX_AREA_RATIO = 0.95

# 透视变换输出尺寸
WARP_WIDTH = 840
WARP_HEIGHT = 1188

# 是否使用图形界面
SHOW_WINDOWS = bool(
    os.environ.get("DISPLAY")
    or os.environ.get("WAYLAND_DISPLAY")
)

# 无图形界面时的图片保存路径
SAVE_PATH = "/root/a4_detect_result.jpg"
MASK_PATH = "/root/a4_mask.jpg"


# ==========================================
# 2. 打开MF500摄像头
# ==========================================

def open_camera():

    for device in CAMERA_LIST:

        print("正在尝试打开摄像头:", device)

        cap = cv2.VideoCapture(
            device,
            cv2.CAP_V4L2
        )

        if not cap.isOpened():

            print("无法打开:", device)

            cap.release()
            continue

        # 减少缓存
        cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        # 等待摄像头输出图像
        for i in range(10):

            ret, frame = cap.read()

            if ret and frame is not None:

                print("==============================")
                print("摄像头打开成功！")
                print("设备:", device)
                print("分辨率:", frame.shape[1],
                      "x", frame.shape[0])
                print("==============================")

                return cap

            time.sleep(0.1)

        print("设备无法正常读取图像:", device)

        cap.release()

    raise RuntimeError(
        "无法打开MF500摄像头，请检查设备连接和视频节点"
    )


# ==========================================
# 3. 四个顶点排序
# ==========================================

def order_points(pts):

    pts = pts.reshape(
        4, 2
    ).astype("float32")

    rect = np.zeros(
        (4, 2),
        dtype="float32"
    )

    s = pts.sum(axis=1)

    rect[0] = pts[np.argmin(s)]  # 左上
    rect[2] = pts[np.argmax(s)]  # 右下

    d = np.diff(pts, axis=1)

    rect[1] = pts[np.argmin(d)]  # 右上
    rect[3] = pts[np.argmax(d)]  # 左下

    return rect


# ==========================================
# 4. 计算纸张宽度、高度和长宽比
# ==========================================

def calculate_ratio(points):

    # 上边
    width1 = np.linalg.norm(
        points[1] - points[0]
    )

    # 下边
    width2 = np.linalg.norm(
        points[2] - points[3]
    )

    paper_width = (
        width1 + width2
    ) / 2

    # 左边
    height1 = np.linalg.norm(
        points[3] - points[0]
    )

    # 右边
    height2 = np.linalg.norm(
        points[2] - points[1]
    )

    paper_height = (
        height1 + height2
    ) / 2

    if paper_width < 1 or paper_height < 1:

        return None, None, None

    ratio = paper_height / paper_width

    return paper_width, paper_height, ratio


# ==========================================
# 5. A4纸透视变换
# ==========================================

def perspective_transform(frame, points):

    dst = np.array([
        [0, 0],
        [WARP_WIDTH - 1, 0],
        [WARP_WIDTH - 1, WARP_HEIGHT - 1],
        [0, WARP_HEIGHT - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(
        points,
        dst
    )

    warped = cv2.warpPerspective(
        frame,
        M,
        (WARP_WIDTH, WARP_HEIGHT)
    )

    return warped


# ==========================================
# 6. A4白纸检测
# ==========================================

def detect_a4(frame):

    H, W = frame.shape[:2]

    # 保留原始图像
    result = frame.copy()

    # --------------------------------------
    # 高斯滤波
    # --------------------------------------

    blur = cv2.GaussianBlur(
        frame,
        (5, 5),
        0
    )

    # --------------------------------------
    # HSV颜色空间
    # --------------------------------------

    hsv = cv2.cvtColor(
        blur,
        cv2.COLOR_BGR2HSV
    )

    # --------------------------------------
    # 白色区域提取
    # --------------------------------------

    mask = cv2.inRange(
        hsv,
        LOWER_WHITE,
        UPPER_WHITE
    )

    # --------------------------------------
    # 形态学处理
    # --------------------------------------

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    # --------------------------------------
    # 查找轮廓
    # --------------------------------------

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    detected = False

    warped = None

    # --------------------------------------
    # 遍历轮廓
    # --------------------------------------

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area < W * H * MIN_AREA_RATIO:
            continue

        if area > W * H * MAX_AREA_RATIO:
            continue

        # 多边形近似
        peri = cv2.arcLength(
            cnt,
            True
        )

        approx = cv2.approxPolyDP(
            cnt,
            0.02 * peri,
            True
        )

        # 必须是四边形
        if len(approx) != 4:
            continue

        # 必须是凸四边形
        if not cv2.isContourConvex(approx):
            continue

        # 四个顶点排序
        points = order_points(
            approx
        )

        # 计算宽度、高度和长宽比
        paper_width, paper_height, ratio = (
            calculate_ratio(points)
        )

        if ratio is None:
            continue

        # 必须竖直放置
        if paper_height <= paper_width:
            continue

        # A4比例判断
        if not RATIO_MIN <= ratio <= RATIO_MAX:
            continue

        # ----------------------------------
        # 检测成功
        # ----------------------------------

        detected = True

        # 绘制绿色轮廓
        cv2.polylines(
            result,
            [points.astype(np.int32)],
            True,
            (0, 255, 0),
            3
        )

        # 标记四个角
        for p in points:

            x, y = p.astype(int)

            cv2.circle(
                result,
                (x, y),
                7,
                (0, 0, 255),
                -1
            )

        # 显示检测信息
        cv2.putText(
            result,
            "A4 PAPER DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            "Ratio: {:.3f}".format(ratio),
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # 透视变换
        warped = perspective_transform(
            frame,
            points
        )

        # 只检测最大一个符合条件的轮廓
        break

    # --------------------------------------
    # 未检测到A4纸
    # --------------------------------------

    if not detected:

        cv2.putText(
            result,
            "NO A4 PAPER",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    return result, mask, warped, detected


# ==========================================
# 7. 主程序
# ==========================================

def main():

    cap = open_camera()

    print("A4白纸检测程序启动")
    print("A4标准长宽比:", round(A4_RATIO, 3))

    if SHOW_WINDOWS:

        print("图形界面模式")
    else:

        print("无图形界面模式")
        print("检测图片将保存到:", SAVE_PATH)

    last_save_time = 0
    last_print_time = 0

    try:

        while True:

            # 读取摄像头图像
            ret, frame = cap.read()

            if not ret or frame is None:

                print("摄像头读取失败")
                time.sleep(0.1)
                continue

            # 执行A4检测
            result, mask, warped, detected = (
                detect_a4(frame)
            )

            current_time = time.time()

            # ----------------------------------
            # 图形界面显示
            # ----------------------------------

            if SHOW_WINDOWS:

                cv2.imshow(
                    "A4 Detection",
                    result
                )

                cv2.imshow(
                    "White Mask",
                    mask
                )

                if warped is not None:

                    cv2.imshow(
                        "A4 Perspective",
                        warped
                    )

                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):

                    break

            # ----------------------------------
            # 无图形界面模式
            # ----------------------------------

            else:

                if detected:

                    if current_time - last_print_time > 2:

                        print("检测到A4白纸！")

                        last_print_time = current_time

                    # 每隔一秒保存检测结果
                    if current_time - last_save_time > 1:

                        cv2.imwrite(
                            SAVE_PATH,
                            result
                        )

                        cv2.imwrite(
                            MASK_PATH,
                            mask
                        )

                        if warped is not None:

                            cv2.imwrite(
                                "/root/a4_warped.jpg",
                                warped
                            )

                        last_save_time = current_time

                else:

                    if current_time - last_print_time > 2:

                        print("未检测到A4白纸")

                        last_print_time = current_time

    except KeyboardInterrupt:

        print("\n用户停止程序")

    finally:

        cap.release()

        if SHOW_WINDOWS:

            cv2.destroyAllWindows()

        print("摄像头资源已释放")
        print("程序退出")


# ==========================================
# 8. 程序入口
# ==========================================

if __name__ == "__main__":

    main()
