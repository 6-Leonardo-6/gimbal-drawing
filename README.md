# 垂直平面激光云台绘图仪

本项目使用摄像头识别竖直放置的 A4 纸，通过香橙派计算纸面位置，并经串口发送给 STM32。STM32 将纸面上的图形轨迹转换为云台角度，驱动两轴步进电机控制激光绘图。

当前文档根据本地项目文件整理。绘图精度、完成时间与实机表现需要结合实际装置测量验证。

## 功能与组成

- 使用 OpenCV 识别 A4 纸的边界和中心，通过相机标定估算纸面位置。
- 通过串口向 STM32 发送纸心与四角坐标，支持识别丢失提示。
- STM32 程序提供三角形、六边形和五角星轨迹、按键控制与停止功能。
- 提供步进电机云台的 SolidWorks 零件和 STL 模型。

## 项目文件

| 路径 | 用途 |
| --- | --- |
| `a4_uart.py` | 相机棋盘格标定及视觉数据串口发送 |
| `detect_a4.py` | A4 识别、预览与姿态估计，供串口程序调用 |
| `white_a4.py` | 独立的白纸识别、预览和简易测距程序 |
| `a4_camera_ruler.py`、`detect_a4_g.py` | 白纸识别和测距的其他实验脚本 |
| `final_(3)_6_6.py` | 黑框与图形识别实验程序 |
| `stm32/` | 绘图模块及 STM32CubeMX、Keil 工程 |
| `2025电赛42步进电机云台/` | SolidWorks 零件和 STL 模型 |
| [云台绘图使用说明.md](云台绘图使用说明.md) | 接线、标定、运行、配置及实机验收说明 |

## 准备环境

硬件包括香橙派、USB 摄像头、STM32F103C8T6、两轴步进电机及其驱动器、激光模块和 USB 转 TTL 模块。串口、电机总线与供电方式应按实际硬件接线。

以下命令以 Debian 或 Ubuntu 为例，安装 Python、OpenCV、NumPy、串口库和摄像头工具。

```bash
sudo apt update
sudo apt install python3-opencv python3-numpy python3-serial v4l-utils ffmpeg
v4l2-ctl --list-devices
```

## 相机标定与视觉程序

先将 `a4_uart.py` 和 `detect_a4.py` 放在同一目录。使用不同位置和角度的棋盘格照片进行标定。示例为 9 × 6 个内角点、每格边长 20 mm，实际参数应与棋盘一致。

```bash
python3 a4_uart.py calibrate --images calib --cols 9 --rows 6 --square-mm 20
```

标定结果默认保存为 `camera_a4.npz`。采集棋盘照片、标定和运行时需保持相同的摄像头分辨率、对焦和变焦设置。照片采集方法见[使用说明](云台绘图使用说明.md)。

有桌面环境时可先预览纸张识别结果。

```bash
python3 detect_a4.py --camera 0 --mjpg --calibration camera_a4.npz --fullscreen --binary
```

确认串口设备后，运行以下命令向 STM32 发送数据，设备名需替换为实际路径。

```bash
python3 a4_uart.py run --camera 0 --mjpg --serial /dev/ttyUSB0 --headless
```

只需查看白纸识别时，也可独立运行 `python3 white_a4.py --camera 0`。该脚本使用自己的测距标定方式。

## STM32 工程

使用 Keil 打开 `stm32/A4Plotter/MDK-ARM/A4Plotter.uvprojx`。工程引用上层 `stm32/` 中的绘图模块，移动工程时请保留整个目录。

USART1 用于接收香橙派数据，USART2 用于电机总线，默认均为 115200 8N1。引脚表、串口数据格式和驱动器配置详见[使用说明](云台绘图使用说明.md)。在 `stm32/A4Plotter/Core/Src/plotter_app.c` 中根据实机设置电机地址、脉冲数、运动方向、零位、机械限位及相机和激光器的位置参数。

工程默认关闭激光输出。先检查接线和激光控制极性，完成空载走位与参数校准后，再按使用说明配置激光输出。实机运行前应确认机械运动范围，并避免激光照射眼睛。

## 验证状态

本地工程附带的 Keil 构建日志记录了零错误、零警告的构建结果。相机识别效果、图形尺寸、绘制时间和光斑大小均需在实际设备上验证，具体验收步骤见[使用说明](云台绘图使用说明.md)。
