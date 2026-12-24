# yolo-rk3588（缩减完整版 · YOLO26 海事五类）

**[逐模块对照实验、板端历史实测与复现方法](experiments/README.md)**

已实现本地 H.264 的 MPP 解码、RGA3 预处理、DMA-BUF 与 RKNN 输入绑定，以及独立的 V4L2 YUYV 相机采集。新增 12 组视频和 5 组相机实验。历史实测和新对照的验证状态见上方报告。仓库内已归档的数据可直接运行 `python3 -B tools/verify_modules.py` 核对。

独立 CMake 工程。工具列表和独立相机实验见下文。外部 edge 项目如共用本目录，需同步新增源文件和链接依赖。五类：`swimmer / boat / jetski / life_saving_appliances / buoy`。

## 目录

```text
engine/      RKNN C API 引擎（rknn_engine.*, engine.h）
process/     postprocess_v26.*（默认：3 头 5 类，4 通道直接回归）
             postprocess_v26_3heads.cpp / _4heads.cpp（变体，见下）
             preprocess_v26.*（letterbox + BGR2RGB）
task/        yolov26_custom.*（Yolov26Custom，6/1 输出）
             yolov26_custom_3heads.cpp / _4heads.cpp（变体）
             yolov26_thread_pool.*（每线程独立 RKNN context）
yolo26/      工具：video / metrics / compare / benchmark + benchmark_stats
draw/        cv_draw（画框）
types/       Detection 等公共类型
utils/       logging / engine_helper
rkmedia/mpp_reader.* 可选 H.264 解码（FFmpeg 解封装 + MPP）
process/rga_input.*  可选 RGA3 缩放、转色与 RKNN 输入共享
tools/       线程池回归测试、对照运行和检测框匹配
rkmedia/utils/ mpp_encoder（QGC H264 编码用，依赖板端 MPP SDK）
librknn_api/ 自带 RKNN Runtime：include/ + aarch64/librknnrt.so
```

## 构建

```bash
# 独立工具（板端需 OpenCV，默认链接工程自带 librga）：
cmake -S . -B build && cmake --build build -j"$(nproc)"
# 产物：build/yolo26_video|yolo26_metrics|yolo26_compare|yolo26_benchmark

# 比赛闭环应用由 ../edge/CMakeLists.txt 构建（三个目标）：
#   maritime_edge / maritime_yolo26_benchmark / maritime_yolo26_predictions
# RKNN 头与 .so 已自带（librknn_api），板端无需再装 RKNN 开发包。
```

## 检测头变体（模型布局切换）

默认链路 = `yolov26_custom.cpp` + `postprocess_v26.cpp`：
3 头（stride 8/16/32，80×80/40×40/20×20）、5 类、每头 reg(4ch)+cls(5ch) NCHW
成对输出、4 通道直接回归、按类 NMS。

| 变体 | 用途 | 替换方式 |
|---|---|---|
| `postprocess_v26_3heads.cpp` + `yolov26_custom_3heads.cpp` | 3 头、输出顺序不固定的实验版本 | 改 CMake 源列表 |
| `postprocess_v26_4heads.cpp` + `yolov26_custom_4heads.cpp` | 4 头（含 P2 小目标头） | 改 CMake 源列表 |

注意：三个 postprocess_v26*.cpp 定义同名符号，同一目标只能编入一个。

## 工具用法（模型放 weights/）

```bash
# 单图预载，整次 Run 或线程池提交到返回，包含前后处理
./build/yolo26_benchmark --model weights/maritime.rknn --source test.png --mode npu --instances 3 --json result.json
# 图片目录预测 -> YOLO 格式 txt（供 benchmark/eval_detection.py 评测）
./build/yolo26_video weights/maritime.rknn ./images 1 ./preds
# 画框存图（人工检查）
./build/yolo26_metrics weights/maritime.rknn ./images accuracy 1 ./output
```

后处理参数：环境变量 `YOLO_CONF`（默认 0.35）、`YOLO_NMS`（默认 0.40）、
`YOLO_MAX_DET`（默认 300）。类别数固定 5（postprocess_v26.cpp 内 `class_num`）。

## RK3588 海事视频复现

默认读取路径为 OpenCV VideoCapture + FFmpeg，预处理为 OpenCV。需要硬解时编译并显式选择两个开关。以下命令在工程根目录执行。MODEL 和 VIDEO 可替换为同布局的模型及本地 H.264 MP4。

```bash
cmake -S . -B build-hw -DYOLO_MPP=ON -DYOLO_RGA=ON
cmake --build build-hw -j4
export MODEL="$HOME/Desktop/maritime/maritime-main/weights/maritime_h0_int8.rknn"
export VIDEO="$HOME/Desktop/maritime/maritime-main/data/demo/sea_test.mp4"
export BIN="$PWD/build-hw/yolo26_video"
export YOLO_CONF=0.35 YOLO_NMS=0.40 YOLO_MAX_DET=300 YOLO_NPU_POLICY=per-core YOLO_DISPLAY=0
YOLO_VIDEO_BACKEND=ffmpeg YOLO_PREPROCESS=opencv YOLO_INFLIGHT=5 "$BIN" "$MODEL" "$VIDEO" 3 - 0
YOLO_VIDEO_BACKEND=mpp YOLO_PREPROCESS=rga YOLO_INFLIGHT=3 "$BIN" "$MODEL" "$VIDEO" 3 - 0
```

* MPP 模式需要 pkg-config 能找到 rockchip_mpp、libavformat、libavcodec、libavutil，另需有权访问硬件。限默认海事模型、本地 H.264、线性 NV12、固定分辨率、无显示无录制。可用第 4 个位置参数指定预测目录（示例中的 -）。遇到不支持的格式直接报错。只需原有 OpenCV 路径可同时关闭 YOLO_RGA 与 YOLO_MPP。
* 解码器持有内部缓冲组。任务持有 MppFrame 到处理完成，不能对借来的 fd 调用 close。RGA3 读源 fd，写入每个模型通过 rknn_create_mem 分配并绑定的另一个 fd。CPU 写黑边使用 DMA_BUF_IOCTL_SYNC，RGA 同步返回后才运行推理。未消除压缩包处理、输出转换以及 SDK 内部可能的搬运。
* 视频模式的 YOLO_INFLIGHT 限制整个未交付窗口，默认线程数加二，可取 1 到 32。按 ID 取回，不主动丢帧。OpenCV 槽位等交付才复用，外部调用 submitTask 也必须保持图像只读直至完成。
* RESULT 统计从首帧读取至最后一帧输出的吞吐，不含模型加载。STAGE 单位 ms。read 含取帧等待，硬解时不等于单帧 VPU 计算时间。inference 包括 RKNN 数据接口。read_to_result 从调用读取到按序取回，未含本帧绘制/写出，也未含解码器内部此前排队。长视频分位数只采前 100 万帧。

### 回归与测速

```bash
out=$(mktemp -d)
cmake --build build-hw -j4 --target pool_test
ffmpeg -v error -i "$VIDEO" -frames:v 1 "$out/first.png"
./build-hw/pool_test "$MODEL" "$out/first.png"
YOLO_PREPROCESS=rga ./build-hw/pool_test "$MODEL" "$out/first.png"
YOLO_INFLIGHT=1 YOLO_VIDEO_BACKEND=ffmpeg YOLO_PREPROCESS=opencv "$BIN" "$MODEL" "$VIDEO" 1 "$out/ref" 0
YOLO_INFLIGHT=5 YOLO_VIDEO_BACKEND=ffmpeg YOLO_PREPROCESS=opencv "$BIN" "$MODEL" "$VIDEO" 3 "$out/cpu" 0
YOLO_INFLIGHT=5 YOLO_VIDEO_BACKEND=mpp YOLO_PREPROCESS=rga "$BIN" "$MODEL" "$VIDEO" 3 "$out/hw" 0
python3 tools/check_predictions.py "$out/ref" "$out/cpu" "$out/hw" --frames 300
python3 tools/replay.py "$BIN" "$MODEL" "$VIDEO" "$out/runs" --frames 300 --rounds 3
echo "$out"
```

匹配脚本要求从 0 开始的连续帧号。按同帧同类、IoU 降序一一匹配，只衡量一致性。重放脚本轮换 5 个配置，包含首帧，不输出预测文件，保留每次日志与 runs.csv。请按实际输入调整 --frames。请勿用无标注对照结果推算 mAP。

### 独立 V4L2 采集入口（Linux 用户态）

```bash
cmake --build build-hw --target yolo26_camera v4l2_test -j4
./build-hw/v4l2_test
# 仅在确认 videoN 为支持 YUYV 的摄像头后运行，以下最多出队 300 帧
./build-hw/yolo26_camera "$MODEL" /dev/videoN 300
```

请求 640×480 的单平面逐行 YUYV，按 S_FMT 返回的实际宽高、bytesperline 处理。poll 后 DQBUF，OpenCV 转为独立 BGR 槽，立即 QBUF。三槽满时丢掉本次新帧，仍归还采集槽，只给接纳的帧分配连续任务 ID。计数区分 damaged、drop_new 和 sequence_gaps（序号不连续次数）。不保存画面。模拟测试只验证用户态逻辑，不代表摄像头驱动、真实 DMA 或传感器已完成验证。摄像头路径没有接 MPP、EXPBUF 或 MJPEG，文件路径运行方式保持不变。
