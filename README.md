# yolo-rk3588（缩减完整版 · YOLO26 海事五类）

从完整工程缩减出的 YOLO26 RK3588 推理链路，供 `../edge/`（maritime_edge）
与四个独立工具共同编译。五类：`swimmer / boat / jetski / life_saving_appliances / buoy`。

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
rkmedia/utils/ mpp_encoder（QGC H264 编码用，依赖板端 MPP SDK）
librknn_api/ 自带 RKNN Runtime：include/ + aarch64/librknnrt.so
```

## 构建

```bash
# 独立工具（在板端，需要系统 OpenCV/librga）：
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
# 纯模型 FPS（speed 模式，1/3 实例）
./build/yolo26_benchmark weights/maritime.rknn ./images speed 3
# 图片目录预测 -> YOLO 格式 txt（供 benchmark/eval_detection.py 评测）
./build/yolo26_video weights/maritime.rknn ./images 1 ./preds
# 画框存图（人工检查）
./build/yolo26_metrics weights/maritime.rknn ./images accuracy 1 ./output
```

后处理参数：环境变量 `YOLO_CONF`（默认 0.35）、`YOLO_NMS`（默认 0.40）、
`YOLO_MAX_DET`（默认 300）。类别数固定 5（postprocess_v26.cpp 内 `class_num`）。
