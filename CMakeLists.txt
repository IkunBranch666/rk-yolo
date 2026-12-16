cmake_minimum_required(VERSION 3.16 FATAL_ERROR)
project(yolo26_rk3588 VERSION 1.0.0 LANGUAGES CXX)

# 独立构建 yolo26 工具集（maritime_edge 由 ../edge/CMakeLists.txt 构建，
# 本文件用于单独构建/调试 yolo26_video / yolo26_metrics / yolo26_compare /
# yolo26_benchmark 四个工具）。
#
# 板端依赖：OpenCV、librga（系统已装）；RKNN 头与 librknnrt.so 使用本目录
# 自带的 librknn_api/（aarch64），无需额外 SDK：
#   cmake -S . -B build && cmake --build build -j"$(nproc)"
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

set(RKNN_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/librknn_api"
    CACHE PATH "RKNN Runtime SDK root（默认用本目录自带的 librknn_api）")
find_path(RKNN_INCLUDE_DIR NAMES rknn_api.h
    HINTS "${RKNN_API_DIR}" PATH_SUFFIXES include)
find_library(RKNN_RUNTIME_LIBRARY NAMES rknnrt
    HINTS "${RKNN_API_DIR}" PATH_SUFFIXES lib lib64 aarch64)
if(NOT RKNN_INCLUDE_DIR OR NOT RKNN_RUNTIME_LIBRARY)
    message(FATAL_ERROR "RKNN Runtime not found under ${RKNN_API_DIR}")
endif()

set(YOLO26_CORE_SOURCES
    engine/rknn_engine.cpp
    process/preprocess_v26.cpp
    process/postprocess_v26.cpp
    task/yolov26_custom.cpp
    task/yolov26_thread_pool.cpp
    yolo26/benchmark_stats.cpp)

add_executable(yolo26_video
    yolo26/yolo26_video.cpp
    draw/cv_draw.cpp
    ${YOLO26_CORE_SOURCES})
add_executable(yolo26_metrics
    yolo26/yolo26_metrics.cpp
    draw/cv_draw.cpp
    ${YOLO26_CORE_SOURCES})
add_executable(yolo26_compare
    yolo26/yolo26_compare.cpp
    draw/cv_draw.cpp
    ${YOLO26_CORE_SOURCES})
add_executable(yolo26_benchmark
    yolo26/yolo26_benchmark.cpp
    ${YOLO26_CORE_SOURCES})

# 4 头（P2）与动态路由 3 头变体：需要时替换 postprocess/task 源文件即可，
# 见本目录 README.md「检测头变体」一节。
foreach(target yolo26_video yolo26_metrics yolo26_compare yolo26_benchmark)
    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${RKNN_INCLUDE_DIR}"
        ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE
        ${OpenCV_LIBS}
        "${RKNN_RUNTIME_LIBRARY}"
        Threads::Threads)
    target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Wpedantic)
endforeach()
