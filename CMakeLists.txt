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

# For a controlled experiment, build the same executable with only the
# pre-LUT decoder substituted. Production builds use the default.
set(YOLO_POST_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/process/postprocess_v26.cpp"
    CACHE FILEPATH "INT8 postprocessor source file for reference comparisons")
set(YOLO26_CORE_SOURCES
    engine/rknn_engine.cpp
    process/preprocess_v26.cpp
    "${YOLO_POST_SOURCE}"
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

add_executable(yolo26_camera EXCLUDE_FROM_ALL yolo26/yolo26_camera.cpp ${YOLO26_CORE_SOURCES})
add_executable(camera_compare EXCLUDE_FROM_ALL tools/camera_compare.cpp ${YOLO26_CORE_SOURCES})
add_executable(v4l2_test EXCLUDE_FROM_ALL tools/v4l2_test.cpp)
target_include_directories(v4l2_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(v4l2_test PRIVATE ${OpenCV_LIBS})
add_executable(pool_test EXCLUDE_FROM_ALL tools/pool_test.cpp ${YOLO26_CORE_SOURCES})

# 4 头（P2）与动态路由 3 头变体：需要时替换 postprocess/task 源文件即可，
# 见本目录 README.md「检测头变体」一节。
foreach(target yolo26_video yolo26_metrics yolo26_compare yolo26_benchmark pool_test yolo26_camera camera_compare)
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

option(YOLO_RGA "Enable RGA preprocessing and shared RKNN input" ON)
option(YOLO_MPP "Enable optional H.264 MP4 reader (requires RGA)" OFF)
set(RGA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/rga/RK3588")
foreach(target yolo26_video yolo26_metrics yolo26_compare yolo26_benchmark pool_test yolo26_camera camera_compare)
    target_sources(${target} PRIVATE process/rga_input.cpp)
    if(YOLO_RGA)
        target_compile_definitions(${target} PRIVATE YOLO_RGA)
        target_include_directories(${target} SYSTEM PRIVATE "${RGA_ROOT}/include")
        target_link_libraries(${target} PRIVATE "${RGA_ROOT}/lib/aarch64/librga.so")
    endif()
endforeach()
if(YOLO_MPP)
    if(NOT YOLO_RGA)
        message(FATAL_ERROR "YOLO_MPP requires YOLO_RGA")
    endif()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(MPP REQUIRED IMPORTED_TARGET rockchip_mpp)
    pkg_check_modules(AV REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil)
    target_compile_definitions(yolo26_video PRIVATE YOLO_MPP)
    target_sources(yolo26_video PRIVATE rkmedia/mpp_reader.cpp rkmedia/software_reader.cpp)
    target_link_libraries(yolo26_video PRIVATE PkgConfig::MPP PkgConfig::AV)
endif()
