#pragma once
#include <chrono>
#include <memory>
#include <opencv2/core.hpp>

// Either an immutable BGR image or a linear NV12 MPP buffer. fd is borrowed:
// the retained MppFrame, not the integer fd, keeps the decoder slot busy.
struct VideoFrame {
    cv::Mat bgr;
    // Compact NV12 in host RAM, for matched software/MPP copy controls.
    cv::Mat nv12;
    std::shared_ptr<void> owner;
    int fd = -1;
    int width = 0, height = 0, hstride = 0, vstride = 0;
    cv::Size size() const { return fd < 0 && nv12.empty() ? bgr.size() : cv::Size(width, height); }
};

struct InputBuffer {
    int fd = -1;
    int stride = 0;
    void *mapped = nullptr;
};

using FrameClock = std::chrono::steady_clock;
inline double elapsedMs(FrameClock::time_point a, FrameClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
struct FrameTimes {
    double queue = 0, pre = 0, inference = 0, post = 0;
    FrameClock::time_point done;
};
