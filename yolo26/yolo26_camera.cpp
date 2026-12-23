#include "rkmedia/v4l2_capture.h"
#include "task/yolov26_thread_pool.h"
#include <iostream>

int main(int argc, char **argv) try {
    if (argc != 4) {
        std::cerr << "usage: yolo26_camera MODEL /dev/videoN FRAME_COUNT\n";
        return 2;
    }
    int limit = std::stoi(argv[3]);
    if (limit < 1) return 2;
    CameraIO io;
    V4L2Capture<> camera(io);
    constexpr int capacity = 3;
    cv::Mat slots[capacity];
    Yolov26ThreadPool pool;
    if (pool.setUp(argv[1], capacity) != NN_SUCCESS) return 3;
    camera.start(argv[2], 640, 480);
    int received = 0, submitted = 0, done = 0, full = 0, damaged = 0, discontinuities = 0;
    uint32_t previous = 0;
    size_t detections = 0;
    auto last = FrameClock::now();
    while (received < limit || done < submitted) {
        if (done < submitted) {
            std::vector<Detection> out;
            auto status = pool.getTargetResultNonBlock(out, done);
            if (status == NN_SUCCESS) {
                ++done;
                detections += out.size();
            } else if (status != NN_RESULT_NOT_READY) return 4;
            else if (received == limit) usleep(500);
        }
        if (received == limit) continue;
        uint32_t seq = 0;
        bool room = submitted - done < capacity;
        auto result = camera.read(room ? &slots[submitted % capacity] : nullptr, seq);
        if (result == CaptureStatus::Idle) {
            if (FrameClock::now() - last > std::chrono::seconds(5))
                throw std::runtime_error("camera stalled");
            continue;
        }
        last = FrameClock::now();
        if (received && seq != previous + 1u) ++discontinuities;
        previous = seq;
        ++received;
        if (result == CaptureStatus::Damaged) ++damaged;
        else if (result == CaptureStatus::Full) ++full;
        else {
            if (pool.submitTask(slots[submitted % capacity], submitted) != NN_SUCCESS) return 4;
            ++submitted;
        }
    }
    printf("CAMERA received=%d completed=%d drop_new=%d damaged=%d sequence_gaps=%d boxes=%zu\n",
           received, done, full, damaged, discontinuities, detections);
    return done && done + full + damaged == received ? 0 : 5;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
