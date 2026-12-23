// Matched, headless capture benchmark. Never save images or predictions.
#include "rkmedia/v4l2_capture.h"
#include "task/yolov26_thread_pool.h"
#include "yolo26/benchmark_stats.h"
#include <opencv2/videoio.hpp>
#include <cmath>
#include <ctime>
#include <iostream>

int main(int argc, char **argv) try {
    if (argc != 5) {
        std::cerr << "usage: camera_compare opencv|native /dev/videoN FRAMES MODEL|-\n";
        return 2;
    }
    const std::string backend = argv[1];
    const int count = std::stoi(argv[3]);
    const bool native = backend == "native";
    const bool infer = std::string(argv[4]) != "-";
    if (count < 1 || (!native && backend != "opencv")) return 2;
    constexpr int capacity = 3;
    struct Slot { cv::Mat pixels; FrameClock::time_point captured; };
    Slot slots[capacity];
    CameraIO io;
    V4L2Capture<> camera(io);
    cv::VideoCapture cap;
    Yolov26ThreadPool pool;
    if (infer && pool.setUp(argv[4], capacity) != NN_SUCCESS) return 3;
    if (native) {
        camera.start(argv[2], 640, 480, 30);
    } else {
        if (!cap.open(argv[2], cv::CAP_V4L2)) throw std::runtime_error("CAP_V4L2 open");
        const auto yuyv = cv::VideoWriter::fourcc('Y','U','Y','V');
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
        cap.set(cv::CAP_PROP_FOURCC, yuyv);
        cap.set(cv::CAP_PROP_FPS, 30);
        cap.set(cv::CAP_PROP_BUFFERSIZE, 4);
        if (cap.get(cv::CAP_PROP_FOURCC) != yuyv || cap.get(cv::CAP_PROP_FRAME_WIDTH) != 640 ||
            cap.get(cv::CAP_PROP_FRAME_HEIGHT) != 480 || std::abs(cap.get(cv::CAP_PROP_FPS) - 30) > .01)
            throw std::runtime_error("CAP_V4L2 did not negotiate 640x480 YUYV at 30 fps");
        std::cout << "OpenCV YUYV 640x480 buffers=" << cap.get(cv::CAP_PROP_BUFFERSIZE) << '\n';
    }
    uint32_t seq = 0;
    auto read = [&](cv::Mat &image) {
        if (!native) {
            if (!cap.read(image)) throw std::runtime_error("VideoCapture read");
            return CaptureStatus::Frame;
        }
        for (int i = 0; i < 5; ++i) {
            auto status = camera.read(&image, seq, 1000);
            if (status != CaptureStatus::Idle) return status;
        }
        throw std::runtime_error("V4L2 timeout");
    };
    cv::Mat warm;
    for (int i = 0; i < 15; ++i) {
        if (read(warm) != CaptureStatus::Frame || warm.size()!=cv::Size(640,480) ||
            warm.type() != CV_8UC3) throw std::runtime_error("invalid capture");
    }
    BenchmarkStats capture, latency;
    int submit=0, done=0, damaged=0, dropped=0, gaps=0;
    auto collect = [&]() {
        while (done < submit) {
            FrameTimes t;
            std::vector<Detection> out;
            auto rc = pool.getTargetResultNonBlock(out, done, &t);
            if (rc == NN_RESULT_NOT_READY) return;
            if (rc != NN_SUCCESS) throw std::runtime_error("inference failed");
            latency.Add(elapsedMs(slots[done % capacity].captured, t.done));
            ++done;
        }
    };
    const auto cpu = std::clock();
    const auto start = FrameClock::now();
    for (int i=0; i<count; ++i) {
        const uint32_t last = seq;
        auto before = FrameClock::now();
        cv::Mat &image = slots[submit % capacity].pixels;
        // A full queue cannot reuse a slot while the NPU worker is reading it.
        const bool full = submit - done == capacity;
        auto status = read(full ? warm : image);
        const auto now = FrameClock::now();
        capture.Add(elapsedMs(before, now));
        if (native && seq != last + 1u) ++gaps;
        if (status != CaptureStatus::Frame) { ++damaged; collect(); continue; }
        if (infer) {
            collect();
            if (submit - done == capacity) { ++dropped; continue; }
            if (full) std::swap(warm, image);
            slots[submit % capacity].captured = now;
            if (pool.submitTask(image, submit) != NN_SUCCESS) return 4;
            ++submit;
        } else ++done;
    }
    const auto captured = FrameClock::now();
    while (done < submit) {
        collect();
        if (done < submit) usleep(300);
    }
    const auto end = FrameClock::now();
    const double cost = (std::clock()-cpu)*1000.0/CLOCKS_PER_SEC/count;
    printf("SENSOR backend=%s pipeline=%d received=%d completed=%d dropped=%d damaged=%d "
           "gaps=%d capture_fps=%.4f output_fps=%.4f read_p95=%.4f worker_p95=%.4f cpu_ms=%.4f\n",
           backend.c_str(), infer, count, done, dropped, damaged, native ? gaps : -1,
           count*1000./elapsedMs(start,captured), done*1000./elapsedMs(start,end),
           capture.Percentile(.95), infer ? latency.Percentile(.95) : -1., cost);
    return done && done + damaged + dropped == count ? 0 : 5;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
