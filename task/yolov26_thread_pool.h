#ifndef __YOLOV26_THREAD_POOL_H__
#define __YOLOV26_THREAD_POOL_H__

#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <vector>
#include <future>
#include <map>
#include <memory>
#include "yolov26_custom.h"

struct FrameResult {
    nn_error_e status = NN_ERROR;
    std::vector<Detection> objects;
    FrameTimes times;
};

struct Yolov26Task {
    VideoFrame frame;
    FrameClock::time_point submitted;
    int task_id;
    std::promise<FrameResult> result_promise;
};

class Yolov26ThreadPool {
public:
    Yolov26ThreadPool();
    ~Yolov26ThreadPool();

    nn_error_e setUp(const std::string &model_path, int num_threads = 3);
    // Caller must keep pixels immutable until the result is consumed.
    nn_error_e submitFrame(const VideoFrame &frame, int task_id);
    nn_error_e submitTask(const cv::Mat &image, int task_id);
    nn_error_e getTargetResultNonBlock(std::vector<Detection> &results, int task_id, FrameTimes *times = nullptr);
    void stopAll();

private:
    void workerLoop(int thread_id);

    std::vector<std::unique_ptr<Yolov26Custom>> models_;
    std::vector<std::thread> workers_;
    std::queue<std::shared_ptr<Yolov26Task>> task_queue_;
    
    std::mutex queue_mutex_;
    std::condition_variable condition_;
    std::atomic<bool> stop_;

    std::mutex result_mutex_;
    std::map<int, std::future<FrameResult>> results_map_;
};

#endif