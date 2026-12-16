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

struct Yolov26Task {
    cv::Mat image;
    int task_id;
    std::promise<std::vector<Detection>> result_promise;
};

class Yolov26ThreadPool {
public:
    Yolov26ThreadPool();
    ~Yolov26ThreadPool();

    nn_error_e setUp(const std::string &model_path, int num_threads = 3);
    void submitTask(const cv::Mat &image, int task_id);
    nn_error_e getTargetResultNonBlock(std::vector<Detection> &results, int task_id);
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
    std::map<int, std::future<std::vector<Detection>>> results_map_;
};

#endif