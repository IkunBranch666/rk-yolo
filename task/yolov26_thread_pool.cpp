#include "yolov26_thread_pool.h"
#include "utils/logging.h"

#include <cstdlib>
#include <cstring>

namespace {
// NPU 核策略：auto=不绑核（驱动 AUTO）；three-core=所有 context 三核并用；
// 其他/未设置=每 context 独占一核（1/2/4 轮转）。
const char *NpuPolicy()
{
    const char *policy = getenv("YOLO_NPU_POLICY");
    return policy != nullptr ? policy : "per-core";
}
}  // namespace

Yolov26ThreadPool::Yolov26ThreadPool() : stop_(false) {}

Yolov26ThreadPool::~Yolov26ThreadPool() {
    stopAll();
}

nn_error_e Yolov26ThreadPool::setUp(const std::string &model_path, int num_threads) {
    if (num_threads < 1 || !workers_.empty() || !results_map_.empty()) return NN_ERROR;
    models_.clear();
    stop_ = false;
    for (int i = 0; i < num_threads; ++i) {
        auto model = std::make_unique<Yolov26Custom>();
        if (model->LoadModel(model_path.c_str()) != NN_SUCCESS) {
            NN_LOG_ERROR("Thread %d failed to load model: %s", i, model_path.c_str());
            return NN_LOAD_MODEL_FAIL;
        }
        // NPU 核策略（见文件头 NpuPolicy 注释）：
        //   per-core（默认）：每个 context 独占一个核（1/2/4 轮转）
        //   three-core：所有 context 三核并用（7），适合大模型
        //   auto：不覆盖，保持驱动 AUTO（旧行为，A/B 用）
        const char *policy = NpuPolicy();
        if (strcmp(policy, "auto") != 0) {
            const int core_mask = strcmp(policy, "three-core") == 0
                ? 7 : (1 << (i % 3));
            if (model->SetNpuCoreMask(core_mask) != NN_SUCCESS) {
                NN_LOG_ERROR("Thread %d failed to set NPU core mask %d", i, core_mask);
                return NN_RKNN_RUNTIME_ERROR;
            }
            NN_LOG_INFO("Thread %d loaded, NPU core mask=%d (policy=%s)",
                        i, core_mask, policy);
        } else {
            NN_LOG_INFO("Thread %d loaded, NPU core mask=auto", i);
        }
        models_.push_back(std::move(model));
    }
    // Publish a complete model vector before workers can access it.
    for (int i = 0; i < num_threads; ++i)
        workers_.emplace_back(&Yolov26ThreadPool::workerLoop, this, i);
    return NN_SUCCESS;
}

nn_error_e Yolov26ThreadPool::submitTask(const cv::Mat &image, int task_id) {
    VideoFrame frame;
    frame.bgr = image;
    return submitFrame(frame, task_id);
}

nn_error_e Yolov26ThreadPool::submitFrame(const VideoFrame &frame, int task_id) {
    auto task = std::make_shared<Yolov26Task>();
    task->frame = frame;
    task->task_id = task_id;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_ || workers_.empty()) return NN_STOPED;
        std::lock_guard<std::mutex> res_lock(result_mutex_);
        if (results_map_.count(task_id)) return NN_ERROR;
        results_map_.emplace(task_id, task->result_promise.get_future());
        task->submitted = FrameClock::now();
        task_queue_.push(task);
    }
    condition_.notify_one();
    return NN_SUCCESS;
}

nn_error_e Yolov26ThreadPool::getTargetResultNonBlock(std::vector<Detection> &results,
                                                      int task_id, FrameTimes *times) {
    std::lock_guard<std::mutex> lock(result_mutex_);
    auto it = results_map_.find(task_id);
    if (it == results_map_.end() ||
        it->second.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
        return NN_RESULT_NOT_READY;
    auto result = it->second.get();
    results_map_.erase(it);
    results = std::move(result.objects);
    if (times) *times = result.times;
    return result.status;
}

void Yolov26ThreadPool::workerLoop(int thread_id) {
    for (;;) {
        std::shared_ptr<Yolov26Task> task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            condition_.wait(lock, [this] { return stop_ || !task_queue_.empty(); });
            if (stop_ && task_queue_.empty()) return;
            task = task_queue_.front();
            task_queue_.pop();
        }
        FrameResult result;
        result.times.queue = elapsedMs(task->submitted, FrameClock::now());
        try {
            result.status = models_[thread_id]->RunFrame(task->frame, result.objects, result.times);
        } catch (const std::exception &e) {
            NN_LOG_ERROR("frame %d: %s", task->task_id, e.what());
            result.objects.clear();
            result.status = NN_ERROR;
        }
        task->frame = VideoFrame{}; // release decoder buffer before signalling
        result.times.done = FrameClock::now();
        task->result_promise.set_value(std::move(result));
    }
}

void Yolov26ThreadPool::stopAll() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stop_ = true; // reject new submissions, drain accepted ones
    }
    condition_.notify_all();
    for (auto &worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    workers_.clear();
    models_.clear();
}
