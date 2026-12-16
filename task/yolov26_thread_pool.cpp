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
    stop_ = false;
    for (int i = 0; i < num_threads; ++i) {
        auto model = std::make_unique<Yolov26Custom>();
        if (model->LoadModel(model_path.c_str()) != NN_SUCCESS) {
            NN_LOG_ERROR("Thread %d failed to load model: %s", i, model_path.c_str());
            return NN_LOAD_MODEL_FAIL;  // 🌟 使用你 error.h 中正确的宏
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
        workers_.emplace_back(&Yolov26ThreadPool::workerLoop, this, i);
    }
    return NN_SUCCESS;
}

void Yolov26ThreadPool::submitTask(const cv::Mat &image, int task_id) {
    auto task = std::make_shared<Yolov26Task>();
    task->image = image;
    task->task_id = task_id;
    
    std::lock_guard<std::mutex> res_lock(result_mutex_);
    results_map_[task_id] = task->result_promise.get_future();

    std::unique_lock<std::mutex> lock(queue_mutex_);
    task_queue_.push(task);
    lock.unlock();
    condition_.notify_one();
}

nn_error_e Yolov26ThreadPool::getTargetResultNonBlock(std::vector<Detection> &results, int task_id) {
    std::lock_guard<std::mutex> lock(result_mutex_);
    auto it = results_map_.find(task_id);
    if (it != results_map_.end()) {
        if (it->second.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
            results = it->second.get();
            results_map_.erase(it);
            return NN_SUCCESS;
        }
    }
    return NN_RESULT_NOT_READY; 
}

void Yolov26ThreadPool::workerLoop(int thread_id) {
    while (!stop_) {
        std::shared_ptr<Yolov26Task> task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            condition_.wait(lock, [this] { return stop_ || !task_queue_.empty(); });
            
            if (stop_ && task_queue_.empty()) return;
            
            task = task_queue_.front();
            task_queue_.pop();
        }

        std::vector<Detection> results;
        models_[thread_id]->Run(task->image, results);
        task->result_promise.set_value(results);
    }
}

void Yolov26ThreadPool::stopAll() {
    stop_ = true;
    condition_.notify_all();
    for (auto &worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    workers_.clear();
    models_.clear();
}