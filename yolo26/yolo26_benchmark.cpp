#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include "task/yolov26_custom.h"
#include "task/yolov26_thread_pool.h"
#include "yolo26/benchmark_stats.h"

namespace {

using SteadyClock = std::chrono::steady_clock;

double ElapsedMs(SteadyClock::time_point started, SteadyClock::time_point finished)
{
    return std::chrono::duration_cast<std::chrono::microseconds>(finished - started).count() / 1000.0;
}

std::string JsonEscape(const std::string& value)
{
    std::ostringstream output;
    for (const unsigned char character : value) {
        switch (character) {
            case '"': output << "\\\""; break;
            case '\\': output << "\\\\"; break;
            case '\b': output << "\\b"; break;
            case '\f': output << "\\f"; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (character < 0x20) {
                    output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                           << static_cast<int>(character) << std::dec << std::setfill(' ');
                } else {
                    output << static_cast<char>(character);
                }
                break;
        }
    }
    return output.str();
}

struct Options {
    std::string model;
    std::string source;
    std::string mode = "npu";
    std::string json = "benchmark.json";
    int instances = 1;
    int warmup = 20;
    int iterations = 200;
    float conf = 0.25f;   // 与 edge 生产默认一致（低阈值会让后处理 NMS 吃掉 CPU）
    float nms = 0.45f;
    int max_det = 300;
    bool help = false;
};

bool IsRegular(const std::string& path)
{
    struct stat value {};
    return stat(path.c_str(), &value) == 0 && S_ISREG(value.st_mode);
}

bool IsDirectory(const std::string& path)
{
    struct stat value {};
    return stat(path.c_str(), &value) == 0 && S_ISDIR(value.st_mode);
}

bool IsImage(const std::string& path)
{
    const std::size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = path.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

void ListImagesRecursive(const std::string& root, std::vector<std::string>& output)
{
    DIR* directory = opendir(root.c_str());
    if (!directory) return;
    dirent* entry = nullptr;
    while ((entry = readdir(directory)) != nullptr) {
        const std::string name = entry->d_name;
        if (name == "." || name == "..") continue;
        const std::string path = root + "/" + name;
        if (IsDirectory(path)) ListImagesRecursive(path, output);
        else if (IsRegular(path) && IsImage(path)) output.push_back(path);
    }
    closedir(directory);
}

void PrintUsage(const char* program)
{
    std::cout << "Usage: " << program << " --model PATH --source PATH --mode npu|images|video [options]\n"
              << "  --instances 1..8    RKNN contexts, default 1（>3 时从核0轮转复用）\n"
              << "  --warmup N           excluded warmup frames, default 20\n"
              << "  --iterations N       measured frames, default 200\n"
              << "  --conf FLOAT --nms FLOAT --max-det N   (default 0.25/0.45/300)\n"
              << "  --json PATH          evidence JSON output\n"
              << "  YOLO_NPU_POLICY=per-core|auto|three-core 核策略（默认 per-core 逐核绑定）\n"
              << "Timing: legacy YOLO26 API reports whole model.Run and submission-to-result latency;\n"
              << "        pure NPU stage timing is unavailable.\n";
}

Options Parse(int argc, char** argv)
{
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        auto value = [&]() -> std::string {
            if (++index >= argc) throw std::runtime_error(argument + " requires a value");
            return argv[index];
        };
        if (argument == "--help" || argument == "-h") options.help = true;
        else if (argument == "--model") options.model = value();
        else if (argument == "--source") options.source = value();
        else if (argument == "--mode") options.mode = value();
        else if (argument == "--instances") options.instances = std::stoi(value());
        else if (argument == "--warmup") options.warmup = std::stoi(value());
        else if (argument == "--iterations") options.iterations = std::stoi(value());
        else if (argument == "--conf") options.conf = std::stof(value());
        else if (argument == "--nms") options.nms = std::stof(value());
        else if (argument == "--max-det") options.max_det = std::stoi(value());
        else if (argument == "--json") options.json = value();
        else throw std::runtime_error("unknown argument: " + argument);
    }
    if (options.help) return options;
    if (options.model.empty() || options.source.empty()) throw std::runtime_error("--model and --source are required");
    if (options.mode != "npu" && options.mode != "images" && options.mode != "video") throw std::runtime_error("invalid --mode");
    if (options.instances < 1 || options.instances > 8 || options.warmup < 0 || options.iterations < 1) throw std::runtime_error("invalid instances/warmup/iterations");
    return options;
}

std::string StatsJson(const BenchmarkStats& stats)
{
    std::ostringstream output;
    output << std::fixed << std::setprecision(4)
           << "{\"count\":" << stats.Count() << ",\"mean_ms\":" << stats.Mean()
           << ",\"p50_ms\":" << stats.Percentile(0.50) << ",\"p95_ms\":" << stats.Percentile(0.95)
           << ",\"p99_ms\":" << stats.Percentile(0.99) << ",\"min_ms\":" << stats.Minimum()
           << ",\"max_ms\":" << stats.Maximum() << "}";
    return output.str();
}

int RunSingle(const Options& options, const std::vector<cv::Mat>& frames,
              BenchmarkStats& model_run, BenchmarkStats& end_to_end, double& wall_ms)
{
    Yolov26Custom model;
    if (model.LoadModel(options.model.c_str()) != NN_SUCCESS) return 3;
    std::vector<Detection> objects;
    for (int index = 0; index < options.warmup; ++index) {
        const cv::Mat& frame = frames[static_cast<std::size_t>(index) % frames.size()];
        if (model.Run(frame, objects) != NN_SUCCESS) return 4;
    }
    const SteadyClock::time_point wall_start = SteadyClock::now();
    for (int index = 0; index < options.iterations; ++index) {
        const cv::Mat& frame = frames[static_cast<std::size_t>(index) % frames.size()];
        const SteadyClock::time_point started = SteadyClock::now();
        if (model.Run(frame, objects) != NN_SUCCESS) return 4;
        const double elapsed_ms = ElapsedMs(started, SteadyClock::now());
        model_run.Add(elapsed_ms);
        end_to_end.Add(elapsed_ms);
    }
    wall_ms = ElapsedMs(wall_start, SteadyClock::now());
    return 0;
}

int RunPool(const Options& options, const std::vector<cv::Mat>& frames,
            BenchmarkStats& end_to_end, double& wall_ms)
{
    Yolov26ThreadPool pool;
    if (pool.setUp(options.model, options.instances) != NN_SUCCESS) return 3;
    int task = 0;
    for (; task < options.warmup; ++task) pool.submitTask(frames[static_cast<std::size_t>(task) % frames.size()], task);
    for (int completed = 0; completed < options.warmup;) {
        std::vector<Detection> objects;
        const nn_error_e status = pool.getTargetResultNonBlock(objects, completed);
        if (status == NN_SUCCESS) ++completed;
        else if (status == NN_RESULT_NOT_READY) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        else return 4;
    }
    const int first = task;
    const SteadyClock::time_point wall_start = SteadyClock::now();
    std::map<int, SteadyClock::time_point> submitted_at;
    for (int submitted = 0, completed = 0; completed < options.iterations;) {
        while (submitted < options.iterations && submitted - completed < options.instances * 2) {
            const int task_id = first + submitted;
            submitted_at[task_id] = SteadyClock::now();
            pool.submitTask(frames[static_cast<std::size_t>(submitted) % frames.size()], task_id);
            ++submitted;
        }
        std::vector<Detection> objects;
        const int task_id = first + completed;
        const nn_error_e status = pool.getTargetResultNonBlock(objects, first + completed);
        if (status == NN_SUCCESS) {
            const auto submitted = submitted_at.find(task_id);
            if (submitted == submitted_at.end()) return 4;
            end_to_end.Add(ElapsedMs(submitted->second, SteadyClock::now()));
            submitted_at.erase(submitted);
            ++completed;
        } else if (status == NN_RESULT_NOT_READY) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else return 4;
    }
    wall_ms = ElapsedMs(wall_start, SteadyClock::now());
    return 0;
}

std::vector<cv::Mat> LoadFrames(const Options& options)
{
    std::vector<cv::Mat> frames;
    if (options.mode == "npu") {
        cv::Mat image = cv::imread(options.source);
        if (!image.empty()) frames.push_back(image);
    } else if (options.mode == "images") {
        std::vector<std::string> paths;
        ListImagesRecursive(options.source, paths);
        std::sort(paths.begin(), paths.end());
        if (paths.size() > static_cast<std::size_t>(options.iterations)) paths.resize(static_cast<std::size_t>(options.iterations));
        for (const std::string& path : paths) { cv::Mat image = cv::imread(path); if (!image.empty()) frames.push_back(image); }
    } else {
        cv::VideoCapture capture(options.source);
        cv::Mat frame;
        const int wanted = std::max(options.warmup + options.iterations, 1);
        while (static_cast<int>(frames.size()) < wanted && capture.read(frame)) frames.push_back(frame.clone());
    }
    return frames;
}

}  // namespace

int main(int argc, char** argv)
{
    Options options;
    try { options = Parse(argc, argv); }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; PrintUsage(argv[0]); return 2; }
    if (options.help) { PrintUsage(argv[0]); return 0; }
    setenv("YOLO_CONF", std::to_string(options.conf).c_str(), 1);
    setenv("YOLO_NMS", std::to_string(options.nms).c_str(), 1);
    setenv("YOLO_MAX_DET", std::to_string(options.max_det).c_str(), 1);
    const std::vector<cv::Mat> frames = LoadFrames(options);
    if (frames.empty()) { std::cerr << "no decodable input frames\n"; return 2; }
    BenchmarkStats model_run;
    BenchmarkStats end_to_end;
    double wall_ms = 0.0;
    const SteadyClock::time_point started = SteadyClock::now();
    const int result = options.instances == 1
        ? RunSingle(options, frames, model_run, end_to_end, wall_ms)
        : RunPool(options, frames, end_to_end, wall_ms);
    if (result != 0) return result;
    if (wall_ms <= 0.0) wall_ms = ElapsedMs(started, SteadyClock::now());
    const double throughput = options.iterations * 1000.0 / wall_ms;
    std::ofstream output(options.json.c_str(), std::ios::out | std::ios::trunc);
    if (!output) return 5;
    output << std::fixed << std::setprecision(4)
           << "{\"mode\":\"" << JsonEscape(options.mode) << "\",\"model\":\"" << JsonEscape(options.model)
           << "\",\"source\":\"" << JsonEscape(options.source) << "\",\"instances\":" << options.instances
           << ",\"warmup\":" << options.warmup << ",\"iterations\":" << options.iterations
           << ",\"throughput_fps\":" << throughput
           << ",\"npu_inference_available\":false"
           << ",\"inference\":null"
           << ",\"inference_unavailable_reason\":\"legacy_yolo26_api_has_no_stage_timings\""
           << ",\"model_run_available\":" << (options.instances == 1 ? "true" : "false")
           << ",\"model_run\":" << StatsJson(model_run)
           << ",\"end_to_end\":" << StatsJson(end_to_end) << "}\n";
    output.flush();
    if (!output) return 5;
    std::cout << "iterations=" << options.iterations << " instances=" << options.instances
              << " npu_inference_available=0"
              << " model_run_available=" << (options.instances == 1 ? 1 : 0)
              << " model_run_mean_ms=" << model_run.Mean()
              << " model_run_p95_ms=" << model_run.Percentile(0.95)
              << " end_to_end_p95_ms=" << end_to_end.Percentile(0.95)
              << " throughput_fps=" << throughput << '\n';
    return 0;
}
