#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "draw/cv_draw.h"
#include "task/yolov26_custom.h"
#include "task/yolov26_thread_pool.h"
#include "utils/logging.h"

namespace {

bool FileExists(const std::string &path) {
    struct stat info {};
    return stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

bool IsDirectory(const std::string &path) {
    struct stat info {};
    return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool IsImageFile(const std::string &path) {
    std::string lower = ToLower(path);
    return lower.size() >= 4 &&
           (lower.rfind(".jpg") == lower.size() - 4 ||
            lower.rfind(".png") == lower.size() - 4 ||
            lower.rfind(".bmp") == lower.size() - 4 ||
            lower.rfind(".jpeg") == lower.size() - 5);
}

int GetEnvInt(const char *name, int default_value) {
    const char *value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return default_value;
    return std::atoi(value);
}

std::string BaseName(const std::string &path) {
    size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string BaseNameNoExt(const std::string &path) {
    std::string name = BaseName(path);
    size_t dot = name.find_last_of('.');
    return dot == std::string::npos ? name : name.substr(0, dot);
}

void MakeDirs(const std::string &path) {
    if (path.empty() || path == "-") return;
    std::string current;
    for (char c : path) {
        current.push_back(c);
        if (c == '/' || c == '\\') {
            if (current.size() > 1) mkdir(current.c_str(), 0755);
        }
    }
    mkdir(path.c_str(), 0755);
}

std::vector<std::string> ListImages(const std::string &dir_path) {
    std::vector<std::string> images;
    DIR *dir = opendir(dir_path.c_str());
    if (!dir) return images;

    dirent *entry = nullptr;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (name == "." || name == "..") continue;
        std::string full_path = dir_path + "/" + name;
        if (FileExists(full_path) && IsImageFile(full_path)) {
            images.push_back(full_path);
        }
    }
    closedir(dir);
    std::sort(images.begin(), images.end());
    return images;
}

void LimitImagesEvenly(std::vector<std::string> &image_paths, int max_images) {
    if (max_images <= 0 || image_paths.size() <= static_cast<size_t>(max_images)) return;

    std::vector<std::string> selected;
    selected.reserve(max_images);
    const size_t last_index = image_paths.size() - 1;
    for (int i = 0; i < max_images; ++i) {
        size_t index = max_images == 1
            ? 0
            : static_cast<size_t>((static_cast<double>(i) * last_index) / (max_images - 1) + 0.5);
        selected.push_back(image_paths[index]);
    }
    image_paths.swap(selected);
}

std::vector<std::string> CollectImages(const std::string &image_source, int max_images) {
    std::vector<std::string> image_paths;
    if (IsDirectory(image_source)) {
        image_paths = ListImages(image_source);
    } else if (FileExists(image_source) && IsImageFile(image_source)) {
        image_paths.push_back(image_source);
    }

    size_t original_count = image_paths.size();
    LimitImagesEvenly(image_paths, max_images);
    if (!image_paths.empty() && image_paths.size() != original_count) {
        NN_LOG_INFO("Image subset: %zu/%zu images, evenly sampled", image_paths.size(), original_count);
    }
    return image_paths;
}

void PrintUsage(const char *program) {
    NN_LOG_INFO("Usage:");
    NN_LOG_INFO("  %s [model.rknn] [image_dir_or_image] [mode] [threads] [output_root] [max_images]", program);
    NN_LOG_INFO("Modes:");
    NN_LOG_INFO("  speed     Run inference only and report FPS. No drawing or image saving.");
    NN_LOG_INFO("  accuracy  Run inference, draw detections, and save every image to output_root/{modelName}/.");
    NN_LOG_INFO("Examples:");
    NN_LOG_INFO("  %s ./weights/yolo26s.rknn ./images speed 1", program);
    NN_LOG_INFO("  %s ./weights/yolo26s.rknn ./images accuracy 1 ./output", program);
    NN_LOG_INFO("Environment variables:");
    NN_LOG_INFO("  YOLO_MAX_IMAGES=0 means all images. YOLO_LOG_EVERY=50 controls progress interval.");
}

int RunSpeedSingle(const std::string &model_file,
                   const std::vector<std::string> &image_paths,
                   int log_every) {
    Yolov26Custom model;
    if (model.LoadModel(model_file.c_str()) != NN_SUCCESS) {
        NN_LOG_ERROR("Failed to load model: %s", model_file.c_str());
        return -1;
    }

    double total_infer_ms = 0.0;
    size_t processed = 0;
    size_t total_objects = 0;

    for (size_t i = 0; i < image_paths.size(); ++i) {
        cv::Mat image = cv::imread(image_paths[i]);
        if (image.empty()) {
            NN_LOG_WARNING("Failed to read image: %s", image_paths[i].c_str());
            continue;
        }

        std::vector<Detection> objects;
        auto start = std::chrono::high_resolution_clock::now();
        if (model.Run(image, objects) != NN_SUCCESS) return -1;
        auto end = std::chrono::high_resolution_clock::now();

        double infer_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
        total_infer_ms += infer_ms;
        total_objects += objects.size();
        processed++;

        if (processed % static_cast<size_t>(log_every) == 0 || i + 1 == image_paths.size()) {
            double avg_ms = total_infer_ms / static_cast<double>(processed);
            double avg_boxes = static_cast<double>(total_objects) / static_cast<double>(processed);
            NN_LOG_INFO("[speed] %zu/%zu images, boxes %zu, avg boxes %.2f/img, avg latency %.3f ms, model FPS %.2f",
                        processed, image_paths.size(), total_objects, avg_boxes, avg_ms, 1000.0 / avg_ms);
        }
    }

    if (processed == 0) {
        NN_LOG_ERROR("No valid image was processed.");
        return -1;
    }

    double avg_ms = total_infer_ms / static_cast<double>(processed);
    NN_LOG_INFO("Speed mode complete.");
    NN_LOG_INFO("Images: %zu, detections: %zu", processed, total_objects);
    NN_LOG_INFO("Average model latency: %.3f ms/image", avg_ms);
    NN_LOG_INFO("Average model FPS: %.2f", 1000.0 / avg_ms);
    return 0;
}

int RunSpeedThreadPool(const std::string &model_file,
                       const std::vector<std::string> &image_paths,
                       int num_threads,
                       int log_every) {
    Yolov26ThreadPool pool;
    if (pool.setUp(model_file, num_threads) != NN_SUCCESS) {
        NN_LOG_ERROR("Thread pool setup failed!");
        return -1;
    }

    size_t next_image = 0;
    int submitted = 0;
    int completed = 0;
    size_t total_objects = 0;
    const int max_inflight = num_threads + 2;
    auto start_all = std::chrono::high_resolution_clock::now();

    while (next_image < image_paths.size() || completed < submitted) {
        while (next_image < image_paths.size() && submitted - completed < max_inflight) {
            std::string image_path = image_paths[next_image++];
            cv::Mat image = cv::imread(image_path);
            if (image.empty()) {
                NN_LOG_WARNING("Failed to read image: %s", image_path.c_str());
                continue;
            }
            pool.submitTask(image, submitted++);
        }

        std::vector<Detection> objects;
        const auto status = completed < submitted ? pool.getTargetResultNonBlock(objects, completed)
                                                  : NN_RESULT_NOT_READY;
        if (status != NN_SUCCESS && status != NN_RESULT_NOT_READY) return -1;
        if (status == NN_SUCCESS) {
            total_objects += objects.size();
            completed++;

            if (completed % log_every == 0 || (next_image == image_paths.size() && completed == submitted)) {
                auto now = std::chrono::high_resolution_clock::now();
                double elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(now - start_all).count() / 1000.0;
                double avg_ms = elapsed_ms / static_cast<double>(completed);
                double avg_boxes = static_cast<double>(total_objects) / static_cast<double>(completed);
                NN_LOG_INFO("[speed] %d/%zu images, boxes %zu, avg boxes %.2f/img, throughput FPS %.2f, avg pipeline %.3f ms/image",
                            completed, image_paths.size(), total_objects, avg_boxes, 1000.0 / avg_ms, avg_ms);
            }
        } else {
            usleep(1000);
        }
    }

    if (completed == 0) {
        NN_LOG_ERROR("No valid image was processed.");
        return -1;
    }

    auto end_all = std::chrono::high_resolution_clock::now();
    double total_wall_ms = std::chrono::duration_cast<std::chrono::microseconds>(end_all - start_all).count() / 1000.0;
    double avg_ms = total_wall_ms / static_cast<double>(completed);
    NN_LOG_INFO("Speed mode complete.");
    NN_LOG_INFO("Images: %d, detections: %zu, threads: %d", completed, total_objects, num_threads);
    NN_LOG_INFO("Average pipeline time: %.3f ms/image", avg_ms);
    NN_LOG_INFO("Throughput FPS: %.2f", 1000.0 / avg_ms);
    return 0;
}

int RunAccuracyMode(const std::string &model_file,
                    const std::vector<std::string> &image_paths,
                    const std::string &output_root,
                    int log_every) {
    Yolov26Custom model;
    if (model.LoadModel(model_file.c_str()) != NN_SUCCESS) {
        NN_LOG_ERROR("Failed to load model: %s", model_file.c_str());
        return -1;
    }

    std::string model_name = BaseNameNoExt(model_file);
    std::string output_dir = output_root + "/" + model_name;
    MakeDirs(output_dir);
    NN_LOG_INFO("Accuracy output dir: %s", output_dir.c_str());

    double infer_ms_sum = 0.0;
    double wall_ms_sum = 0.0;
    size_t processed = 0;
    size_t saved = 0;
    size_t total_objects = 0;

    for (size_t i = 0; i < image_paths.size(); ++i) {
        auto wall_start = std::chrono::high_resolution_clock::now();
        cv::Mat image = cv::imread(image_paths[i]);
        if (image.empty()) {
            NN_LOG_WARNING("Failed to read image: %s", image_paths[i].c_str());
            continue;
        }

        std::vector<Detection> objects;
        auto infer_start = std::chrono::high_resolution_clock::now();
        if (model.Run(image, objects) != NN_SUCCESS) return -1;
        auto infer_end = std::chrono::high_resolution_clock::now();

        cv::Mat draw_image = image.clone();
        DrawDetections(draw_image, objects);

        std::string save_path = output_dir + "/" + BaseName(image_paths[i]);
        bool ok = cv::imwrite(save_path, draw_image);
        if (!ok) {
            NN_LOG_WARNING("Failed to save image: %s", save_path.c_str());
        } else {
            saved++;
        }

        auto wall_end = std::chrono::high_resolution_clock::now();
        double infer_ms = std::chrono::duration_cast<std::chrono::microseconds>(infer_end - infer_start).count() / 1000.0;
        double wall_ms = std::chrono::duration_cast<std::chrono::microseconds>(wall_end - wall_start).count() / 1000.0;
        infer_ms_sum += infer_ms;
        wall_ms_sum += wall_ms;
        total_objects += objects.size();
        processed++;

        if (processed % static_cast<size_t>(log_every) == 0 || i + 1 == image_paths.size()) {
            double avg_infer = infer_ms_sum / static_cast<double>(processed);
            double avg_wall = wall_ms_sum / static_cast<double>(processed);
            double avg_boxes = static_cast<double>(total_objects) / static_cast<double>(processed);
            NN_LOG_INFO("[accuracy] %zu/%zu images, saved %zu, drawn boxes %zu, avg boxes %.2f/img, avg infer %.3f ms, infer FPS %.2f, end-to-end FPS %.2f",
                        processed, image_paths.size(), saved, total_objects, avg_boxes, avg_infer, 1000.0 / avg_infer, 1000.0 / avg_wall);
        }
    }

    if (processed == 0) {
        NN_LOG_ERROR("No valid image was processed.");
        return -1;
    }

    double avg_infer = infer_ms_sum / static_cast<double>(processed);
    double avg_wall = wall_ms_sum / static_cast<double>(processed);
    NN_LOG_INFO("Accuracy mode complete.");
    NN_LOG_INFO("Images: %zu, saved: %zu, drawn boxes: %zu", processed, saved, total_objects);
    NN_LOG_INFO("Average inference latency: %.3f ms/image", avg_infer);
    NN_LOG_INFO("Inference FPS: %.2f", 1000.0 / avg_infer);
    NN_LOG_INFO("End-to-end FPS with read/draw/save: %.2f", 1000.0 / avg_wall);
    NN_LOG_INFO("Saved images: %s", output_dir.c_str());
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::string model_file = argc > 1 ? argv[1] : "./weights/yolo26.rknn";
    std::string image_source = argc > 2 ? argv[2] : "./images";
    std::string mode = argc > 3 ? ToLower(argv[3]) : "speed";
    int num_threads = argc > 4 ? std::max(1, std::atoi(argv[4])) : 1;
    std::string output_root = argc > 5 ? argv[5] : "./output";
    int max_images = argc > 6 ? std::atoi(argv[6]) : GetEnvInt("YOLO_MAX_IMAGES", 0);
    int log_every = std::max(1, GetEnvInt("YOLO_LOG_EVERY", 50));
    if (max_images < 0) max_images = 0;

    PrintUsage(argv[0]);
    NN_LOG_INFO("Model: %s", model_file.c_str());
    NN_LOG_INFO("Image source: %s", image_source.c_str());
    NN_LOG_INFO("Mode: %s", mode.c_str());
    NN_LOG_INFO("Threads: %d", num_threads);
    NN_LOG_INFO("Max images: %d (0 means all)", max_images);

    std::vector<std::string> image_paths = CollectImages(image_source, max_images);
    if (image_paths.empty()) {
        NN_LOG_ERROR("No images found: %s", image_source.c_str());
        return -1;
    }
    NN_LOG_INFO("Images found: %zu", image_paths.size());

    if (mode == "speed" || mode == "fps") {
        if (num_threads <= 1) {
            return RunSpeedSingle(model_file, image_paths, log_every);
        }
        return RunSpeedThreadPool(model_file, image_paths, num_threads, log_every);
    }

    if (mode == "accuracy" || mode == "acc" || mode == "save") {
        if (num_threads > 1) {
            NN_LOG_WARNING("Accuracy mode uses single-model inference to keep image saving deterministic. threads=%d is ignored.", num_threads);
        }
        return RunAccuracyMode(model_file, image_paths, output_root, log_every);
    }

    NN_LOG_ERROR("Unknown mode: %s. Use speed or accuracy.", mode.c_str());
    return -1;
}
