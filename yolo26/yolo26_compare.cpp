#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <dirent.h>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "draw/cv_draw.h"
#include "task/yolov26_custom.h"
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

void LimitImagesRandomly(std::vector<std::string> &image_paths, int max_images, int seed) {
    if (max_images <= 0 || image_paths.size() <= static_cast<size_t>(max_images)) return;

    std::mt19937 rng(static_cast<unsigned int>(seed));
    std::shuffle(image_paths.begin(), image_paths.end(), rng);
    image_paths.resize(static_cast<size_t>(max_images));
    std::sort(image_paths.begin(), image_paths.end());
}

std::vector<std::string> CollectImages(const std::string &image_source, int max_images, int seed) {
    std::vector<std::string> image_paths;
    if (IsDirectory(image_source)) {
        image_paths = ListImages(image_source);
    } else if (FileExists(image_source) && IsImageFile(image_source)) {
        image_paths.push_back(image_source);
    }

    size_t original_count = image_paths.size();
    LimitImagesRandomly(image_paths, max_images, seed);
    if (!image_paths.empty() && image_paths.size() != original_count) {
        NN_LOG_INFO("Image subset: %zu/%zu images, random seed=%d", image_paths.size(), original_count, seed);
    }
    return image_paths;
}

void PrintUsage(const char *program) {
    NN_LOG_INFO("Usage:");
    NN_LOG_INFO("  %s [model.rknn] [image_dir_or_image] [output_dir] [model_name] [max_images] [seed]", program);
    NN_LOG_INFO("Example:");
    NN_LOG_INFO("  %s ./weights/yolo26s_int8.rknn ./images ./output/yolo26s YOLO26s 100 20260513", program);
    NN_LOG_INFO("This tool loads one model, randomly selects a fixed subset, draws detections, and saves images to output_dir.");
    NN_LOG_INFO("Default max_images=100, default seed=20260513.");
    NN_LOG_INFO("Environment variables:");
    NN_LOG_INFO("  YOLO_COMPARE_IMAGES=100 YOLO_COMPARE_SEED=20260513 YOLO_LOG_EVERY=10");
}

int RunSaveResults(const std::string &model_file,
                   const std::string &model_name,
                   const std::string &image_source,
                   const std::string &output_dir,
                   int max_images,
                   int seed,
                   int log_every) {
    std::vector<std::string> image_paths = CollectImages(image_source, max_images, seed);
    if (image_paths.empty()) {
        NN_LOG_ERROR("No images found: %s", image_source.c_str());
        return -1;
    }

    MakeDirs(output_dir);
    NN_LOG_INFO("Loading model: %s -> %s", model_name.c_str(), model_file.c_str());
    Yolov26Custom model;
    if (model.LoadModel(model_file.c_str()) != NN_SUCCESS) {
        NN_LOG_ERROR("Failed to load model: %s", model_file.c_str());
        return -1;
    }

    size_t processed = 0;
    size_t saved = 0;
    size_t total_boxes = 0;

    for (size_t i = 0; i < image_paths.size(); ++i) {
        cv::Mat image = cv::imread(image_paths[i]);
        if (image.empty()) {
            NN_LOG_WARNING("Failed to read image: %s", image_paths[i].c_str());
            continue;
        }

        std::vector<Detection> objects;
        cv::Mat infer_image = image.clone();
        if (model.Run(infer_image, objects) != NN_SUCCESS) return -1;
        total_boxes += objects.size();

        cv::Mat draw_image = image.clone();
        DrawDetections(draw_image, objects);

        std::string save_path = output_dir + "/" + BaseName(image_paths[i]);
        if (cv::imwrite(save_path, draw_image)) {
            saved++;
        } else {
            NN_LOG_WARNING("Failed to save image: %s", save_path.c_str());
        }

        processed++;
        if (processed % static_cast<size_t>(log_every) == 0 || i + 1 == image_paths.size()) {
            double avg_boxes = total_boxes / static_cast<double>(processed);
            NN_LOG_INFO("[compare] %zu/%zu images, saved %zu, boxes %zu, avg boxes %.2f/img",
                        processed, image_paths.size(), saved, total_boxes, avg_boxes);
        }
    }

    if (processed == 0) {
        NN_LOG_ERROR("No valid image was processed.");
        return -1;
    }

    NN_LOG_INFO("Save-results mode complete.");
    NN_LOG_INFO("Model name: %s", model_name.c_str());
    NN_LOG_INFO("Images processed: %zu, saved: %zu", processed, saved);
    NN_LOG_INFO("Output dir: %s", output_dir.c_str());
    NN_LOG_INFO("Average boxes: %.2f/img", total_boxes / static_cast<double>(processed));
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::string model_file = argc > 1 ? argv[1] : "./weights/yolo26s_int8.rknn";
    std::string image_source = argc > 2 ? argv[2] : "./images";
    std::string output_dir = argc > 3 ? argv[3] : "./output/yolo26s";
    std::string model_name = argc > 4 ? argv[4] : BaseNameNoExt(model_file);
    int max_images = argc > 5 ? std::atoi(argv[5]) : GetEnvInt("YOLO_COMPARE_IMAGES", 100);
    int seed = argc > 6 ? std::atoi(argv[6]) : GetEnvInt("YOLO_COMPARE_SEED", 20260513);
    int log_every = std::max(1, GetEnvInt("YOLO_LOG_EVERY", 10));
    if (max_images < 0) max_images = 0;

    PrintUsage(argv[0]);
    NN_LOG_INFO("Model: %s", model_file.c_str());
    NN_LOG_INFO("Model name: %s", model_name.c_str());
    NN_LOG_INFO("Image source: %s", image_source.c_str());
    NN_LOG_INFO("Output dir: %s", output_dir.c_str());
    NN_LOG_INFO("Max images: %d (0 means all)", max_images);
    NN_LOG_INFO("Seed: %d", seed);

    return RunSaveResults(model_file, model_name, image_source, output_dir, max_images, seed, log_every);
}
