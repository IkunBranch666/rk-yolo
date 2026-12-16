#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <queue>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <unistd.h>
#include <vector>

#include "draw/cv_draw.h"
#include "task/yolov26_custom.h"
#include "task/yolov26_thread_pool.h"
#include "utils/logging.h"

namespace {

bool IsDirectory(const std::string &path) {
    struct stat info {};
    return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

bool FileExists(const std::string &path) {
    struct stat info {};
    return stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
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

bool EnvEnabled(const char *name) {
    const char *value = std::getenv(name);
    if (value == nullptr) return false;
    std::string lower = ToLower(value);
    return lower == "1" || lower == "true" || lower == "yes" || lower == "on";
}

std::string GetEnvString(const char *name, const std::string &default_value) {
    const char *value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return default_value;
    return value;
}

int GetEnvInt(const char *name, int default_value) {
    const char *value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return default_value;
    return std::atoi(value);
}

bool OpenVideoCapture(const std::string &video_file, cv::VideoCapture &cap) {
    std::string backend = ToLower(GetEnvString("YOLO_VIDEO_BACKEND", "ffmpeg"));

    if (backend == "ffmpeg") {
        if (cap.open(video_file, cv::CAP_FFMPEG)) {
            NN_LOG_INFO("Video backend: FFMPEG");
            return true;
        }
        NN_LOG_WARNING("FFMPEG backend failed, falling back to CAP_ANY.");
    } else if (backend == "gstreamer") {
        if (cap.open(video_file, cv::CAP_GSTREAMER)) {
            NN_LOG_INFO("Video backend: GStreamer");
            return true;
        }
        NN_LOG_WARNING("GStreamer backend failed, falling back to CAP_ANY.");
    } else if (backend == "any") {
        if (cap.open(video_file, cv::CAP_ANY)) {
            NN_LOG_INFO("Video backend: CAP_ANY");
            return true;
        }
        return false;
    } else {
        NN_LOG_WARNING("Unknown YOLO_VIDEO_BACKEND=%s, using FFMPEG first.", backend.c_str());
        if (cap.open(video_file, cv::CAP_FFMPEG)) {
            NN_LOG_INFO("Video backend: FFMPEG");
            return true;
        }
    }

    if (cap.open(video_file, cv::CAP_ANY)) {
        NN_LOG_INFO("Video backend: CAP_ANY");
        return true;
    }
    return false;
}

std::string BaseNameNoExt(const std::string &path) {
    size_t slash = path.find_last_of("/\\");
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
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

void SavePredictions(const std::string &pred_dir,
                     const std::string &stem,
                     const std::vector<Detection> &objects,
                     int image_width,
                     int image_height) {
    if (pred_dir.empty() || pred_dir == "-") return;
    MakeDirs(pred_dir);

    std::ofstream file(pred_dir + "/" + stem + ".txt");
    file << std::fixed << std::setprecision(8);

    const cv::Rect image_rect(0, 0, image_width, image_height);
    for (const auto &object : objects) {
        cv::Rect box = object.box & image_rect;
        if (box.width <= 0 || box.height <= 0) continue;

        float x_center = (box.x + box.width * 0.5f) / static_cast<float>(image_width);
        float y_center = (box.y + box.height * 0.5f) / static_cast<float>(image_height);
        float width = box.width / static_cast<float>(image_width);
        float height = box.height / static_cast<float>(image_height);

        file << object.class_id << " "
             << object.confidence << " "
             << x_center << " "
             << y_center << " "
             << width << " "
             << height << "\n";
    }
}

struct ImageEvalMeta {
    std::string stem;
    int width;
    int height;
};

struct PredictionRecord {
    std::string stem;
    int width;
    int height;
    std::vector<Detection> objects;
};

double SavePredictionRecords(const std::string &pred_dir,
                             const std::vector<PredictionRecord> &records) {
    if (pred_dir.empty() || pred_dir == "-" || records.empty()) return 0.0;

    auto start = std::chrono::high_resolution_clock::now();
    for (const auto &record : records) {
        SavePredictions(pred_dir, record.stem, record.objects, record.width, record.height);
    }
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
}

std::string JsonEscape(const std::string &value) {
    std::string escaped;
    for (char character : value) {
        if (character == '\\' || character == '"') escaped.push_back('\\');
        if (character == '\n') escaped += "\\n";
        else if (character != '\r') escaped.push_back(character);
    }
    return escaped;
}

void WritePredictionManifest(const std::string &pred_dir,
                             const std::string &backend,
                             const std::string &model_file,
                             const std::vector<std::string> &image_paths,
                             size_t processed,
                             const std::vector<std::string> &failed_stems) {
    if (pred_dir.empty() || pred_dir == "-") return;
    std::ofstream file(pred_dir + "/prediction_manifest.json");
    if (!file) {
        NN_LOG_WARNING("Failed to write prediction manifest: %s", pred_dir.c_str());
        return;
    }
    file << "{\n"
         << "  \"backend\": \"" << JsonEscape(backend) << "\",\n"
         << "  \"model\": \"" << JsonEscape(model_file) << "\",\n"
         << "  \"requested_image_count\": " << image_paths.size() << ",\n"
         << "  \"image_count\": " << processed << ",\n"
         << "  \"failed_count\": " << failed_stems.size() << ",\n"
         << "  \"failed_images\": [";
    for (size_t index = 0; index < failed_stems.size(); ++index) {
        if (index) file << ", ";
        file << "\"" << JsonEscape(failed_stems[index]) << "\"";
    }
    file << "],\n"
         << "  \"sample_set_sha256\": \"computed_by_common_evaluator\",\n"
         << "  \"class_names\": [\"swimmer\", \"boat\", \"jetski\", \"life_saving_appliances\", \"buoy\"],\n"
         << "  \"thresholds\": {\"conf\": " << GetEnvString("YOLO_CONF", "0.001")
         << ", \"nms\": " << GetEnvString("YOLO_NMS", "0.70")
         << ", \"max_det\": " << GetEnvString("YOLO_MAX_DET", "300") << "},\n"
         << "  \"image_stems\": [";
    for (size_t index = 0; index < image_paths.size(); ++index) {
        if (index) file << ", ";
        file << "\"" << JsonEscape(BaseNameNoExt(image_paths[index])) << "\"";
    }
    file << "]\n}\n";
}

void PrintUsage(const char *program) {
    NN_LOG_INFO("Usage:");
    NN_LOG_INFO("  %s [model.rknn] [video_or_image_dir_or_image] [threads] [pred_txt_dir] [record_video] [max_images] [backend]", program);
    NN_LOG_INFO("Examples:");
    NN_LOG_INFO("  %s ./weights/maritime_int8.rknn ./demo.mp4 3 - 0", program);
    NN_LOG_INFO("  %s ./weights/maritime_int8.rknn ./images/val 3 ./preds/rknn_int8 0 0 rknn_int8", program);
    NN_LOG_INFO("Environment variables:");
    NN_LOG_INFO("  YOLO_CONF=0.001 YOLO_NMS=0.70 YOLO_MAX_DET=300 YOLO_MAX_IMAGES=0");
    NN_LOG_INFO("  YOLO_VIDEO_BACKEND=ffmpeg avoids RK RGA video conversion issues.");
    NN_LOG_INFO("  YOLO_DISPLAY=1 enables OpenCV windows; default is headless/no display.");
}

int RunImageEvaluation(const std::string &model_file,
                       const std::string &source,
                       int num_threads,
                       const std::string &pred_dir,
                       int max_images,
                       const std::string &backend) {
    std::vector<std::string> image_paths;
    if (IsDirectory(source)) {
        image_paths = ListImages(source);
    } else if (FileExists(source) && IsImageFile(source)) {
        image_paths.push_back(source);
    }

    if (image_paths.empty()) {
        NN_LOG_ERROR("No images found: %s", source.c_str());
        return -1;
    }

    size_t original_count = image_paths.size();
    LimitImagesEvenly(image_paths, max_images);
    if (image_paths.size() != original_count) {
        NN_LOG_INFO("Image evaluation subset: %zu/%zu images, evenly sampled", image_paths.size(), original_count);
    } else {
        NN_LOG_INFO("Image evaluation images: %zu", image_paths.size());
    }

    MakeDirs(pred_dir);
    size_t total_objects = 0;
    std::vector<std::string> failed_stems;
    num_threads = std::max(1, num_threads);
    NN_LOG_INFO("Image evaluation threads: %d", num_threads);
    std::vector<PredictionRecord> prediction_records;
    if (!pred_dir.empty() && pred_dir != "-") {
        prediction_records.reserve(image_paths.size());
        NN_LOG_INFO("Prediction txt will be written after timing, not during FPS measurement.");
    }

    if (num_threads == 1) {
        Yolov26Custom model;
        if (model.LoadModel(model_file.c_str()) != NN_SUCCESS) {
            NN_LOG_ERROR("Failed to load model: %s", model_file.c_str());
            return -1;
        }

        double total_ms = 0.0;
        size_t processed = 0;
        for (size_t i = 0; i < image_paths.size(); ++i) {
            cv::Mat image = cv::imread(image_paths[i]);
            if (image.empty()) {
                NN_LOG_WARNING("Failed to read image: %s", image_paths[i].c_str());
                failed_stems.push_back(BaseNameNoExt(image_paths[i]));
                continue;
            }

            std::vector<Detection> objects;
            auto start = std::chrono::high_resolution_clock::now();
            const nn_error_e run_status = model.Run(image, objects);
            auto end = std::chrono::high_resolution_clock::now();
            if (run_status != NN_SUCCESS) {
                NN_LOG_ERROR("Inference failed for image: %s", image_paths[i].c_str());
                failed_stems.push_back(BaseNameNoExt(image_paths[i]));
                continue;
            }
            double latency_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
            total_ms += latency_ms;
            total_objects += objects.size();
            processed++;

            if (!pred_dir.empty() && pred_dir != "-") {
                PredictionRecord record;
                record.stem = BaseNameNoExt(image_paths[i]);
                record.width = image.cols;
                record.height = image.rows;
                record.objects = std::move(objects);
                prediction_records.push_back(std::move(record));
            }

            if (processed % 100 == 0 || i + 1 == image_paths.size()) {
                double avg_ms = total_ms / static_cast<double>(processed);
                NN_LOG_INFO("Processed %zu/%zu images, avg latency %.3f ms, avg FPS %.2f",
                            processed, image_paths.size(), avg_ms, 1000.0 / avg_ms);
            }
        }

        if (processed == 0) {
            WritePredictionManifest(pred_dir, backend, model_file, image_paths, processed, failed_stems);
            return -1;
        }
        double avg_ms = total_ms / static_cast<double>(processed);
        NN_LOG_INFO("Image evaluation complete.");
        NN_LOG_INFO("Images: %zu, total detections: %zu", processed, total_objects);
        NN_LOG_INFO("Average latency: %.3f ms/image", avg_ms);
        NN_LOG_INFO("Average FPS: %.2f", 1000.0 / avg_ms);
        double write_ms = SavePredictionRecords(pred_dir, prediction_records);
        if (write_ms > 0.0) {
            NN_LOG_INFO("TXT write time after timing: %.3f ms, not included in FPS", write_ms);
        }
        NN_LOG_INFO("Prediction txt dir: %s", pred_dir.empty() ? "-" : pred_dir.c_str());
        WritePredictionManifest(pred_dir, backend, model_file, image_paths, processed, failed_stems);
        return failed_stems.empty() ? 0 : -1;
    }

    Yolov26ThreadPool pool;
    if (pool.setUp(model_file, num_threads) != NN_SUCCESS) {
        NN_LOG_ERROR("Thread pool setup failed for image evaluation!");
        return -1;
    }

    std::vector<ImageEvalMeta> metas;
    metas.reserve(image_paths.size());
    size_t next_image = 0;
    int submitted = 0;
    int completed = 0;
    size_t successful = 0;
    const int max_inflight = num_threads + 2;
    auto start_all = std::chrono::high_resolution_clock::now();

    while (next_image < image_paths.size() || completed < submitted) {
        while (next_image < image_paths.size() && submitted - completed < max_inflight) {
            std::string image_path = image_paths[next_image++];
            cv::Mat image = cv::imread(image_path);
            if (image.empty()) {
                NN_LOG_WARNING("Failed to read image: %s", image_path.c_str());
                failed_stems.push_back(BaseNameNoExt(image_path));
                continue;
            }

            ImageEvalMeta meta;
            meta.stem = BaseNameNoExt(image_path);
            meta.width = image.cols;
            meta.height = image.rows;
            metas.push_back(meta);
            pool.submitTask(image, submitted++);
        }

        std::vector<Detection> objects;
        const nn_error_e result_status = completed < submitted
            ? pool.getTargetResultNonBlock(objects, completed)
            : NN_RESULT_NOT_READY;
        if (result_status == NN_SUCCESS) {
            const ImageEvalMeta &meta = metas[completed];
            total_objects += objects.size();
            ++successful;
            if (!pred_dir.empty() && pred_dir != "-") {
                PredictionRecord record;
                record.stem = meta.stem;
                record.width = meta.width;
                record.height = meta.height;
                record.objects = std::move(objects);
                prediction_records.push_back(std::move(record));
            }
            completed++;

            if (completed % 100 == 0 || (next_image == image_paths.size() && completed == submitted)) {
                auto now = std::chrono::high_resolution_clock::now();
                double elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(now - start_all).count() / 1000.0;
                double avg_ms = elapsed_ms / static_cast<double>(completed);
                NN_LOG_INFO("Processed %d/%zu images, avg eval time %.3f ms, throughput FPS %.2f",
                            completed, image_paths.size(), avg_ms, 1000.0 / avg_ms);
            }
        } else if (result_status == NN_RESULT_NOT_READY) {
            usleep(1000);
        } else {
            NN_LOG_ERROR("Inference failed for image stem: %s", metas[completed].stem.c_str());
            failed_stems.push_back(metas[completed].stem);
            ++completed;
        }
    }

    if (successful == 0) {
        WritePredictionManifest(pred_dir, backend, model_file, image_paths, successful, failed_stems);
        return -1;
    }
    auto end_all = std::chrono::high_resolution_clock::now();
    double total_wall_ms = std::chrono::duration_cast<std::chrono::microseconds>(end_all - start_all).count() / 1000.0;
    double avg_ms = total_wall_ms / static_cast<double>(completed);
    NN_LOG_INFO("Image evaluation complete.");
    NN_LOG_INFO("Images: %d, total detections: %zu", completed, total_objects);
    NN_LOG_INFO("Average eval time without txt write: %.3f ms/image", avg_ms);
    NN_LOG_INFO("Throughput FPS: %.2f", 1000.0 / avg_ms);
    double write_ms = SavePredictionRecords(pred_dir, prediction_records);
    if (write_ms > 0.0) {
        NN_LOG_INFO("TXT write time after timing: %.3f ms, not included in FPS", write_ms);
    }
    NN_LOG_INFO("Prediction txt dir: %s", pred_dir.empty() ? "-" : pred_dir.c_str());
    WritePredictionManifest(pred_dir, backend, model_file, image_paths, successful, failed_stems);
    return failed_stems.empty() ? 0 : -1;
}

int RunVideoDemo(const std::string &model_file,
                 const std::string &video_file,
                 int num_threads,
                 const std::string &pred_dir,
                 bool record) {
    cv::VideoCapture cap;
    if (!OpenVideoCapture(video_file, cap)) {
        NN_LOG_ERROR("Failed to open video file: %s", video_file.c_str());
        return -1;
    }

    int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    int fps = static_cast<int>(cap.get(cv::CAP_PROP_FPS));
    if (fps <= 0) fps = 25;
    NN_LOG_INFO("Video size: %d x %d, fps: %d, threads: %d", width, height, fps, num_threads);

    Yolov26ThreadPool pool;
    if (pool.setUp(model_file, num_threads) != NN_SUCCESS) {
        NN_LOG_ERROR("Thread pool setup failed!");
        return -1;
    }

    MakeDirs(pred_dir);
    cv::VideoWriter writer;
    if (record) {
        writer = cv::VideoWriter("result.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, cv::Size(width, height));
    }

    int job_cnt = 0;
    int result_cnt = 0;
    std::queue<cv::Mat> frame_queue;
    cv::Mat img;

    auto start_all = std::chrono::high_resolution_clock::now();
    int frame_count = 0;
    bool display = EnvEnabled("YOLO_DISPLAY") && !EnvEnabled("YOLO_NO_DISPLAY");
    if (display) {
        cv::namedWindow("YOLOv26 Real-time Detection", cv::WINDOW_AUTOSIZE);
    }

    bool is_quit = false;
    while (!is_quit) {
        if (job_cnt - result_cnt < num_threads + 2) {
            cap >> img;
            if (img.empty()) break;
            pool.submitTask(img, job_cnt++);
            frame_queue.push(img.clone());
        }

        std::vector<Detection> objects;
        const nn_error_e result_status = pool.getTargetResultNonBlock(objects, result_cnt);
        if (result_status == NN_SUCCESS) {
            cv::Mat draw_img = frame_queue.front();
            frame_queue.pop();

            char stem[64];
            snprintf(stem, sizeof(stem), "frame_%06d", result_cnt);
            SavePredictions(pred_dir, stem, objects, draw_img.cols, draw_img.rows);

            if (display || record) {
                DrawDetections(draw_img, objects);
            }
            frame_count++;
            auto current_time = std::chrono::high_resolution_clock::now();
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(current_time - start_all).count() / 1000.0;
            if (elapsed_ms > 1000.0) {
                float current_fps = frame_count / static_cast<float>(elapsed_ms / 1000.0);
                NN_LOG_INFO("Threads: %d, pipeline FPS: %.2f", num_threads, current_fps);
                frame_count = 0;
                start_all = std::chrono::high_resolution_clock::now();
            }

            if (display) {
                cv::imshow("YOLOv26 Real-time Detection", draw_img);
                if (cv::waitKey(1) == 27) is_quit = true;
            }
            if (record) writer << draw_img;
            result_cnt++;
        } else if (result_status == NN_RESULT_NOT_READY) {
            usleep(1000);
        } else {
            NN_LOG_ERROR("Inference failed for video frame %d", result_cnt);
            return -1;
        }
    }

    while (result_cnt < job_cnt) {
        std::vector<Detection> objects;
        const nn_error_e result_status = pool.getTargetResultNonBlock(objects, result_cnt);
        if (result_status == NN_SUCCESS) {
            cv::Mat draw_img = frame_queue.front();
            frame_queue.pop();

            char stem[64];
            snprintf(stem, sizeof(stem), "frame_%06d", result_cnt);
            SavePredictions(pred_dir, stem, objects, draw_img.cols, draw_img.rows);

            if (display || record) {
                DrawDetections(draw_img, objects);
            }
            if (display) {
                cv::imshow("YOLOv26 Real-time Detection", draw_img);
                cv::waitKey(1);
            }
            if (record) writer << draw_img;
            result_cnt++;
        } else if (result_status == NN_RESULT_NOT_READY) {
            usleep(1000);
        } else {
            NN_LOG_ERROR("Inference failed while draining video frame %d", result_cnt);
            return -1;
        }
    }

    if (display) cv::destroyAllWindows();
    NN_LOG_INFO("Video processing complete. Frames: %d", result_cnt);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    std::string model_file = argc > 1 ? argv[1] : "./weights/maritime_int8.rknn";
    std::string source = argc > 2 ? argv[2] : "./demo.mp4";
    int num_threads = argc > 3 ? std::max(1, atoi(argv[3])) : 3;
    std::string pred_dir = argc > 4 ? argv[4] : "";
    bool record = argc > 5 ? atoi(argv[5]) != 0 : false;
    int max_images = argc > 6 ? atoi(argv[6]) : GetEnvInt("YOLO_MAX_IMAGES", 0);
    std::string backend = argc > 7 ? argv[7] : GetEnvString("YOLO_BACKEND", "rknn_unknown");
    if (max_images < 0) max_images = 0;

    PrintUsage(argv[0]);
    NN_LOG_INFO("Model: %s", model_file.c_str());
    NN_LOG_INFO("Source: %s", source.c_str());
    NN_LOG_INFO("Prediction dir: %s", pred_dir.empty() ? "-" : pred_dir.c_str());
    NN_LOG_INFO("Max images for image evaluation: %d (0 means all)", max_images);

    if (IsDirectory(source) || (FileExists(source) && IsImageFile(source))) {
        return RunImageEvaluation(model_file, source, num_threads, pred_dir, max_images, backend);
    }
    return RunVideoDemo(model_file, source, num_threads, pred_dir, record);
}
