// Build on the board against the same core objects as yolo26_video.
#include "task/yolov26_thread_pool.h"
#include <iostream>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "failed: " #expr << std::endl; return 1; } } while (0)

int main(int argc, char **argv) {
    CHECK(argc == 3);
    cv::Mat image = cv::imread(argv[2]);
    CHECK(!image.empty());
    std::vector<Detection> out;
    Yolov26Custom model;
    CHECK(model.Run(image, out) == NN_RKNN_MODEL_NOT_LOAD);
    CHECK(model.LoadModel(argv[1]) == NN_SUCCESS);
    CHECK(model.Run(image, out) == NN_SUCCESS);
    const auto count = out.size();
    CHECK(model.Run(image, out) == NN_SUCCESS && out.size() == count);
    CHECK(model.Run(cv::Mat(), out) == NN_RKNN_INPUT_ATTR_ERROR && out.empty());
    Yolov26ThreadPool pool;
    CHECK(pool.setUp(argv[1], 2) == NN_SUCCESS);
    CHECK(pool.submitTask(image, 0) == NN_SUCCESS);
    CHECK(pool.submitTask(image, 0) != NN_SUCCESS);
    CHECK(pool.submitTask(cv::Mat(), 1) == NN_SUCCESS);
    for (int i = 2; i < 9; ++i) CHECK(pool.submitTask(image, i) == NN_SUCCESS);
    pool.stopAll();
    CHECK(pool.submitTask(image, 10) == NN_STOPED);
    for (int i = 0; i < 9; ++i) {
        const auto status = pool.getTargetResultNonBlock(out, i);
        if (i == 1) {
            CHECK(status == NN_RKNN_INPUT_ATTR_ERROR && out.empty());
        } else {
            CHECK(status == NN_SUCCESS && out.size() == count);
        }
    }
    std::cout << "PASS reuse, error propagation, duplicate ID, drain, stopped submission\n";
}
