#ifndef RK3588_DEMO_YOLOV26_CUSTOM_H
#define RK3588_DEMO_YOLOV26_CUSTOM_H

#include "engine/engine.h"
#include <memory>
#include <opencv2/opencv.hpp>
// 🌟 引入重命名后的 V26 专属预处理头文件
#include "process/preprocess_v26.h"
#include "types/yolo_datatype.h"

class Yolov26Custom
{
public:
    Yolov26Custom();
    ~Yolov26Custom();

    nn_error_e LoadModel(const char *model_path);
    nn_error_e Run(const cv::Mat &img, std::vector<Detection> &objects);
    nn_error_e RunFrame(const VideoFrame &frame, std::vector<Detection> &objects, FrameTimes &times);
    nn_error_e SetNpuCoreMask(int core_mask); // 转发给引擎：NPU 核心掩码（1/2/4=核0/1/2，7=三核）

private:
    nn_error_e Preprocess(const cv::Mat &img, cv::Mat &image_letterbox);
    nn_error_e Inference();
    nn_error_e Postprocess(const cv::Mat &img, std::vector<Detection> &objects);

    nn_error_e Decode(cv::Size canvas, cv::Size original, const cv::Rect &roi, std::vector<Detection> &objects);
    cv::Mat resize_scratch_, padding_scratch_;
    enum class Pre { Legacy, Fresh, Reuse, BoundCpu, Rga };
    Pre mode_ = Pre::Reuse;
    InputBuffer bound_;
    bool ready_;
    LetterBoxInfo letterbox_info_;
    tensor_data_s input_tensor_;
    std::vector<tensor_data_s> output_tensors_;
    bool want_float_;
    std::vector<int32_t> out_zps_;
    std::vector<float> out_scales_;
    std::shared_ptr<NNEngine> engine_;
    int output_head_num_ = 6;
};

#endif // RK3588_DEMO_YOLOV26_CUSTOM_H