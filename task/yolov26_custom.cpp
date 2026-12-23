#include "yolov26_custom.h"
#include "process/rga_input.h"
#include "utils/logging.h"
// 🌟 引入重命名后的 V26 头文件
#include "process/preprocess_v26.h"
#include "process/postprocess_v26.h"

// define global classes
static std::vector<std::string> g_classes = {"swimmer", "boat", "jetski", "life_saving_appliances", "buoy"};

Yolov26Custom::Yolov26Custom()
{
    engine_ = CreateRKNNEngine();
    input_tensor_.data = nullptr;
    want_float_ = false;
    ready_ = false;
}

Yolov26Custom::~Yolov26Custom()
{
    NN_LOG_DEBUG("release input tensor");
    if (input_tensor_.data != nullptr)
    {
        free(input_tensor_.data);
        input_tensor_.data = nullptr;
    }
    NN_LOG_DEBUG("release output tensor");
    for (auto &tensor : output_tensors_)
    {
        if (tensor.data != nullptr)
        {
            free(tensor.data);
            tensor.data = nullptr;
        }
    }
}

nn_error_e Yolov26Custom::LoadModel(const char *model_path)
{
    if (ready_ || input_tensor_.data || bound_.fd >= 0) return NN_ERROR;
    auto ret = engine_->LoadModelFile(model_path);
    if (ret != NN_SUCCESS)
    {
        NN_LOG_ERROR("yolov26 load model file failed");
        return ret;
    }
    auto input_shapes = engine_->GetInputShapes();

    if (input_shapes.size() != 1)
    {
        NN_LOG_ERROR("yolov26 input tensor number is not 1, but %ld", input_shapes.size());
        return NN_RKNN_INPUT_ATTR_ERROR;
    }
    if (input_shapes[0].n_dims != 4 ||
        (input_shapes[0].layout != NN_TENSOR_NHWC && input_shapes[0].layout != NN_TENSOR_NCHW))
        return NN_RKNN_INPUT_ATTR_ERROR;
    nn_tensor_attr_to_cvimg_input_data(input_shapes[0], input_tensor_);
    const auto &dims = input_tensor_.attr.dims;
    if (dims[0] != 1 || dims[1] != 640 || dims[2] != 640 || dims[3] != 3)
        return NN_RKNN_INPUT_ATTR_ERROR;
    const char *pre = getenv("YOLO_PREPROCESS");
    const std::string name = pre ? pre : "opencv";
    if (name == "rga") mode_ = Pre::Rga;
    else if (name == "opencv-bound") mode_ = Pre::BoundCpu;
    else if (name == "opencv-fresh") mode_ = Pre::Fresh;
    else if (name == "opencv-legacy") mode_ = Pre::Legacy;
    else if (name != "opencv") return NN_RKNN_INPUT_ATTR_ERROR;
    if (mode_ == Pre::Rga || mode_ == Pre::BoundCpu) {
        auto status = engine_->BindRgbInput(bound_);
        if (status != NN_SUCCESS) return status;
    } else {
        input_tensor_.data = malloc(input_tensor_.attr.size);
        if (!input_tensor_.data) return NN_ERROR;
    }

    auto output_shapes = engine_->GetOutputShapes();
    output_head_num_ = output_shapes.size();
    if (output_head_num_ != 6 && output_head_num_ != 1)
    {
        NN_LOG_ERROR("yolov26 output tensor number is not 6 or 1, but %ld", output_shapes.size());
        return NN_RKNN_OUTPUT_ATTR_ERROR;
    }
    want_float_ = output_shapes[0].type != NN_TENSOR_INT8;
    for (size_t i = 0; i < output_shapes.size(); ++i)
    {
        const auto &o = output_shapes[i];
        // Decoder below indexes fixed NCHW heads or exactly 300 rows of 6 values.
        if (o.type != output_shapes[0].type) return NN_RKNN_OUTPUT_ATTR_ERROR;
        if (output_head_num_ == 6) {
            const uint32_t side = 80u >> (i / 2);
            if (o.layout != NN_TENSOR_NCHW || o.n_dims != 4 || o.dims[0] != 1 ||
                o.dims[1] != (i % 2 ? 5u : 4u) || o.dims[2] != side || o.dims[3] != side ||
                o.n_elems != side * side * o.dims[1]) {
                NN_LOG_ERROR("Incompatible maritime output at index %zu", i);
                return NN_RKNN_OUTPUT_ATTR_ERROR;
            }
        } else if (o.n_elems != 1800 || o.n_dims < 2 || o.dims[o.n_dims-1] != 6) {
            return NN_RKNN_OUTPUT_ATTR_ERROR;
        }
        tensor_data_s tensor{};
        tensor.attr.n_elems = output_shapes[i].n_elems;
        tensor.attr.n_dims = output_shapes[i].n_dims;
        for (int j = 0; j < output_shapes[i].n_dims; j++)
        {
            tensor.attr.dims[j] = output_shapes[i].dims[j];
        }
        tensor.attr.type = want_float_ ? NN_TENSOR_FLOAT : output_shapes[i].type;
        tensor.attr.index = i;
        tensor.attr.size = output_shapes[i].n_elems * nn_tensor_type_to_size(tensor.attr.type);
        tensor.data = malloc(tensor.attr.size);
        if (!tensor.data) return NN_ERROR;
        output_tensors_.push_back(tensor);
        out_zps_.push_back(output_shapes[i].zp);
        out_scales_.push_back(output_shapes[i].scale);
    }

    ready_ = true;
    return NN_SUCCESS;
}

nn_error_e Yolov26Custom::SetNpuCoreMask(int core_mask)
{
    return engine_->SetNpuCoreMask(core_mask);
}

nn_error_e Yolov26Custom::Inference()
{
    std::vector<tensor_data_s> inputs;
    inputs.push_back(input_tensor_);
    return engine_->Run(inputs, output_tensors_, want_float_);
}

nn_error_e Yolov26Custom::Decode(cv::Size canvas, cv::Size original, const cv::Rect &roi, std::vector<Detection> &objects)
{
    std::vector<float> DetectiontRects;
    int rc;
    if (want_float_) {
        float *buffers[6]{};
        for (int i = 0; i < output_head_num_; ++i)
            buffers[i] = static_cast<float *>(output_tensors_[i].data);
        rc = output_head_num_ == 6
            ? yolo::GetConvDetectionResult(buffers, DetectiontRects)
            : yolo::GetConvDetectionResultOriginal(buffers, DetectiontRects);
    } else {
        int8_t *buffers[6]{};
        for (int i = 0; i < output_head_num_; ++i)
            buffers[i] = static_cast<int8_t *>(output_tensors_[i].data);
        rc = output_head_num_ == 6
            ? yolo::GetConvDetectionResultInt8(buffers, out_zps_, out_scales_, DetectiontRects)
            : yolo::GetConvDetectionResultInt8Original(buffers, out_zps_, out_scales_, DetectiontRects);
    }
    if (rc != 0 || DetectiontRects.size() % 6) return NN_RKNN_OUTPUT_ATTR_ERROR;

    // Use the actual rounded RGA rectangle. Round only in source coordinates.
    auto project = [&](float x, float y) {
        const float px = (x * canvas.width - roi.x) * (float(original.width) / roi.width);
        const float py = (y * canvas.height - roi.y) * (float(original.height) / roi.height);
        return cv::Point(int(std::floor(px + 0.5f)), int(std::floor(py + 0.5f)));
    };
    for (size_t i = 0; i < DetectiontRects.size(); i += 6)
    {
        int classId = int(DetectiontRects[i + 0]);
        float conf = DetectiontRects[i + 1];
        const auto tl = project(DetectiontRects[i+2], DetectiontRects[i+3]);
        const auto br = project(DetectiontRects[i+4], DetectiontRects[i+5]);
        Detection result;
        result.class_id = classId;
        result.confidence = conf;

        if (classId < 0 || static_cast<size_t>(classId) >= g_classes.size())
            return NN_RKNN_OUTPUT_ATTR_ERROR;
        static const cv::Scalar colors[] = {{0,220,255},{90,230,70},{230,130,60},
                                            {200,80,240},{50,110,255}};
        result.color = colors[classId];
        result.className = g_classes[result.class_id];
        result.box = cv::Rect(tl, br);

        objects.push_back(result);
    }
    return NN_SUCCESS;
}

nn_error_e Yolov26Custom::Run(const cv::Mat &img, std::vector<Detection> &objects)
{
    FrameTimes times;
    VideoFrame frame;
    frame.bgr = img;
    return RunFrame(frame, objects, times);
}

nn_error_e Yolov26Custom::RunFrame(const VideoFrame &frame, std::vector<Detection> &objects,
                                  FrameTimes &times)
{
    objects.clear();
    if (!ready_) return NN_RKNN_MODEL_NOT_LOAD;
    if (frame.fd < 0 && frame.nv12.empty() && (frame.bgr.empty() || frame.bgr.type() != CV_8UC3))
        return NN_RKNN_INPUT_ATTR_ERROR;
    auto start = FrameClock::now();
    cv::Size canvas;
    cv::Rect roi;
    if (mode_ == Pre::Rga) {
        if (!resizeToRgb(frame, bound_, 640, roi)) return NN_RKNN_INPUT_SET_FAIL;
        canvas = cv::Size(640,640);
    } else {
        if (frame.fd >= 0 || !frame.nv12.empty()) return NN_RKNN_INPUT_ATTR_ERROR;
        if (mode_ == Pre::Legacy) {
            cv::Mat padded;
            auto info = letterbox(frame.bgr, padded, 1.f);
            cvimg2tensor(padded, 640, 640, input_tensor_);
            canvas = padded.size();
            roi = cv::Rect(info.hor ? info.pad : 0, info.hor ? 0 : info.pad,
                           frame.bgr.cols, frame.bgr.rows);
        } else {
            const bool bound = mode_ == Pre::BoundCpu;
            if (bound && (!bound_.mapped || bound_.stride < 640))
                return NN_RKNN_INPUT_ATTR_ERROR;
            cv::Mat rgb(640, 640, CV_8UC3, bound ? bound_.mapped : input_tensor_.data,
                        bound ? size_t(bound_.stride) * 3 : size_t(640 * 3));
            if (bound && !syncRgbWrite(bound_.fd, true)) return NN_RKNN_INPUT_SET_FAIL;
            bool ok;
            try {
                cv::Mat scratch, pad;
                const bool fresh = mode_ == Pre::Fresh;
                ok = prepareRgb(frame.bgr, rgb, fresh ? scratch : resize_scratch_,
                                fresh ? pad : padding_scratch_, canvas, roi);
            } catch (...) {
                if (bound) syncRgbWrite(bound_.fd, false);
                throw;
            }
            if (bound && !syncRgbWrite(bound_.fd, false)) return NN_RKNN_INPUT_SET_FAIL;
            if (!ok) return NN_RKNN_INPUT_ATTR_ERROR;
        }
    }
    auto pre = FrameClock::now();
    auto status = Inference();
    if (status != NN_SUCCESS) return status;
    auto infer = FrameClock::now();
    status = Decode(canvas, frame.size(), roi, objects);
    if (status != NN_SUCCESS) {
        objects.clear();
        return status;
    }
    auto end = FrameClock::now();
    times.pre = elapsedMs(start, pre);
    times.inference = elapsedMs(pre, infer);
    times.post = elapsedMs(infer, end);
    return NN_SUCCESS;
}
