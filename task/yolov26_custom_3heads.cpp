#include "yolov26_custom.h"
#include <random>
#include "utils/logging.h"
// 🌟 引入重命名后的 V26 头文件
#include "process/preprocess_v26.h"
#include "process/postprocess_v26.h"

// define global classes
static std::vector<std::string> g_classes = {"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
         "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
         "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
         "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
         "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
         "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
         "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
         "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
         "hair drier", "toothbrush"};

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
    nn_tensor_attr_to_cvimg_input_data(input_shapes[0], input_tensor_);
    input_tensor_.data = malloc(input_tensor_.attr.size);

    auto output_shapes = engine_->GetOutputShapes();
    output_head_num_ = output_shapes.size();
    if (output_head_num_ != 6 && output_head_num_ != 1)
    {
        NN_LOG_ERROR("yolov26 output tensor number is not 6 or 1, but %ld", output_shapes.size());
        return NN_RKNN_OUTPUT_ATTR_ERROR;
    }
    if (output_shapes[0].type == NN_TENSOR_FLOAT16)
    {
        want_float_ = true;
        NN_LOG_WARNING("yolov26 output tensor type is float16, want type set to float32");
    }
    for (int i = 0; i < output_shapes.size(); i++)
    {
        tensor_data_s tensor;
        tensor.attr.n_elems = output_shapes[i].n_elems;
        tensor.attr.n_dims = output_shapes[i].n_dims;
        for (int j = 0; j < output_shapes[i].n_dims; j++)
        {
            tensor.attr.dims[j] = output_shapes[i].dims[j];
        }
        tensor.attr.type = want_float_ ? NN_TENSOR_FLOAT : output_shapes[i].type;
        tensor.attr.index = 0;
        tensor.attr.size = output_shapes[i].n_elems * nn_tensor_type_to_size(tensor.attr.type);
        tensor.data = malloc(tensor.attr.size);
        output_tensors_.push_back(tensor);
        out_zps_.push_back(output_shapes[i].zp);
        out_scales_.push_back(output_shapes[i].scale);
    }

    ready_ = true;
    return NN_SUCCESS;
}

nn_error_e Yolov26Custom::Preprocess(const cv::Mat &img, cv::Mat &image_letterbox)
{
    float wh_ratio = (float)input_tensor_.attr.dims[2] / (float)input_tensor_.attr.dims[1];
    letterbox_info_ = letterbox(img, image_letterbox, wh_ratio);
    cvimg2tensor(image_letterbox, input_tensor_.attr.dims[2], input_tensor_.attr.dims[1], input_tensor_);
    return NN_SUCCESS;
}

nn_error_e Yolov26Custom::Inference()
{
    std::vector<tensor_data_s> inputs;
    inputs.push_back(input_tensor_);
    return engine_->Run(inputs, output_tensors_, want_float_);
}

nn_error_e Yolov26Custom::Postprocess(const cv::Mat &img, std::vector<Detection> &objects)
{
    void *output_data[output_head_num_];
    for (int i = 0; i < output_head_num_; i++)
    {
        output_data[i] = (void *)output_tensors_[i].data;
    }
    std::vector<float> DetectiontRects;
    if(output_head_num_ == 6)
    {
        if (want_float_) {
            yolo::GetConvDetectionResult((float **)output_data, DetectiontRects);
        } else {
            yolo::GetConvDetectionResultInt8((int8_t **)output_data, out_zps_, out_scales_, DetectiontRects);
        }
    }
    if(output_head_num_ == 1)
    {
        if (want_float_) {
            yolo::GetConvDetectionResultOriginal((float **)output_data, DetectiontRects);
        } else {
            yolo::GetConvDetectionResultInt8Original((int8_t **)output_data, out_zps_, out_scales_, DetectiontRects);
        }
    }

    int img_width = img.cols;
    int img_height = img.rows;
    for (int i = 0; i < DetectiontRects.size(); i += 6)
    {
        int classId = int(DetectiontRects[i + 0]);
        float conf = DetectiontRects[i + 1];
        int xmin = int(DetectiontRects[i + 2] * float(img_width) + 0.5);
        int ymin = int(DetectiontRects[i + 3] * float(img_height) + 0.5);
        int xmax = int(DetectiontRects[i + 4] * float(img_width) + 0.5);
        int ymax = int(DetectiontRects[i + 5] * float(img_height) + 0.5);
        Detection result;
        result.class_id = classId;
        result.confidence = conf;

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<int> dis(100, 255);
        result.color = cv::Scalar(dis(gen), dis(gen), dis(gen));
        result.className = g_classes[result.class_id];
        result.box = cv::Rect(xmin, ymin, xmax - xmin, ymax - ymin);

        objects.push_back(result);
    }
    return NN_SUCCESS;
}

void letterbox_decode(std::vector<Detection> &objects, bool hor, int pad)
{
    for (auto &obj : objects)
    {
        if (hor) obj.box.x -= pad;
        else     obj.box.y -= pad;
    }
}

nn_error_e Yolov26Custom::Run(const cv::Mat &img, std::vector<Detection> &objects)
{
    VideoFrame frame;
    frame.bgr = img;
    FrameTimes times;
    return RunFrame(frame, objects, times);
}

nn_error_e Yolov26Custom::RunFrame(const VideoFrame &frame, std::vector<Detection> &objects,
                                  FrameTimes &times)
{
    objects.clear();
    const auto &img = frame.bgr;
    if (frame.fd >= 0 || img.empty() || img.type() != CV_8UC3) return NN_RKNN_INPUT_ATTR_ERROR;
    if (!ready_) return NN_RKNN_MODEL_NOT_LOAD;
    const char *pre = getenv("YOLO_PREPROCESS");
    if (pre && std::string(pre) == "rga") return NN_RKNN_INPUT_ATTR_ERROR;
    cv::Mat padded;
    const auto start = FrameClock::now();
    auto status = Preprocess(img, padded);
    if (status != NN_SUCCESS) return status;
    const auto pre_end = FrameClock::now();
    status = Inference();
    if (status != NN_SUCCESS) return status;
    const auto infer_end = FrameClock::now();
    status = Postprocess(padded, objects);
    if (status != NN_SUCCESS) return status;
    letterbox_decode(objects, letterbox_info_.hor, letterbox_info_.pad);
    times.pre = elapsedMs(start, pre_end);
    times.inference = elapsedMs(pre_end, infer_end);
    times.post = elapsedMs(infer_end, FrameClock::now());
    return NN_SUCCESS;
}
