// 预处理

#include "preprocess_v26.h"

#include "utils/logging.h"

// opencv 版本的 letterbox
LetterBoxInfo letterbox(const cv::Mat &img, cv::Mat &img_letterbox, float wh_ratio)
{

    // img has to be 3 channels
    if (img.channels() != 3)
    {
        NN_LOG_ERROR("img has to be 3 channels");
        exit(-1);
    }
    float img_width = img.cols;
    float img_height = img.rows;

    int letterbox_width = 0;
    int letterbox_height = 0;

    LetterBoxInfo info;
    int padding_hor = 0;
    int padding_ver = 0;

    if (img_width / img_height > wh_ratio)
    {
        info.hor = false;
        letterbox_width = img_width;
        letterbox_height = img_width / wh_ratio;
        info.pad = (letterbox_height - img_height) / 2.f;
        padding_hor = 0;
        padding_ver = info.pad;
    }
    else
    {
        info.hor = true;
        letterbox_width = img_height * wh_ratio;
        letterbox_height = img_height;
        info.pad = (letterbox_width - img_width) / 2.f;
        padding_hor = info.pad;
        padding_ver = 0;
    }
    /*
     * Padding an image.
                                    dst_img
        --------------      ----------------------------
        |            |      |       top_border         |
        |  src_image |  =>  |                          |
        |            |      |      --------------      |
        --------------      |left_ |            |right_|
                            |border|  dst_rect  |border|
                            |      |            |      |
                            |      --------------      |
                            |       bottom_border      |
                            ----------------------------
     */
    // 使用cv::copyMakeBorder函数进行填充边界
    cv::copyMakeBorder(img, img_letterbox, padding_ver, padding_ver, padding_hor, padding_hor, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return info;
}

// opencv resize
void cvimg2tensor(const cv::Mat &img, uint32_t width, uint32_t height, tensor_data_s &tensor)
{
    // img has to be 3 channels
    if (img.channels() != 3)
    {
        NN_LOG_ERROR("img has to be 3 channels");
        exit(-1);
    }
    // BGR to RGB
    cv::Mat img_rgb;
    cv::cvtColor(img, img_rgb, cv::COLOR_BGR2RGB);
    // resize img
    cv::Mat img_resized;
    // resize img
    cv::resize(img_rgb, img_resized, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
    // BGR to RGB
    memcpy(tensor.data, img_resized.data, tensor.attr.size);
}

// For integer downsampling with aligned borders, resizing the visible region
// samples exactly the same pixels as resizing the entire padded canvas.
bool prepareRgb(const cv::Mat &bgr, cv::Mat &rgb, cv::Mat &scratch,
                cv::Mat &padded, cv::Size &canvas, cv::Rect &roi)
{
    if (bgr.empty() || bgr.type() != CV_8UC3 || rgb.empty() ||
        rgb.type() != CV_8UC3 || rgb.cols != rgb.rows) return false;
    const int side = std::max(bgr.cols, bgr.rows);
    const int left = (side - bgr.cols) / 2, top = (side - bgr.rows) / 2;
    const int factor = side / rgb.cols;
    if (factor >= 1 && side % rgb.cols == 0 &&
        (side - bgr.cols) % (2 * factor) == 0 &&
        (side - bgr.rows) % (2 * factor) == 0 && !bgr.isSubmatrix()) {
        canvas = cv::Size(side, side);
        roi = cv::Rect(left, top, bgr.cols, bgr.rows);
        cv::Rect dst(left / factor, top / factor, bgr.cols / factor, bgr.rows / factor);
        if (top) {
            rgb.rowRange(0, dst.y).setTo(0);
            rgb.rowRange(dst.y + dst.height, rgb.rows).setTo(0);
        } else if (left) {
            rgb.colRange(0, dst.x).setTo(0);
            rgb.colRange(dst.x + dst.width, rgb.cols).setTo(0);
        }
        cv::Mat content = rgb(dst);
        if (factor == 1) {
            cv::cvtColor(bgr, content, cv::COLOR_BGR2RGB);
        } else {
            cv::resize(bgr, scratch, dst.size(), 0, 0, cv::INTER_LINEAR);
            cv::cvtColor(scratch, content, cv::COLOR_BGR2RGB);
        }
    } else {
        // Preserve the original rounding and border sampling for awkward ratios.
        LetterBoxInfo info = letterbox(bgr, padded, 1.f);
        canvas = padded.size();
        roi = cv::Rect(info.hor ? info.pad : 0, info.hor ? 0 : info.pad,
                       bgr.cols, bgr.rows);
        cv::resize(padded, scratch, rgb.size(), 0, 0, cv::INTER_LINEAR);
        cv::cvtColor(scratch, rgb, cv::COLOR_BGR2RGB);
    }
    return true;
}
