#include "cv_draw.h"

#include "utils/logging.h"

#include <sstream>

static double roundToDecimal(double num, int decimalPlaces)
{
    double factor = pow(10, decimalPlaces);
    return round(num * factor) / factor;
}

// 在img上画出检测结果
void DrawDetections(cv::Mat &img, const std::vector<Detection> &objects)
{
    NN_LOG_DEBUG("draw %ld objects", objects.size());
    for (const auto &object : objects)
    {
        // 过滤掉蓝色和黑色的框
        if (object.color == cv::Scalar(255, 0, 0) || object.color == cv::Scalar(0, 0, 0)) {
            continue; 
        }
        
        // 【核心修复区】：加一把安全锁！
        // 将预测框与整张图片的物理边界求“交集”，强行把越界的部分切掉
        cv::Rect safe_box = object.box & cv::Rect(0, 0, img.cols, img.rows);
        
        // 如果框完全飞到了画面外面（面积 <= 0），直接跳过
        if (safe_box.area() <= 0) {
            continue;
        }

        if(object.class_id==0)
        {
            cv::rectangle(img, safe_box, object.color, 2);
        }
        else
        {
            cv::rectangle(img, safe_box, cv::Scalar(0, 255, 0), 2);
        }
    }
}