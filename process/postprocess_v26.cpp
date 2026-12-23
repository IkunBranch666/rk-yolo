#include "postprocess_v26.h"
#include <string.h>
#include <stdlib.h>
#include <algorithm>
#include <array>
#include <mutex>
#include <math.h>
#include "utils/logging.h"

int get_top(float *pfProb, float *pfMaxProb, uint32_t *pMaxClass, uint32_t outputCount, uint32_t topNum)
{
    uint32_t i, j;
#define MAX_TOP_NUM 20
    if (topNum > MAX_TOP_NUM)
        return 0;

    memset(pfMaxProb, 0, sizeof(float) * topNum);
    memset(pMaxClass, 0xff, sizeof(float) * topNum);

    for (j = 0; j < topNum; j++)
    {
        for (i = 0; i < outputCount; i++)
        {
            if ((i == *(pMaxClass + 0)) || (i == *(pMaxClass + 1)) || (i == *(pMaxClass + 2)) || (i == *(pMaxClass + 3)) ||
                (i == *(pMaxClass + 4)))
            {
                continue;
            }
            if (pfProb[i] > *(pfMaxProb + j))
            {
                *(pfMaxProb + j) = pfProb[i];
                *(pMaxClass + j) = i;
            }
        }
    }
    return 1;
}

namespace yolo
{
    typedef struct
    {
        float xmin;
        float ymin;
        float xmax;
        float ymax;
        float score;
        int classId;
    } DetectRect;
    
    static int input_w = 640;
    static int input_h = 640;
    static float objectThreshold = 0.35f;
    static float nmsThreshold = 0.40f;
    static int maxDet = 300;
    static std::once_flag paramsOnce;

    static void LoadPostprocessParams()
    {
        std::call_once(paramsOnce, [] {
            if (const char *value = getenv("YOLO_CONF")) {
                objectThreshold = static_cast<float>(atof(value));
            }
            if (const char *value = getenv("YOLO_NMS")) {
                nmsThreshold = static_cast<float>(atof(value));
            }
            if (const char *value = getenv("YOLO_MAX_DET")) {
                maxDet = std::max(1, atoi(value));
            }
            NN_LOG_INFO("YOLO postprocess params: conf=%.4f, nms=%.4f, max_det=%d",
                        objectThreshold, nmsThreshold, maxDet);
        });
    }
    // Maritime YOLO26 contract: three feature levels and five ordered classes.
    static int headNum = 3;
    static int class_num = 5;
    static int strides[3] = {8, 16, 32};
    static int mapSize[3][2] = {{80, 80}, {40, 40}, {20, 20}};

#define ZQ_MAX(a, b) ((a) > (b) ? (a) : (b))
#define ZQ_MIN(a, b) ((a) < (b) ? (a) : (b))
    
    float sigmoid(float x)
    {
        if (x < -80.0f) return 0.0f;
        if (x > 80.0f) return 1.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }

    static inline float IOU(float XMin1, float YMin1, float XMax1, float YMax1, float XMin2, float YMin2, float XMax2, float YMax2)
    {
        float Inter = 0;
        float Total = 0;
        float XMin = 0;
        float YMin = 0;
        float XMax = 0;
        float YMax = 0;
        float Area1 = 0;
        float Area2 = 0;
        float InterWidth = 0;
        float InterHeight = 0;

        XMin = ZQ_MAX(XMin1, XMin2);
        YMin = ZQ_MAX(YMin1, YMin2);
        XMax = ZQ_MIN(XMax1, XMax2);
        YMax = ZQ_MIN(YMax1, YMax2);

        InterWidth = XMax - XMin;
        InterHeight = YMax - YMin;

        InterWidth = (InterWidth >= 0) ? InterWidth : 0;
        InterHeight = (InterHeight >= 0) ? InterHeight : 0;

        Inter = InterWidth * InterHeight;
        Area1 = (XMax1 - XMin1) * (YMax1 - YMin1);
        Area2 = (XMax2 - XMin2) * (YMax2 - YMin2);
        Total = Area1 + Area2 - Inter;

        return float(Inter) / float(Total);
    }

    static float DeQnt2F32(int8_t qnt, int zp, float scale)
    {
        return ((float)qnt - (float)zp) * scale;
    }

    std::vector<float> GenerateMeshgrid()
    {
        std::vector<float> meshgrid;
        if (headNum == 0)
        {
            NN_LOG_ERROR("=== yolov8 Meshgrid Generate failed! ");
            exit(-1);
        }

        for (int index = 0; index < headNum; index++)
        {
            for (int i = 0; i < mapSize[index][0]; i++)
            {
                for (int j = 0; j < mapSize[index][1]; j++)
                {
                    meshgrid.push_back(float(j + 0.5));
                    meshgrid.push_back(float(i + 0.5));
                }
            }
        }
        return meshgrid;
    }
    
    // One independent table per output per worker. Store FP32 offsets before
    // adding grid coordinates to preserve the original rounding on ARM with FMA.
    template <bool Classification>
    struct QuantTable {
        std::array<float, 256> values{};
        int zp = 0;
        float scale = 0;
        bool valid = false;

        void update(int z, float s) {
            if (valid && z == zp && s == scale) return;
            zp = z;
            scale = s;
            for (int q = -128; q <= 127; ++q) {
                const float v = DeQnt2F32(static_cast<int8_t>(q), z, s);
                values[q + 128] = Classification ? sigmoid(v) : v;
            }
            valid = true;
        }
    };

    int GetConvDetectionResultInt8(int8_t **pBlob, std::vector<int> &qnt_zp,
                                   std::vector<float> &qnt_scale, std::vector<float> &DetectiontRects)
    {
        LoadPostprocessParams();
        if (!pBlob || qnt_zp.size() < 6 || qnt_scale.size() < 6) return -1;
        static const auto meshgrid = GenerateMeshgrid();
        static thread_local QuantTable<true> classes[3];
        static thread_local QuantTable<false> distances[3];
        int gridIndex = 0;
        std::vector<DetectRect> detectRects;
        for (int head = 0; head < headNum; ++head) {
            const int r = head * 2, c = r + 1;
            const int8_t *reg = pBlob[r], *cls = pBlob[c];
            if (!reg || !cls) return -1;
            auto &scores = classes[head];
            auto &offsets = distances[head];
            offsets.update(qnt_zp[r], qnt_scale[r]);
            scores.update(qnt_zp[c], qnt_scale[c]);
            const int cells = mapSize[head][0] * mapSize[head][1];
            for (int k = 0; k < cells; ++k, gridIndex += 2) {
                // Five NCHW class planes share a quantizer. Resolve ties in
                // original class order, only when a candidate passes the threshold.
                int best = cls[k];
                for (int label = 1; label < class_num; ++label)
                    best = std::max(best, int(cls[label * cells + k]));
                const float score = scores.values[best + 128];
                if (!(score > objectThreshold)) continue;
                int id = 0;
                while (id + 1 < class_num && cls[id * cells + k] != best) ++id;
                const float x = meshgrid[gridIndex], y = meshgrid[gridIndex + 1];
                auto offset = [&](int channel) {
                    return offsets.values[int(reg[channel * cells + k]) + 128];
                };
                const float stride = strides[head];
                const float xmin = std::max(0.f, (x - offset(0)) * stride);
                const float ymin = std::max(0.f, (y - offset(1)) * stride);
                const float xmax = std::min(float(input_w), (x + offset(2)) * stride);
                const float ymax = std::min(float(input_h), (y + offset(3)) * stride);
                detectRects.push_back({xmin / input_w, ymin / input_h, xmax / input_w,
                                       ymax / input_h, score, id});
            }
        }

        // 🌟 1. 置信度降序排序
        std::sort(detectRects.begin(), detectRects.end(), [](DetectRect &Rect1, DetectRect &Rect2) -> bool
                  { return (Rect1.score > Rect2.score); });

        // 🌟 2. NMS 抑制逻辑
        for (int i = 0; i < detectRects.size(); ++i)
        {
            if (detectRects[i].classId == -1) continue; // 已被抑制
            if ((int)DetectiontRects.size() / 6 >= maxDet) break;

            float xmin1 = detectRects[i].xmin;
            float ymin1 = detectRects[i].ymin;
            float xmax1 = detectRects[i].xmax;
            float ymax1 = detectRects[i].ymax;
            int classId = detectRects[i].classId;
            float score = detectRects[i].score;

            DetectiontRects.push_back(float(classId));
            DetectiontRects.push_back(float(score));
            DetectiontRects.push_back(float(xmin1));
            DetectiontRects.push_back(float(ymin1));
            DetectiontRects.push_back(float(xmax1));
            DetectiontRects.push_back(float(ymax1));

            // 抑制重叠框
            for (int j = i + 1; j < detectRects.size(); ++j)
            {
                if (classId == detectRects[j].classId && detectRects[j].classId != -1)
                {
                    float xmin2 = detectRects[j].xmin;
                    float ymin2 = detectRects[j].ymin;
                    float xmax2 = detectRects[j].xmax;
                    float ymax2 = detectRects[j].ymax;
                    float iou = IOU(xmin1, ymin1, xmax1, ymax1, xmin2, ymin2, xmax2, ymax2);
                    
                    if (iou > nmsThreshold)
                    {
                        detectRects[j].classId = -1; // 标记废弃
                    }
                }
            }
        }

        return 0;
    }
    
    // 浮点数 推理版本
    int GetConvDetectionResult(float **pBlob, std::vector<float> &DetectiontRects)
    {
        LoadPostprocessParams();
        static auto meshgrid = GenerateMeshgrid();
        int ret = 0;
        int gridIndex = -2;
        float xmin = 0, ymin = 0, xmax = 0, ymax = 0;
        float cls_val = 0;
        float cls_max = 0;
        int cls_index = 0;

        float locval = 0;
        std::vector<float> RegDFL;
        DetectRect temp;
        std::vector<DetectRect> detectRects;

        for (int index = 0; index < headNum; index++)
        {
            float *reg = (float *)pBlob[index * 2 + 0];
            float *cls = (float *)pBlob[index * 2 + 1];

            for (int h = 0; h < mapSize[index][0]; h++)
            {
                for (int w = 0; w < mapSize[index][1]; w++)
                {
                    gridIndex += 2;

                    if (1 == class_num)
                    {
                        cls_max = sigmoid(cls[0 * mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w]);
                        cls_index = 0;
                    }
                    else
                    {
                        for (int cl = 0; cl < class_num; cl++)
                        {
                            cls_val = cls[cl * mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w];
                            if (0 == cl)
                            {
                                cls_max = cls_val;
                                cls_index = cl;
                            }
                            else if (cls_val > cls_max)
                            {
                                cls_max = cls_val;
                                cls_index = cl;
                            }
                        }
                        cls_max = sigmoid(cls_max);
                    }

                    if (cls_max > objectThreshold)
                    {
                        RegDFL.clear();
                        for (int lc = 0; lc < 4; lc++)
                        {
                            locval = reg[lc * mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w];
                            RegDFL.push_back(locval);
                        }

                        xmin = (meshgrid[gridIndex + 0] - RegDFL[0]) * strides[index];
                        ymin = (meshgrid[gridIndex + 1] - RegDFL[1]) * strides[index];
                        xmax = (meshgrid[gridIndex + 0] + RegDFL[2]) * strides[index];
                        ymax = (meshgrid[gridIndex + 1] + RegDFL[3]) * strides[index];

                        xmin = xmin > 0 ? xmin : 0;
                        ymin = ymin > 0 ? ymin : 0;
                        xmax = xmax < input_w ? xmax : input_w;
                        ymax = ymax < input_h ? ymax : input_h;

                        if (xmin >= 0 && ymin >= 0 && xmax <= input_w && ymax <= input_h)
                        {
                            temp.xmin = xmin / input_w;
                            temp.ymin = ymin / input_h;
                            temp.xmax = xmax / input_w;
                            temp.ymax = ymax / input_h;
                            temp.classId = cls_index;
                            temp.score = cls_max;
                            detectRects.push_back(temp);
                        }
                    }
                }
            }
        }

        // 🌟 1. 置信度降序排序
        std::sort(detectRects.begin(), detectRects.end(), [](DetectRect &Rect1, DetectRect &Rect2) -> bool
                  { return (Rect1.score > Rect2.score); });

        // 🌟 2. NMS 抑制逻辑
        for (int i = 0; i < detectRects.size(); ++i)
        {
            if (detectRects[i].classId == -1) continue;
            if ((int)DetectiontRects.size() / 6 >= maxDet) break;

            float xmin1 = detectRects[i].xmin;
            float ymin1 = detectRects[i].ymin;
            float xmax1 = detectRects[i].xmax;
            float ymax1 = detectRects[i].ymax;
            int classId = detectRects[i].classId;
            float score = detectRects[i].score;

            DetectiontRects.push_back(float(classId));
            DetectiontRects.push_back(float(score));
            DetectiontRects.push_back(float(xmin1));
            DetectiontRects.push_back(float(ymin1));
            DetectiontRects.push_back(float(xmax1));
            DetectiontRects.push_back(float(ymax1));

            // 抑制重叠框
            for (int j = i + 1; j < detectRects.size(); ++j)
            {
                if (classId == detectRects[j].classId && detectRects[j].classId != -1)
                {
                    float xmin2 = detectRects[j].xmin;
                    float ymin2 = detectRects[j].ymin;
                    float xmax2 = detectRects[j].xmax;
                    float ymax2 = detectRects[j].ymax;
                    float iou = IOU(xmin1, ymin1, xmax1, ymax1, xmin2, ymin2, xmax2, ymax2);
                    
                    if (iou > nmsThreshold)
                    {
                        detectRects[j].classId = -1;
                    }
                }
            }
        }

        return ret;
    }

    // int8 版本 (end2end 单输出结构)
    int GetConvDetectionResultInt8Original(int8_t **pBlob, std::vector<int> &qnt_zp, std::vector<float> &qnt_scale,
                                   std::vector<float> &DetectiontRects)
    {
        LoadPostprocessParams();
        int ret = 0;
        float xmin = 0, ymin = 0, xmax = 0, ymax = 0;
        float cls_max = 0;
        int cls_index = 0;

        int quant_zp = qnt_zp[0];
        float quant_scale = qnt_scale[0];

        std::vector<DetectRect> detectRects;
        int8_t *result = (int8_t *)pBlob[0];

        for(int i=0; i<300 ; i++)
        {
            xmin = DeQnt2F32(result[i*6+0],quant_zp,quant_scale);
            ymin = DeQnt2F32(result[i*6+1],quant_zp,quant_scale);
            xmax = DeQnt2F32(result[i*6+2],quant_zp,quant_scale);
            ymax = DeQnt2F32(result[i*6+3],quant_zp,quant_scale);
            cls_max = DeQnt2F32(result[i*6+4],quant_zp,quant_scale);
            cls_index = result[i*6 + 5];

            if (cls_max > objectThreshold && xmin >= 0 && ymin >= 0 && xmax <= input_w && ymax <= input_h)
            {
                DetectRect temp;
                temp.xmin = xmin / input_w;
                temp.ymin = ymin / input_h;
                temp.xmax = xmax / input_w;
                temp.ymax = ymax / input_h;
                temp.classId = cls_index;
                temp.score = cls_max;
                detectRects.push_back(temp);
            }
        }

        std::sort(detectRects.begin(), detectRects.end(), [](DetectRect &Rect1, DetectRect &Rect2) -> bool
                  { return (Rect1.score > Rect2.score); });

        for (int i = 0; i < detectRects.size(); ++i)
        {
            if (detectRects[i].classId == -1) continue;
            if ((int)DetectiontRects.size() / 6 >= maxDet) break;

            float xmin1 = detectRects[i].xmin;
            float ymin1 = detectRects[i].ymin;
            float xmax1 = detectRects[i].xmax;
            float ymax1 = detectRects[i].ymax;
            int classId = detectRects[i].classId;
            float score = detectRects[i].score;

            DetectiontRects.push_back(float(classId));
            DetectiontRects.push_back(float(score));
            DetectiontRects.push_back(float(xmin1));
            DetectiontRects.push_back(float(ymin1));
            DetectiontRects.push_back(float(xmax1));
            DetectiontRects.push_back(float(ymax1));

            for (int j = i + 1; j < detectRects.size(); ++j)
            {
                if (classId == detectRects[j].classId && detectRects[j].classId != -1)
                {
                    float xmin2 = detectRects[j].xmin;
                    float ymin2 = detectRects[j].ymin;
                    float xmax2 = detectRects[j].xmax;
                    float ymax2 = detectRects[j].ymax;
                    float iou = IOU(xmin1, ymin1, xmax1, ymax1, xmin2, ymin2, xmax2, ymax2);
                    if (iou > nmsThreshold)
                    {
                        detectRects[j].classId = -1;
                    }
                }
            }
        }
        return ret;
    }

    // 浮点数版本 (end2end 单输出结构)
    int GetConvDetectionResultOriginal(float **pBlob, std::vector<float> &DetectiontRects)
    {
        LoadPostprocessParams();
        int ret = 0;
        float xmin = 0, ymin = 0, xmax = 0, ymax = 0;
        float cls_max = 0;
        int cls_index = 0;

        float *result = (float *)pBlob[0];
        std::vector<DetectRect> detectRects;

        for(int i=0; i<300 ; i++)
        {
            xmin = result[i*6+0];
            ymin = result[i*6+1];
            xmax = result[i*6+2];
            ymax = result[i*6+3];
            cls_max = result[i*6+4];
            cls_index = result[i*6 + 5] / 1;
        
            xmin = xmin > 0 ? xmin : 0;
            ymin = ymin > 0 ? ymin : 0;
            xmax = xmax < input_w ? xmax : input_w;
            ymax = ymax < input_h ? ymax : input_h;

            if (cls_max > objectThreshold && xmin >= 0 && ymin >= 0 && xmax <= input_w && ymax <= input_h)
            {
                DetectRect temp;
                temp.xmin = xmin / input_w;
                temp.ymin = ymin / input_h;
                temp.xmax = xmax / input_w;
                temp.ymax = ymax / input_h;
                temp.classId = cls_index;
                temp.score = cls_max;
                detectRects.push_back(temp);
            }
        }

        std::sort(detectRects.begin(), detectRects.end(), [](DetectRect &Rect1, DetectRect &Rect2) -> bool
                  { return (Rect1.score > Rect2.score); });

        for (int i = 0; i < detectRects.size(); ++i)
        {
            if (detectRects[i].classId == -1) continue;
            if ((int)DetectiontRects.size() / 6 >= maxDet) break;

            float xmin1 = detectRects[i].xmin;
            float ymin1 = detectRects[i].ymin;
            float xmax1 = detectRects[i].xmax;
            float ymax1 = detectRects[i].ymax;
            int classId = detectRects[i].classId;
            float score = detectRects[i].score;

            DetectiontRects.push_back(float(classId));
            DetectiontRects.push_back(float(score));
            DetectiontRects.push_back(float(xmin1));
            DetectiontRects.push_back(float(ymin1));
            DetectiontRects.push_back(float(xmax1));
            DetectiontRects.push_back(float(ymax1));

            for (int j = i + 1; j < detectRects.size(); ++j)
            {
                if (classId == detectRects[j].classId && detectRects[j].classId != -1)
                {
                    float xmin2 = detectRects[j].xmin;
                    float ymin2 = detectRects[j].ymin;
                    float xmax2 = detectRects[j].xmax;
                    float ymax2 = detectRects[j].ymax;
                    float iou = IOU(xmin1, ymin1, xmax1, ymax1, xmin2, ymin2, xmax2, ymax2);
                    if (iou > nmsThreshold)
                    {
                        detectRects[j].classId = -1;
                    }
                }
            }
        }
        return ret;
    }
}
