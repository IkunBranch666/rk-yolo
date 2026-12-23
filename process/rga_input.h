#pragma once
#include "types/video_frame.h"

// Write into the RKNN allocation. The caller keeps both owners alive until return.
bool resizeToRgb(const VideoFrame &frame, const InputBuffer &dst, int side, cv::Rect &roi);
