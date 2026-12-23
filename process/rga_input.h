#pragma once
#include "types/video_frame.h"

// Scope all CPU writes to a shared input with DMA_BUF_IOCTL_SYNC.
bool syncRgbWrite(int fd, bool begin);

// Write into the RKNN allocation. The caller keeps both owners alive until return.
bool resizeToRgb(const VideoFrame &frame, const InputBuffer &dst, int side, cv::Rect &roi);
