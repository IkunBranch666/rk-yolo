#pragma once
#include "types/video_frame.h"
#include <string>

// Local H.264, complete access units after FFmpeg bitstream filtering.
class MppReader {
public:
    MppReader();
    ~MppReader();
    bool open(const std::string &path);
    // 1 = frame, 0 = EOS, -1 = stream/decode error
    int read(VideoFrame &frame, bool copy = false);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
