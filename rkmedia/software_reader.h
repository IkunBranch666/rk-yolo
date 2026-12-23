#pragma once
#include "types/video_frame.h"
#include <string>

// Software H.264 reference. Like MPP-copy, delivers compact NV12 to RGA.
class SoftwareReader {
public:
    SoftwareReader();
    ~SoftwareReader();
    bool open(const std::string &path);
    int read(VideoFrame &frame);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
