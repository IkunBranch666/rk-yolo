// Compare the software control with ffmpeg -pix_fmt nv12 -f rawvideo externally.
#include "rkmedia/software_reader.h"
#include <cstdio>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    SoftwareReader reader;
    if (!reader.open(argv[1])) return 3;
    VideoFrame f;
    for (;;) {
        const int n = reader.read(f);
        if (!n) return 0;
        if (n < 0 || f.nv12.empty() || !f.nv12.isContinuous() || f.fd >= 0 ||
            f.size() != cv::Size(f.nv12.cols, f.nv12.rows * 2 / 3)) return 4;
        if (fwrite(f.nv12.data, 1, f.nv12.total(), stdout) != f.nv12.total()) return 5;
    }
}
