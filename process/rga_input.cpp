#include "rga_input.h"
#include "utils/logging.h"
#ifdef YOLO_RGA
#include <im2d.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <cerrno>

static bool syncCpu(int fd, uint64_t flags) {
    dma_buf_sync sync{flags | DMA_BUF_SYNC_WRITE};
    int rc;
    do { rc = ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync); }
    while (rc < 0 && (errno == EINTR || errno == EAGAIN));
    return rc == 0;
}
#endif

bool syncRgbWrite(int fd, bool begin) {
#ifdef YOLO_RGA
    return syncCpu(fd, begin ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END);
#else
    (void)fd;
    (void)begin;
    return false;
#endif
}

bool resizeToRgb(const VideoFrame &frame, const InputBuffer &dst, int side, cv::Rect &roi) {
#ifdef YOLO_RGA
    const int w = frame.size().width, h = frame.size().height;
    if (w <= 0 || h <= 0 || dst.fd < 0 || dst.stride < side) return false;
    rga_buffer_t src{};
    if (frame.fd >= 0) {
        if (!frame.owner || frame.hstride < w || frame.vstride < h) return false;
        src = wrapbuffer_fd_t(frame.fd, w, h, frame.hstride, frame.vstride, RK_FORMAT_YCbCr_420_SP);
    } else if (!frame.nv12.empty()) {
        if (frame.nv12.type() != CV_8UC1 || !frame.nv12.isContinuous() ||
            frame.nv12.cols != w || frame.nv12.rows != h + h / 2) return false;
        src = wrapbuffer_virtualaddr_t(frame.nv12.data, w, h, w, h, RK_FORMAT_YCbCr_420_SP);
    } else {
        if (frame.bgr.type() != CV_8UC3 || !frame.bgr.isContinuous()) return false;
        src = wrapbuffer_virtualaddr_t(frame.bgr.data, w, h, w, h, RK_FORMAT_BGR_888);
    }
    auto out = wrapbuffer_fd_t(dst.fd, side, side, dst.stride, side, RK_FORMAT_RGB_888);
    const double scale = double(side) / std::max(w, h);
    const int rw = cvRound(w * scale), rh = cvRound(h * scale);
    if (rw <= 0 || rh <= 0) return false;
    im_rect from{0, 0, w, h}, to{(side-rw)/2, (side-rh)/2, rw, rh};
    roi = {to.x, to.y, rw, rh};
    IM_STATUS rc = imcheck_t(src, out, {}, from, to, {}, 0);
    if (rc == IM_STATUS_NOERROR) {
        // RGA2 color fill cannot address some >4 GiB RKNN allocations.
        // Clear only the bands on the CPU, with explicit DMA-BUF ownership sync.
        if (rw < side || rh < side) {
            if (!dst.mapped || !syncCpu(dst.fd, DMA_BUF_SYNC_START)) return false;
            auto *bytes = static_cast<unsigned char *>(dst.mapped);
            for (int y = 0; y < side; ++y) {
                auto *row = bytes + y * dst.stride * 3;
                if (y < to.y || y >= to.y + rh) {
                    memset(row, 0, side * 3);
                } else if (rw < side) {
                    memset(row, 0, to.x * 3);
                    memset(row + (to.x + rw) * 3, 0, (side - to.x - rw) * 3);
                }
            }
            if (!syncCpu(dst.fd, DMA_BUF_SYNC_END)) return false;
        }
        im_opt_t opt{};
        opt.core = IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1;
        rc = improcess(src, out, {}, from, to, {}, -1, nullptr, &opt, IM_SYNC);
        if (rc == IM_STATUS_SUCCESS) return true;
    }
    NN_LOG_ERROR("RGA %dx%d -> %dx%d failed: %s", w, h, rw, rh, imStrError_t(rc));
#else
    (void)frame; (void)dst; (void)side; (void)roi;
    NN_LOG_ERROR("Rebuild with YOLO_RGA=ON");
#endif
    return false;
}
