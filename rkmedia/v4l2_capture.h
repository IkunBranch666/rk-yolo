#pragma once
#include <opencv2/imgproc.hpp>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <system_error>
#include <vector>

// Kept injectable so the exact queue state machine can be exercised without a sensor.
struct CameraIO {
    int openDevice(const char *path) { return ::open(path, O_RDWR|O_NONBLOCK|O_CLOEXEC); }
    void closeDevice(int fd) { ::close(fd); }
    int control(int fd, unsigned long cmd, void *arg) { return ::ioctl(fd, cmd, arg); }
    void *map(int fd, const v4l2_buffer &b) {
        return ::mmap(nullptr, b.length, PROT_READ|PROT_WRITE, MAP_SHARED, fd, b.m.offset);
    }
    void unmap(void *ptr, size_t length) { ::munmap(ptr, length); }
    int wait(int fd, int timeout) {
        pollfd p{fd, POLLIN, 0};
        int ret = ::poll(&p, 1, timeout);
        if (ret > 0 && (p.revents & (POLLHUP|POLLNVAL|POLLERR))) {
            errno = EIO;
            return -1;
        }
        return ret;
    }
};

enum class CaptureStatus { Idle, Frame, Full, Damaged };

template<class IO = CameraIO>
class V4L2Capture {
    struct Region { void *ptr; size_t length; };
    IO &io;
    int fd = -1;
    std::vector<Region> regions;
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    bool streaming = false;
    v4l2_pix_format pix{};

    bool call(unsigned long request, void *arg) {
        int ret;
        do { ret = io.control(fd, request, arg); } while (ret < 0 && errno == EINTR);
        return ret == 0;
    }
    static void fail(const char *what) { throw std::system_error(errno, std::generic_category(), what); }
    void queue(uint32_t index) {
        v4l2_buffer b{};
        b.type = type;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = index;
        if (!call(VIDIOC_QBUF, &b)) fail("QBUF");
    }
public:
    explicit V4L2Capture(IO &device) : io(device) {}
    V4L2Capture(const V4L2Capture &) = delete;
    V4L2Capture &operator=(const V4L2Capture &) = delete;
    ~V4L2Capture() {
        if (streaming) call(VIDIOC_STREAMOFF, &type);
        for (auto &r : regions) io.unmap(r.ptr, r.length);
        if (fd >= 0) io.closeDevice(fd);
    }

    void start(const char *path, unsigned width, unsigned height, unsigned fps = 0) {
        if (fd >= 0) throw std::logic_error("capture already started");
        fd = io.openDevice(path);
        if (fd < 0) fail("open camera");
        v4l2_capability cap{};
        if (!call(VIDIOC_QUERYCAP, &cap)) fail("QUERYCAP");
        auto caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
        if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING))
            throw std::runtime_error("need single-plane streaming capture");
        v4l2_format fmt{};
        fmt.type = type;
        fmt.fmt.pix.width = width;
        fmt.fmt.pix.height = height;
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
        fmt.fmt.pix.field = V4L2_FIELD_NONE;
        if (!call(VIDIOC_S_FMT, &fmt)) fail("S_FMT");
        pix = fmt.fmt.pix;  // actual negotiated values, including line padding
        if (pix.pixelformat != V4L2_PIX_FMT_YUYV || !pix.width || (pix.width % 2) ||
            !pix.height || pix.width > 16384 || pix.height > 16384 ||
            pix.bytesperline < pix.width * 2 || pix.field != V4L2_FIELD_NONE)
            throw std::runtime_error("need progressive packed YUYV, even width and valid stride");
        if (fps) {
            v4l2_streamparm param{};
            param.type = type;
            param.parm.capture.timeperframe = {1, fps};
            if (!call(VIDIOC_S_PARM, &param)) fail("S_PARM");
            if (!call(VIDIOC_G_PARM, &param)) fail("G_PARM");
            const auto t = param.parm.capture.timeperframe;
            if (!t.numerator || uint64_t(t.numerator) * fps != t.denominator ||
                pix.width != width || pix.height != height)
                throw std::runtime_error("camera did not negotiate requested dimensions/fps");
        }
        v4l2_requestbuffers req{};
        req.type = type;
        req.memory = V4L2_MEMORY_MMAP;
        req.count = 4;
        if (!call(VIDIOC_REQBUFS, &req)) fail("REQBUFS");
        if (req.count < 2) throw std::runtime_error("insufficient capture buffers");
        regions.reserve(req.count);
        for (unsigned i = 0; i < req.count; ++i) {
            v4l2_buffer b{};
            b.type = type;
            b.memory = req.memory;
            b.index = i;
            if (!call(VIDIOC_QUERYBUF, &b)) fail("QUERYBUF");
            void *p = io.map(fd, b);
            if (p == MAP_FAILED) fail("mmap");
            regions.push_back({p, b.length});
            queue(i);
        }
        if (!call(VIDIOC_STREAMON, &type)) fail("STREAMON");
        streaming = true;
        printf("V4L2 YUYV %ux%u stride=%u buffers=%u\n", pix.width, pix.height,
               pix.bytesperline, req.count);
    }

    // Null output means the application is full. Discard this frame before
    // assigning a task ID, but always give the camera its buffer back.
    CaptureStatus read(cv::Mat *output, uint32_t &sequence, int timeoutMs = 2) {
        int rc = io.wait(fd, timeoutMs);
        if (rc == 0 || (rc < 0 && errno == EINTR)) return CaptureStatus::Idle;
        if (rc < 0) fail("poll");
        v4l2_buffer b{};
        b.type = type;
        b.memory = V4L2_MEMORY_MMAP;
        if (!call(VIDIOC_DQBUF, &b)) {
            if (errno == EAGAIN) return CaptureStatus::Idle;
            fail("DQBUF");
        }
        sequence = b.sequence;
        if (b.index >= regions.size()) throw std::runtime_error("invalid buffer index");
        const auto &region = regions[b.index];
        const size_t required = size_t(pix.height - 1) * pix.bytesperline + pix.width * 2;
        auto state = CaptureStatus::Full;
        if ((b.flags & V4L2_BUF_FLAG_ERROR) || b.bytesused < required || b.bytesused > region.length) {
            state = CaptureStatus::Damaged;
        } else if (output) {
            // The converted Mat owns its pixels after QBUF. The YUYV view must never escape.
            cv::Mat view(pix.height, pix.width, CV_8UC2, region.ptr, pix.bytesperline);
            cv::cvtColor(view, *output, cv::COLOR_YUV2BGR_YUY2);
            state = CaptureStatus::Frame;
        }
        queue(b.index);
        return state;
    }
};
