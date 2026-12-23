#include "rkmedia/v4l2_capture.h"
#include <array>
#include <iostream>
#define REQUIRE(c) do { if (!(c)) throw std::runtime_error(#c); } while (0)

// In-memory camera with 2 padded rows, 2 buffers and immediate overwrite at QBUF.
struct FakeCamera {
    std::array<unsigned char, 24> pixels{};
    bool badFormat=false, shortFrame=false, wouldBlock=false, started=false, closed=false;
    int queues=0, maps=0, seq=0;
    int openDevice(const char *) { return 42; }
    void closeDevice(int) { closed = true; }
    void *map(int, const v4l2_buffer &) { ++maps; return pixels.data(); }
    void unmap(void *, size_t) { --maps; }
    int wait(int, int) { return 1; }
    int control(int, unsigned long cmd, void *arg) {
        auto *b = static_cast<v4l2_buffer*>(arg);
        switch (cmd) {
        case VIDIOC_QUERYCAP:
            static_cast<v4l2_capability*>(arg)->capabilities =
                V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING;
            break;
        case VIDIOC_S_FMT: {
            auto &p = static_cast<v4l2_format*>(arg)->fmt.pix;
            p.width=4; p.height=2; p.bytesperline=12;
            if (badFormat) p.pixelformat=V4L2_PIX_FMT_MJPEG;
            break;
        }
        case VIDIOC_S_PARM: break;
        case VIDIOC_G_PARM:
            static_cast<v4l2_streamparm*>(arg)->parm.capture.timeperframe = {1,30};
            break;
        case VIDIOC_REQBUFS: static_cast<v4l2_requestbuffers*>(arg)->count=2; break;
        case VIDIOC_QUERYBUF: b->length=pixels.size(); break;
        case VIDIOC_QBUF: ++queues; pixels.fill(0); break;
        case VIDIOC_STREAMON: started=true; break;
        case VIDIOC_STREAMOFF: started=false; break;
        case VIDIOC_DQBUF:
            if (wouldBlock) { errno=EAGAIN; return -1; }
            b->index=seq%2;
            b->sequence=seq++;
            b->bytesused=shortFrame?8:pixels.size();
            for (int y : {0,12}) for (int x=0;x<8;x+=2) {
                pixels[y+x]=235; pixels[y+x+1]=128;
            }
            break;
        default: errno=EINVAL; return -1;
        }
        return 0;
    }
};

int main() {
    FakeCamera io;
    {
        V4L2Capture<FakeCamera> cam(io);
        cam.start("mock",640,480);
        REQUIRE(io.started && io.maps==2 && io.queues==2);
        cv::Mat out;
        uint32_t seq;
        io.wouldBlock=true;
        REQUIRE(cam.read(&out,seq)==CaptureStatus::Idle && io.queues==2);
        io.wouldBlock=false;
        REQUIRE(cam.read(&out,seq)==CaptureStatus::Frame && seq==0);
        REQUIRE(out.rows==2 && out.cols==4 && cv::countNonZero(out.reshape(1)!=255)==0);
        REQUIRE(io.pixels.front()==0 && io.queues==3);
        REQUIRE(cam.read(nullptr,seq)==CaptureStatus::Full && io.queues==4);
        io.shortFrame=true;
        REQUIRE(cam.read(&out,seq)==CaptureStatus::Damaged && io.queues==5);
    }
    REQUIRE(io.closed && !io.started && io.maps==0);
    FakeCamera rate;
    bool refused = false;
    try {
        V4L2Capture<FakeCamera> cam(rate);
        cam.start("mock",4,2,25);
    } catch (const std::runtime_error &) { refused = true; }
    REQUIRE(refused && rate.closed && rate.maps==0);
    FakeCamera valid;
    {
        V4L2Capture<FakeCamera> cam(valid);
        cam.start("mock",4,2,30);
        REQUIRE(valid.started);
    }
    FakeCamera mjpeg;
    mjpeg.badFormat=true;
    bool rejected=false;
    try {
        V4L2Capture<FakeCamera> cam(mjpeg);
        cam.start("mock",640,480);
    } catch (const std::runtime_error &) { rejected=true; }
    REQUIRE(rejected && mjpeg.closed && mjpeg.maps==0);
    std::cout << "PASS mock V4L2 negotiation, stride, QBUF overwrite, EAGAIN, drop-new, short buffer, cleanup, MJPEG rejection\n";
}
