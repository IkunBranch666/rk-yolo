#include "mpp_reader.h"
#include "utils/logging.h"
#include <thread>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <cerrno>
#include <cstring>

static bool syncRead(int fd, uint64_t phase) {
    dma_buf_sync sync{phase | DMA_BUF_SYNC_READ};
    int rc;
    do { rc = ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync); }
    while (rc < 0 && (errno == EINTR || errno == EAGAIN));
    return rc == 0;
}
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/bsf.h>
#include <rockchip/rk_mpi.h>
}

struct MppReader::Impl {
    AVFormatContext *format = nullptr;
    AVBSFContext *filter = nullptr;
    AVPacket *packet = av_packet_alloc();
    int stream = -1;
    MppCtx ctx = nullptr;
    MppApi *api = nullptr;
    MppPacket pending = nullptr;
    bool flushing = false, eosSent = false, ended = false;
    unsigned char dummy = 0;
    int width = 0, height = 0;

    ~Impl() {
        if (pending) mpp_packet_deinit(&pending);
        if (ctx) mpp_destroy(ctx);
        av_packet_free(&packet);
        av_bsf_free(&filter);
        avformat_close_input(&format);
    }

    // h264_mp4toannexb outputs start codes and SPS/PPS; demuxing alone is
    // insufficient for length-prefixed AVC. Keep the AVPacket until MPP accepts it.
    bool preparePacket() {
        for (;;) {
            int rc = av_bsf_receive_packet(filter, packet);
            if (rc == AVERROR_EOF) {
                if (mpp_packet_init(&pending, &dummy, 1) != MPP_OK) return false;
                mpp_packet_set_length(pending, 0);
                mpp_packet_set_eos(pending);
                return true;
            }
            if (rc == 0) {
                if (mpp_packet_init(&pending, packet->data, packet->size) != MPP_OK)
                    return false;
                mpp_packet_set_pts(pending, packet->pts);
                return true;
            }
            if (rc != AVERROR(EAGAIN) || flushing) return false;
            for (;;) {
                rc = av_read_frame(format, packet);
                if (rc == AVERROR_EOF) {
                    flushing = true;
                    if (av_bsf_send_packet(filter, nullptr) < 0) return false;
                    break;
                }
                if (rc < 0) return false;
                if (packet->stream_index == stream) {
                    if (av_bsf_send_packet(filter, packet) < 0) return false;
                    break;
                }
                av_packet_unref(packet);
            }
        }
    }
};

MppReader::MppReader() : impl_(new Impl) {}
MppReader::~MppReader() = default;

bool MppReader::open(const std::string &path) {
    auto &s = *impl_;
    if (!s.packet || avformat_open_input(&s.format, path.c_str(), nullptr, nullptr) < 0 ||
        avformat_find_stream_info(s.format, nullptr) < 0) return false;
    s.stream = av_find_best_stream(s.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (s.stream < 0) return false;
    auto *video = s.format->streams[s.stream];
    auto *bsf = av_bsf_get_by_name("h264_mp4toannexb");
    if (video->codecpar->codec_id != AV_CODEC_ID_H264 || !bsf ||
        av_bsf_alloc(bsf, &s.filter) < 0 ||
        avcodec_parameters_copy(s.filter->par_in, video->codecpar) < 0) return false;
    s.filter->time_base_in = video->time_base;
    if (av_bsf_init(s.filter) < 0 || mpp_create(&s.ctx, &s.api) != MPP_OK ||
        mpp_init(s.ctx, MPP_CTX_DEC, MPP_VIDEO_CodingAVC) != MPP_OK) return false;
    RK_S64 timeout = MPP_POLL_NON_BLOCK;
    return s.api->control(s.ctx, MPP_SET_OUTPUT_TIMEOUT, &timeout) == MPP_OK;
}

int MppReader::read(VideoFrame &out, bool copy) {
    auto &s = *impl_;
    out = VideoFrame{};
    if (s.ended) return 0;
    const auto deadline = FrameClock::now() + std::chrono::seconds(5);
    while (FrameClock::now() < deadline) {
        MppFrame f = nullptr;
        auto rc = s.api->decode_get_frame(s.ctx, &f);
        if (rc != MPP_OK && rc != MPP_ERR_TIMEOUT) return -1;
        if (f) {
            std::shared_ptr<void> owner(f, [](void *raw) {
                MppFrame held = raw;
                mpp_frame_deinit(&held);
            });
            if (mpp_frame_get_info_change(f)) {
                // Internal buffer mode. Do not accept a mid-stream size change.
                int w = mpp_frame_get_width(f), h = mpp_frame_get_height(f);
                if (s.width && (w != s.width || h != s.height)) return -1;
                s.width = w;
                s.height = h;
                NN_LOG_INFO("MPP H264 %dx%d stride=%ux%u fmt=%d", w, h,
                            mpp_frame_get_hor_stride(f), mpp_frame_get_ver_stride(f),
                            int(mpp_frame_get_fmt(f)));
                if (s.api->control(s.ctx, MPP_DEC_SET_INFO_CHANGE_READY, nullptr) != MPP_OK)
                    return -1;
                continue;
            }
            s.ended = mpp_frame_get_eos(f);
            auto buffer = mpp_frame_get_buffer(f);
            if (mpp_frame_get_errinfo(f) || mpp_frame_get_discard(f)) return -1;
            if (!buffer) return s.ended ? 0 : -1;
            if (mpp_frame_get_fmt(f) != MPP_FMT_YUV420SP ||
                mpp_buffer_get_offset(buffer) != 0) return -1;
            out.fd = mpp_buffer_get_fd(buffer);
            out.width = mpp_frame_get_width(f);
            out.height = mpp_frame_get_height(f);
            out.hstride = mpp_frame_get_hor_stride(f);
            out.vstride = mpp_frame_get_ver_stride(f);
            if (out.fd < 0 || out.width <= 0 || out.height <= 0 ||
                ((out.width | out.height) & 1) || out.hstride < out.width ||
                out.vstride < out.height) return -1;
            if (!copy) {
                out.owner = std::move(owner);
                return 1;
            }
            // Compact only the valid rows. The UV plane starts at vstride, not height.
            const int w = out.width, h = out.height;
            const size_t pitch = out.hstride, uv = pitch * out.vstride;
            if (uv + pitch * (h / 2) > mpp_buffer_get_size(buffer)) return -1;
            const auto *p = static_cast<const unsigned char *>(mpp_buffer_get_ptr(buffer));
            out.nv12.create(h + h / 2, w, CV_8UC1);
            if (!p || !syncRead(out.fd, DMA_BUF_SYNC_START)) return -1;
            for (int y = 0; y < h; ++y)
                memcpy(out.nv12.ptr(y), p + y * pitch, w);
            for (int y = 0; y < h / 2; ++y)
                memcpy(out.nv12.ptr(h + y), p + uv + y * pitch, w);
            if (!syncRead(out.fd, DMA_BUF_SYNC_END)) return -1;
            out.fd = -1;
            out.hstride = w;
            out.vstride = h;
            return 1;
        }
        if (!s.eosSent) {
            if (!s.pending && !s.preparePacket()) return -1;
            if (s.api->decode_put_packet(s.ctx, s.pending) == MPP_OK) {
                s.eosSent = mpp_packet_get_eos(s.pending);
                mpp_packet_deinit(&s.pending);
                av_packet_unref(s.packet);
                continue;
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    NN_LOG_ERROR("MPP timeout waiting for a decoded frame or EOS");
    return -1;
}
