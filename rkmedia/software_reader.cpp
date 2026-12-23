#include "software_reader.h"
#include <cstring>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
}

struct SoftwareReader::Impl {
    AVFormatContext *format = nullptr;
    AVCodecContext *codec = nullptr;
    AVPacket *packet = av_packet_alloc();
    AVFrame *frame = av_frame_alloc();
    int stream = -1;
    bool draining = false;
    ~Impl() {
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        avformat_close_input(&format);
    }
};

SoftwareReader::SoftwareReader() : impl_(new Impl) {}
SoftwareReader::~SoftwareReader() = default;

bool SoftwareReader::open(const std::string &path) {
    auto &s = *impl_;
    if (!s.packet || !s.frame || avformat_open_input(&s.format, path.c_str(), nullptr, nullptr) < 0 ||
        avformat_find_stream_info(s.format, nullptr) < 0) return false;
    s.stream = av_find_best_stream(s.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (s.stream < 0) return false;
    auto *par = s.format->streams[s.stream]->codecpar;
    auto *decoder = avcodec_find_decoder_by_name("h264");
    if (!decoder || par->codec_id != AV_CODEC_ID_H264) return false;
    s.codec = avcodec_alloc_context3(decoder);
    return s.codec && avcodec_parameters_to_context(s.codec, par) >= 0 &&
           avcodec_open2(s.codec, decoder, nullptr) >= 0;
}

int SoftwareReader::read(VideoFrame &out) {
    auto &s = *impl_;
    out = VideoFrame{};
    for (;;) {
        int rc = avcodec_receive_frame(s.codec, s.frame);
        if (!rc) break;
        if (rc == AVERROR_EOF) return 0;
        if (rc != AVERROR(EAGAIN) || s.draining) return -1;
        do {
            av_packet_unref(s.packet);
            rc = av_read_frame(s.format, s.packet);
        } while (rc == 0 && s.packet->stream_index != s.stream);
        if (rc == AVERROR_EOF) s.draining = true;
        else if (rc < 0) return -1;
        if (avcodec_send_packet(s.codec, s.draining ? nullptr : s.packet) < 0) return -1;
    }
    const AVFrame &f = *s.frame;
    const int w = f.width, h = f.height;
    if (w <= 0 || h <= 0 || ((w | h) & 1) || f.format != AV_PIX_FMT_YUV420P ||
        f.decode_error_flags || (f.flags & AV_FRAME_FLAG_CORRUPT)) return -1;
    out.width = out.hstride = w;
    out.height = out.vstride = h;
    out.nv12.create(h + h / 2, w, CV_8UC1);
    for (int y = 0; y < h; ++y)
        memcpy(out.nv12.ptr(y), f.data[0] + y * f.linesize[0], w);
    for (int y = 0; y < h / 2; ++y) {
        const auto *u = f.data[1] + y * f.linesize[1];
        const auto *v = f.data[2] + y * f.linesize[2];
        auto *dst = out.nv12.ptr(h + y);
        for (int x = 0; x < w / 2; ++x) {
            dst[2*x] = u[x];
            dst[2*x+1] = v[x];
        }
    }
    av_frame_unref(s.frame);
    return 1;
}
