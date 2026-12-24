// CPU-only regression and stage timing. No RKNN execution or video decoding.
#include "process/preprocess_v26.h"
#include "process/postprocess_v26.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <numeric>
#include <iomanip>
#include <random>
#include <cstring>
#include <cmath>

namespace baseline {
int GetConvDetectionResultInt8(int8_t **, std::vector<int>&, std::vector<float>&, std::vector<float>&);
}
using Clock = std::chrono::steady_clock;
using namespace std;
void check(bool condition, const char *why) {
    if (!condition) throw runtime_error(why);
}

struct Fixture {
    vector<int> zp{-99,118,-119,121,-128,127};
    vector<float> scale{.031533f,.219371f,.044361f,.431986f,.008483f,.296273f};
    array<vector<int8_t>,6> tensors;
    int8_t *data[6]{};
    void fill(mt19937 &rng, int hits) {
        for (int h=0, cells=6400; h<3; ++h, cells/=4) {
            auto &r=tensors[h*2], &c=tensors[h*2+1];
            r.resize(cells*4); c.resize(cells*5);
            for (auto &v:r) v=int(rng()%64);
            for (auto &v:c) v=-128+int(rng()%180);
            for (int i=0;i<hits;++i) c[rng()%c.size()]=127;
            data[h*2]=r.data(); data[h*2+1]=c.data();
        }
    }
    vector<float> post(bool fast) {
        vector<float> result;
        auto fn=fast ? yolo::GetConvDetectionResultInt8 : baseline::GetConvDetectionResultInt8;
        check(fn(data,zp,scale,result)==0, "decode failed");
        return result;
    }
};
struct Pre {
    cv::Mat rgb{cv::Size(640,640), CV_8UC3}, scratch, padded;
    cv::Size canvas;
    cv::Rect roi;
    void run(bool fast, const cv::Mat &image) {
        if (fast) {
            check(prepareRgb(image,rgb,scratch,padded,canvas,roi), "prepareRgb failed");
        } else {
            cv::Mat pad;
            auto info = letterbox(image,pad,1.f);
            canvas=pad.size();
            roi={info.hor?info.pad:0,info.hor?0:info.pad,image.cols,image.rows};
            tensor_data_s dst{};
            dst.attr.size=640*640*3;
            dst.data=rgb.data;
            cvimg2tensor(pad,640,640,dst);
        }
    }
};

int main(int argc, char **argv) try {
    check(argc==2,"usage: cpu_ab OUT.csv");
    cv::setNumThreads(1);
    mt19937 rng(3588);
    cv::RNG pixels(3588);
    Pre old, current;
    const bool stages = getenv("YOLO_CPU_STAGES") && string(getenv("YOLO_CPU_STAGES")) == "1";
    const vector<cv::Size> shapes={{1280,720},{1920,1080},{640,480},{640,640},{720,1280},
        {1080,1920},{480,640},{640,360},{641,479},{320,240},{854,480},{1024,768},
        {1280,718},{160,121},{193,257},{1,1},{639,640},{1920,1086}};
    int cases=0;
    for (int i=0; i<3; ++i) for (auto s:shapes) {
        cv::Mat source(s.height+2,s.width+3,CV_8UC3);
        pixels.fill(source, cv::RNG::UNIFORM,0,256);
        cv::Mat img=source(cv::Rect(1,1,s.width,s.height));
        if (i<2) img=img.clone();
        old.run(false,img); current.run(true,img);
        check(old.canvas==current.canvas && old.roi==current.roi, "geometry mismatch");
        check(cv::norm(old.rgb,current.rgb,cv::NORM_INF)==0, "tensor bytes mismatch");
        ++cases;
    }
    Fixture f;
    int boxes=0;
    for (int i=0; i<150; ++i) {
        f.fill(rng,i%5==0 ? 0 : i%5==1 ? 200 : 3);
        if (i%7==0) { f.zp[1]=100+i%22; f.scale[1]=0.1f+0.001f*i; }
        if (i%4==0) f.data[1][0]=f.data[1][6400]=127;
        if (i%11==0) for (int q=0;q<256;++q) f.data[1][q]=q-128;
        auto a=f.post(false), b=f.post(true);
        check(a.size()==b.size(), "different number of detections");
        for (size_t j=0;j<a.size();++j) {
            if (memcmp(&a[j], &b[j], sizeof(float))) {
                cerr<<"case="<<i<<" box="<<j/6<<" field="<<j%6
                    <<" before="<<hexfloat<<a[j]<<" after="<<b[j]<<endl;
                throw runtime_error("decoded outputs differ");
            }
        }
        boxes+=a.size()/6;
    }
    cout<<"PASS tensor_and_geometry="<<cases<<" post_cases=150 identical_boxes="<<boxes
        <<" OpenCV="<<CV_VERSION<<" threads="<<cv::getNumThreads()<<endl;
    ofstream csv(argv[1]);
    check(bool(csv),"cannot open output CSV");
    csv<<"size,order,round,variant,frames,mean_pre_ms,mean_post_ms,p50_ms,p95_ms,p99_ms,wall_ms,cpu_stage_fps\n";
    csv<<fixed<<setprecision(6);
    for (auto shape:{cv::Size(1280,720),cv::Size(1920,1080)}) {
        array<cv::Mat,8> images;
        array<Fixture,8> inputs;
        for (size_t i=0;i<images.size();++i) {
            images[i].create(shape,CV_8UC3);
            pixels.fill(images[i],cv::RNG::UNIFORM,0,256);
            inputs[i].fill(rng,1+i%5);
            old.run(false,images[i]); current.run(true,images[i]);
            check(cv::norm(old.rgb,current.rgb,cv::NORM_INF)==0 &&
                  inputs[i].post(false)==inputs[i].post(true),"timed input mismatch");
        }
        const int variants = stages ? 4 : 2;
        for (int round=0;round<6;++round) for(int order=0;order<variants;++order) {
            const int index = (round%2) ? variants-order-1 : order;
            const int stage = stages ? index : 3 * index;
            const char *names[] = {"before", "fresh", "reuse", "after"};
            auto &prep = stage ? current : old;
            auto prepare = [&](const cv::Mat &image) {
                if (stage == 1) { prep.scratch.release(); prep.padded.release(); }
                prep.run(stage > 0, image);
            };
            constexpr int frames=160;
            vector<double> times; times.reserve(frames);
            double pre=0,post=0;
            for (int i=0;i<24;++i) {
                prepare(images[i%8]); inputs[i%8].post(stage == 3);
            }
            auto start=Clock::now();
            for (int i=0;i<frames;++i) {
                auto t0=Clock::now();
                prepare(images[i%8]);
                auto t1=Clock::now();
                auto result=inputs[i%8].post(stage == 3);
                auto t2=Clock::now();
                double a=chrono::duration<double,milli>(t1-t0).count();
                double b=chrono::duration<double,milli>(t2-t1).count();
                pre+=a; post+=b; times.push_back(a+b);
            }
            double wall=chrono::duration<double,milli>(Clock::now()-start).count();
            sort(times.begin(),times.end());
            auto pct=[&](double p){ double k=p*(frames-1);int j=int(k);
                return times[j]+(k-j)*(times[j+1]-times[j]); };
            csv<<shape.width<<"x"<<shape.height<<','<<order+1<<','<<round+1<<','
               <<names[stage]<<','<<frames<<','<<pre/frames<<','<<post/frames
               <<','<<pct(.5)<<','<<pct(.95)<<','<<pct(.99)<<','<<wall<<','<<1000*frames/wall<<endl;
        }
    }
    return 0;
} catch(const exception &e) { cerr<<e.what()<<endl;return 1; }
