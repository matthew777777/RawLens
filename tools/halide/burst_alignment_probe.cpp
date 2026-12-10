// SPDX-License-Identifier: Apache-2.0
#include <jni.h>
#ifdef __ANDROID__
#include <android/log.h>
#define ALIGN_LOG(...) __android_log_print(ANDROID_LOG_INFO, "HalideAligner", __VA_ARGS__)
#else
#include <cstdio>
#define ALIGN_LOG(...) (std::fprintf(stderr, "HalideAligner: " __VA_ARGS__), std::fputc('\n', stderr))
#endif
#include "burst_phase_recovery.h"
#include "burst_tile_refine.h"
#include "refine_net_port.h"

#ifndef RAWLENS_HALIDE_ONLY
#define RAWLENS_HALIDE_ONLY 0
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>
#include "HalideBuffer.h"
#include "align_pads.h"
#include "alignburst_base_f16.h"
#include "alignburst_f16_global.h"
#include "alignburst_f16_l0.h"
#include "alignflow_base.h"
#include "alignflow_f16.h"
#include <mutex>
#include <cstdlib>
#include <cstring>
// Experiment switches (host/CLI A/B): RAWLENS_HALIDE_MEDIAN=0 skips the 3x3 median, RAWLENS_HALIDE_REFINE=1 runs TileRefine,
// RAWLENS_HALIDE_RNET=1 replaces alignflow with PhotonCamera refineNet (alignburst_f16_l0 guide + refine_net_port.h).
static bool envFlag(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    return v ? std::strcmp(v, "0") != 0 : fallback;
}

using Halide::Runtime::Buffer;
struct Reference {
    int w, h;
    bool useVulkan = false;
    std::mutex lock;
    Buffer<int32_t> gradients;
    std::unique_ptr<rawlens::halide_probe::PhaseRecovery> recovery;
    std::unique_ptr<rawlens::halide_probe::TileRefine> refine;
    std::array<Buffer<uint8_t>, 5> levels;
    std::unique_ptr<rawlens::refine_net::Reference> rnet;
};
static std::vector<_Float16> read(JNIEnv* env, jobject source, int w, int h) {
    const auto* data = static_cast<const float*>(env->GetDirectBufferAddress(source));
    std::vector<_Float16> raw(size_t(w) * h);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<_Float16>(data[i]);
    return raw;
}
static Buffer<> view(std::vector<_Float16>& raw, int w, int h) {
    return Buffer<>(halide_type_t(halide_type_float, 16), raw.data(), w, h);
}
extern "C" JNIEXPORT jlong JNICALL Java_com_rawlens_srpipeline_stages_HalideAligner_create(
        JNIEnv* env, jobject, jobject source, jint w, jint h) {
    auto r = std::make_unique<Reference>();
    r->w = w;
    r->h = h;
    const auto* pixels = static_cast<const float*>(env->GetDirectBufferAddress(source));
    double sum = 0, squared = 0;
    int samples = 0;
    for (int y = 0; y + 1 < h; y += 16) for (int x = 0; x + 1 < w; x += 16) {
        const float* row = pixels + size_t(y) * w + x;
        float value = .25f * (row[0] + row[1] + row[w] + row[w+1]);
        sum += value;
        squared += value * value;
        ++samples;
    }
    const double mean = sum / samples;
    const double contrast = std::sqrt(std::max(0., squared / samples - mean * mean)) /
                            std::max(.02, mean);
    // Keep dark or globally flat references on the Vulkan path before allocating a Halide pyramid.
    r->useVulkan = mean < .055 || contrast < .12;
    if (r->useVulkan && !RAWLENS_HALIDE_ONLY) {
        ALIGN_LOG("reference routed to Vulkan mean %.4f contrast %.4f", mean, contrast);
        return reinterpret_cast<jlong>(r.release());
    }
    const auto pads = halide_align::level_paddings({});
    for (int i = 0; i < 5; ++i) {
        r->levels[i] = Buffer<uint8_t>((w >> (i+1)) + 2*pads[i], (h >> (i+1)) + 2*pads[i]);
        r->levels[i].translate(0, -pads[i]);
        r->levels[i].translate(1, -pads[i]);
    }
    auto raw = read(env, source, w, h);
    auto& l = r->levels;
    if (alignburst_base_f16(view(raw, w, h), 1, l[0], l[1], l[2], l[3], l[4])) return 0;
    r->gradients = Buffer<int32_t>(3, (w/2-16)/8+1, (h/2-16)/8+1);
    if (alignflow_base(l[0], r->gradients)) return 0;
    if (envFlag("RAWLENS_HALIDE_RNET", false))
        r->rnet = std::make_unique<rawlens::refine_net::Reference>(&l[0](0, 0), w / 2, h / 2, l[0].dim(1).stride());
    r->recovery = std::make_unique<rawlens::halide_probe::PhaseRecovery>(pixels, w, h);
    if (RAWLENS_HALIDE_ONLY || envFlag("RAWLENS_HALIDE_REFINE", false)) r->refine = std::make_unique<rawlens::halide_probe::TileRefine>(pixels, w, h);
    return reinterpret_cast<jlong>(r.release());
}
extern "C" JNIEXPORT jfloatArray JNICALL Java_com_rawlens_srpipeline_stages_HalideAligner_estimate(
        JNIEnv* env, jobject, jlong handle, jobject source, jint nx, jint ny, jint tile) {
    auto& r = *reinterpret_cast<Reference*>(handle);
    if (r.useVulkan && !RAWLENS_HALIDE_ONLY) return nullptr;
    auto raw = read(env, source, r.w, r.h);
    std::lock_guard<std::mutex> guard(r.lock);
    Buffer<float> coarse(2, (r.w/4-16)/8+1, (r.h/4-16)/8+1);
    const int sx = (r.w/2-16)/8+1, sy = (r.h/2-16)/8+1;
    Buffer<float> motion(2, sx, sy);
    auto& l = r.levels;
    Buffer<float> filtered(2, sx, sy);
    if (r.rnet) {
        // refineNet: median-filtered level-1 seed + raw/2 guide -> smoothed dense raw/2 field (no extra median).
        Buffer<uint8_t> guide(r.w / 2, r.h / 2);
        if (alignburst_f16_l0(l[0], l[1], l[2], l[3], l[4], view(raw, r.w, r.h), 1, coarse, guide)) return nullptr;
        const int cx = coarse.dim(1).extent(), cy = coarse.dim(2).extent();
        Buffer<float> seed(2, cx, cy);
        for (int y=0; y<cy; ++y) for (int x=0; x<cx; ++x) for (int c=0; c<2; ++c) {
            std::array<float, 9> v;
            int i=0;
            for (int dy=-1; dy<=1; ++dy) for (int dx=-1; dx<=1; ++dx)
                v[i++]=coarse(c,std::clamp(x+dx,0,cx-1),std::clamp(y+dy,0,cy-1));
            std::nth_element(v.begin(),v.begin()+4,v.end());
            seed(c,x,y)=v[4];
        }
        if (!rawlens::refine_net::run(*r.rnet, guide.data(), guide.dim(1).stride(), seed.data(), filtered.data()))
            return nullptr;
    } else {
    if (alignburst_f16_global(l[0], l[1], l[2], l[3], l[4], view(raw, r.w, r.h), 1, coarse)) return nullptr;
    if (alignflow_f16(l[0], r.gradients, view(raw, r.w, r.h), 1, coarse, motion)) return nullptr;
    const bool median = envFlag("RAWLENS_HALIDE_MEDIAN", true);
    if (!median) filtered = motion;
    else for (int y=0; y<sy; ++y) for (int x=0; x<sx; ++x) for (int c=0; c<2; ++c) {
        std::array<float, 9> v;
        int i=0;
        for (int dy=-1; dy<=1; ++dy) for (int dx=-1; dx<=1; ++dx)
            v[i++]=motion(c,std::clamp(x+dx,0,sx-1),std::clamp(y+dy,0,sy-1));
        std::nth_element(v.begin(),v.begin()+4,v.end());
        filtered(c,x,y)=v[4];
    }
    }
    std::vector<float> result(size_t(nx)*ny*2);
    for (int y=0; y<ny; ++y) for (int x=0; x<nx; ++x) {
        float u=std::clamp((x+.5f)*tile/16-1,0.f,float(sx-1));
        float v=std::clamp((y+.5f)*tile/16-1,0.f,float(sy-1));
        int i=u,j=v,k=std::min(i+1,sx-1),m=std::min(j+1,sy-1);
        for (int c=0; c<2; ++c) {
            float top=filtered(c,i,j)+(u-i)*(filtered(c,k,j)-filtered(c,i,j));
            float bot=filtered(c,i,m)+(u-i)*(filtered(c,k,m)-filtered(c,i,m));
            result[(y*nx+x)*2+c]=2*(top+(v-j)*(bot-top));
        }
    }
    const auto* pixels = static_cast<const float*>(env->GetDirectBufferAddress(source));
    auto confidence = r.recovery->recover(pixels, nx, ny, tile, result);
    ALIGN_LOG("tiles %d phase %d propagated %d unresolved %d fallback %d",
                        nx * ny, confidence.recovered, confidence.propagated,
                        confidence.unresolved, int(confidence.fallback));
    if (confidence.fallback && !RAWLENS_HALIDE_ONLY) return nullptr;
    if (r.refine) r.refine->refine(pixels, nx, ny, tile, result);
    auto out=env->NewFloatArray(result.size());
    if (out) env->SetFloatArrayRegion(out,0,result.size(),result.data());
    return out;
}
extern "C" JNIEXPORT void JNICALL Java_com_rawlens_srpipeline_stages_HalideAligner_destroy(
        JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<Reference*>(handle);
}
