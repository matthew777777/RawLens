// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// JNI bridge for com.matthew.rawlens.ApvVideoEncoder: APV 422-10 Vulkan
// compute encoder (tools/video/apv-vk, RFC 9924). Input is the recorder's own
// tight P010 staging (BLOB AHardwareBuffer, CPU-readable); output is one MP4
// sample (au_size + access unit) written into a direct ByteBuffer.
#include <android/asset_manager_jni.h>
#include <android/hardware_buffer_jni.h>
#include <android/log.h>
#include <jni.h>

#include <cstring>
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

#include "apv_encoder.h"

#define LOG_TAG "apv-vk"
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

// CPU-reference verification (start-up synthetic frame + every kCheckEvery
// frames during recording). Off: it costs a full CPU encode per check, which
// competes with the recorder. Set true to re-validate a new GPU or shader change.
constexpr bool kSelfCheck = false;

// Two encoder instances: the recorder's two copy workers encode in parallel
// (upload, GPU and readback of one frame overlap the other) instead of
// serialising on one encoder and its per-frame GPU wait.
struct Slot {
    apv::Encoder* enc = nullptr;
    std::mutex mu;
    std::vector<uint8_t> au;
};
struct Handle {
    Slot slot[2];
    int slots = 0;
    std::atomic<uint32_t> next{0};
    int width = 0, height = 0;
    bool chroma422 = false;  // P210 staging: one UV row per luma row
    std::mutex statMu;
    double gpuMs = 0, wallMs = 0;
    // per-window stage sums/max (ms), reset by nativeTimes: slot wait,
    // AHB lock+upload, GPU submit->done (encode()), output copy, GPU-only
    enum { WAIT, UPLOAD, ENCODE, OUT, GPU, NS };
    double sum[NS] = {}, mx[NS] = {};
    uint32_t frames = 0, contended = 0;
    // CPU-reference self-check: frame 0, then every kCheckEvery frames,
    // on a detached thread (at most one at a time).
    std::atomic<uint32_t> encoded{0};
    std::atomic<bool> checking{false};
    std::atomic<int> checksRun{0}, checksFailed{0};
};

void raise(JNIEnv* env, const std::string& msg) {
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) env->ThrowNew(cls, msg.c_str());
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeCreate(JNIEnv* env, jclass, jobject assets, jint width,
                                                      jint height, jboolean chroma422) {
    const bool c422 = chroma422 == JNI_TRUE;
    const char* kNames[apv::kShaderCount] = {c422 ? "dct_quant_p210" : "dct_quant_p010", "entropy_count",
                                             "layout", "entropy_write", "entropy_zero"};
    AAssetManager* mgr = AAssetManager_fromJava(env, assets);
    std::vector<uint32_t> code[apv::kShaderCount];
    apv::EncoderConfig cfg;
    cfg.width = width;
    cfg.height = height;
    cfg.p010 = true;
    cfg.chroma422 = c422;
    for (int i = 0; i < apv::kShaderCount; ++i) {
        const std::string name = std::string("spirv/apv/") + kNames[i] + ".spv";
        AAsset* a = mgr ? AAssetManager_open(mgr, name.c_str(), AASSET_MODE_BUFFER) : nullptr;
        const off_t len = a ? AAsset_getLength(a) : 0;
        bool ok = len > 0 && len % 4 == 0;
        if (ok) {
            code[i].resize(size_t(len) / 4);
            ok = AAsset_read(a, code[i].data(), size_t(len)) == len;
        }
        if (a) AAsset_close(a);
        if (!ok) {
            raise(env, "bad SPIR-V asset " + name);
            return 0;
        }
        cfg.spv[i] = code[i].data();
        cfg.spvBytes[i] = size_t(len);
    }
    std::string err;
    apv::Encoder* enc = apv::Encoder::create(cfg, &err);
    if (!enc) {
        raise(env, "APV encoder init failed: " + err);
        return 0;
    }
    // Start-up self-test: a synthetic P010 frame (gradients + noise, edges,
    // flat areas) must encode byte-identical to the CPU reference on this GPU,
    // else the take fails loudly instead of recording an undecodable file.
    if (kSelfCheck) {
        const int uvRows = c422 ? height : height / 2;
        std::vector<uint16_t> syn(size_t(width) * (height + uvRows));
        uint32_t rng = 0x12345678u;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                rng = rng * 1664525u + 1013904223u;
                int v = ((x * 3 + y * 2) & 1023) / 2 + int(rng >> 24) % 97 + ((x / 64 + y / 64) & 1) * 300;
                syn[size_t(y) * width + x] = uint16_t(std::min(1023, std::max(0, v)) << 6);
            }
        for (int y = 0; y < uvRows; ++y)
            for (int x = 0; x < width; ++x) {
                rng = rng * 1664525u + 1013904223u;
                int v = 512 + ((x & 1) ? (y - uvRows / 2) : (x / 2 - width / 4)) / 4 + int(rng >> 25) % 31 - 15;
                syn[size_t(width) * height + size_t(y) * width + x] = uint16_t(std::min(1023, std::max(0, v)) << 6);
            }
        const uint8_t* yb = reinterpret_cast<const uint8_t*>(syn.data());
        enc->uploadP010(yb, size_t(width) * 2, yb + size_t(width) * 2 * height, size_t(width) * 2);
        std::vector<uint8_t> au;
        apv::EncodeTimes tt;
        bool ok = enc->encode(26, au, &tt, &err);
        std::string line = ok ? apv::selfCheckP010(syn.data(), width, height, 26, au, c422, &ok) : "encode failed: " + err;
        if (!ok) {
            LOGW("APV GPU self-test FAILED on %s: %s", enc->deviceName(), line.c_str());
            std::string dev = enc->deviceName();
            delete enc;
            raise(env, "APV Vulkan encoder self-test failed on " + dev +
                           " (GPU output differs from the reference); use the Android APV encoder");
            return 0;
        }
        LOGI("APV GPU self-test passed on %s: %s", enc->deviceName(), line.c_str());
    }
    auto* h = new Handle();
    h->slot[0].enc = enc;
    h->slots = 1;
    if (apv::Encoder* enc2 = apv::Encoder::create(cfg, &err)) {
        h->slot[1].enc = enc2;
        h->slots = 2;
    } else {
        LOGW("second APV encoder unavailable (%s); encoding serially", err.c_str());
    }
    h->width = width;
    h->height = height;
    h->chroma422 = c422;
    LOGI("APV encoder %dx%d %s on %s, %d in flight", width, height, c422 ? "4:2:2 (P210)" : "4:2:0 (P010)",
         enc->deviceName(), h->slots);
    return reinterpret_cast<jlong>(h);
}

// Encodes one P010 staging frame. Returns the sample size written into `out`
// (direct ByteBuffer, from position 0), or a negative code:
// -1 bad args, -2 lock failed, -3 encode failed, -4 `out` too small.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeEncode(JNIEnv* env, jclass, jlong handle, jobject p010,
                                                      jint yStrideB, jint uvStrideB, jint qp, jobject out) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h || !p010 || !out) return -1;
    AHardwareBuffer* src = AHardwareBuffer_fromHardwareBuffer(env, p010);
    uint8_t* dst = static_cast<uint8_t*>(env->GetDirectBufferAddress(out));
    const jlong cap = env->GetDirectBufferCapacity(out);
    if (!src || !dst || yStrideB < h->width * 2 || uvStrideB < h->width * 2) return -1;
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(src, &desc);
    const int uvRows = h->chroma422 ? h->height : (h->height + 1) / 2;
    const uint64_t need = uint64_t(yStrideB) * h->height + uint64_t(uvStrideB) * uvRows;
    if (desc.format != AHARDWAREBUFFER_FORMAT_BLOB || desc.width < need) return -1;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto tA = clk::now();
    bool contended = false;
    // free slot first; else wait on the round-robin one
    Slot* sl = nullptr;
    std::unique_lock<std::mutex> lock;
    for (int i = 0; i < h->slots && !sl; ++i) {
        std::unique_lock<std::mutex> l(h->slot[i].mu, std::try_to_lock);
        if (l.owns_lock()) { sl = &h->slot[i]; lock = std::move(l); }
    }
    if (!sl) {
        sl = &h->slot[h->next.fetch_add(1) % uint32_t(h->slots)];
        lock = std::unique_lock<std::mutex>(sl->mu);
        contended = true;
    }
    const auto tB = clk::now();
    constexpr uint32_t kCheckEvery = 300;
    const uint32_t fno = h->encoded.fetch_add(1);
    bool doCheck = kSelfCheck && fno % kCheckEvery == 0 && !h->checking.exchange(true);
    std::vector<uint16_t> checkIn;
    void* ptr = nullptr;
    if (AHardwareBuffer_lock(src, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &ptr) != 0 || !ptr) {
        if (doCheck) h->checking = false;
        return -2;
    }
    const uint8_t* y = static_cast<const uint8_t*>(ptr);
    sl->enc->uploadP010(y, size_t(yStrideB), y + size_t(yStrideB) * h->height, size_t(uvStrideB));
    if (doCheck) {
        const int W = h->width, H = h->height;
        checkIn.resize(size_t(W) * (H + uvRows));
        for (int r = 0; r < H; ++r) memcpy(&checkIn[size_t(r) * W], y + size_t(r) * yStrideB, size_t(W) * 2);
        const uint8_t* uv = y + size_t(yStrideB) * H;
        for (int r = 0; r < uvRows; ++r)
            memcpy(&checkIn[size_t(W) * H + size_t(r) * W], uv + size_t(r) * uvStrideB, size_t(W) * 2);
    }
    AHardwareBuffer_unlock(src, nullptr);
    const auto tC = clk::now();
    sl->au.clear();
    apv::EncodeTimes t;
    std::string err;
    if (!sl->enc->encode(qp, sl->au, &t, &err)) {
        LOGW("APV encode failed: %s", err.c_str());
        if (doCheck) h->checking = false;
        return -3;
    }
    if (doCheck) {
        std::vector<uint8_t> gpuAu = sl->au;
        const int W = h->width, H = h->height;
        Handle* hh = h;
        // Handle outlives takes in practice; checks use only copies + atomics.
        const bool c422 = h->chroma422;
        std::thread([hh, W, H, qp, fno, c422, in = std::move(checkIn), gpuAu = std::move(gpuAu)]() {
            bool ok = false;
            std::string line = apv::selfCheckP010(in.data(), W, H, qp, gpuAu, c422, &ok);
            const int run = ++hh->checksRun, bad = ok ? hh->checksFailed.load() : ++hh->checksFailed;
            if (ok) LOGI("APV selfcheck frame %u (%d/%d bad): %s", fno, bad, run, line.c_str());
            else LOGW("APV selfcheck frame %u (%d/%d bad): %s", fno, bad, run, line.c_str());
            hh->checking = false;
        }).detach();
    }
    const auto tD = clk::now();
    if (jlong(sl->au.size()) > cap) return -4;
    memcpy(dst, sl->au.data(), sl->au.size());
    const auto tE = clk::now();
    {
        std::lock_guard<std::mutex> sg(h->statMu);
        h->gpuMs = h->gpuMs == 0 ? t.gpuMs : h->gpuMs * 0.9 + t.gpuMs * 0.1;
        h->wallMs = h->wallMs == 0 ? t.wallMs : h->wallMs * 0.9 + t.wallMs * 0.1;
        const double v[Handle::NS] = {ms(tA, tB), ms(tB, tC), ms(tC, tD), ms(tD, tE), t.gpuMs};
        for (int i = 0; i < Handle::NS; ++i) { h->sum[i] += v[i]; if (v[i] > h->mx[i]) h->mx[i] = v[i]; }
        h->frames++;
        if (contended) h->contended++;
    }
    return jint(sl->au.size());
}

// [gpu ms EMA, encode wall ms EMA, frames, contended, slots,
//  avg wait, upload, encode, out, gpu, max wait, upload, encode, out, gpu]
// The window (frames, avg, max) resets on each call.
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeTimes(JNIEnv* env, jclass, jlong handle) {
    auto* h = reinterpret_cast<Handle*>(handle);
    jfloat v[5 + 2 * Handle::NS] = {};
    if (h) {
        std::lock_guard<std::mutex> sg(h->statMu);
        v[0] = float(h->gpuMs); v[1] = float(h->wallMs);
        v[2] = float(h->frames); v[3] = float(h->contended); v[4] = float(h->slots);
        for (int i = 0; i < Handle::NS; ++i) {
            v[5 + i] = h->frames ? float(h->sum[i] / h->frames) : 0.f;
            v[5 + Handle::NS + i] = float(h->mx[i]);
            h->sum[i] = 0; h->mx[i] = 0;
        }
        h->frames = 0; h->contended = 0;
    }
    jfloatArray a = env->NewFloatArray(jsize(5 + 2 * Handle::NS));
    if (a) env->SetFloatArrayRegion(a, 0, jsize(5 + 2 * Handle::NS), v);
    return a;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeDecoderConfig(JNIEnv* env, jclass, jint width, jint height) {
    std::vector<uint8_t> c = apv::apvDecoderConfig(width, height);
    jbyteArray a = env->NewByteArray(jsize(c.size()));
    if (a) env->SetByteArrayRegion(a, 0, jsize(c.size()), reinterpret_cast<const jbyte*>(c.data()));
    return a;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h) return;
    // a running self-check reads h's atomics: let it finish (CPU encode < ~1 s)
    for (int i = 0; i < 300 && h->checking.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    LOGI("APV selfcheck summary: %d/%d frames mismatched", h->checksFailed.load(), h->checksRun.load());
    for (Slot& sl : h->slot) {
        std::lock_guard<std::mutex> lock(sl.mu);
        delete sl.enc;
        sl.enc = nullptr;
    }
    delete h;
}
