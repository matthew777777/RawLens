// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// JNI bridge for com.matthew.rawlens.CfhdVideoEncoder: CineForm (CFHD)
// YUV 4:2:2 10-bit Vulkan compute encoder (tools/video/cfhd-vk). Input is the
// recorder's tight P210 (fused record shader) or P010 staging (BLOB
// AHardwareBuffer); output is one CFHD sample written into a direct ByteBuffer.
#include <android/asset_manager_jni.h>
#include <android/hardware_buffer_jni.h>
#include <android/log.h>
#include <jni.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

#include "../common/vulkan_pipeline_cache.h"
#include "cfhd_encoder.h"
#include "cfhd_ref.h"

#define LOG_TAG "cfhd-vk"
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

// Two encoders: the recorder's two copy workers encode in parallel (one
// frame's upload / readback overlaps the other's GPU work), as for APV.
struct Slot {
    cfhd::Encoder* enc = nullptr;
    std::mutex mu;
};
struct Handle {
    Slot slot[2];
    int slots = 0;
    std::atomic<uint32_t> next{0};
    int width = 0, height = 0;
    bool chroma420 = false;
    std::mutex statMu;
    double gpuMs = 0, wallMs = 0;
    // window sums / max (ms), reset by nativeTimes: slot wait, AHB lock+upload, encode, GPU
    enum { WAIT, UPLOAD, ENCODE, GPU, NS };
    double sum[NS] = {}, mx[NS] = {};
    double stageSum[7] = {};
    uint32_t frames = 0, contended = 0;
    std::atomic<uint32_t> encoded{0}, importedFrames{0};
    std::atomic<bool> importWarned{false}, importEnabled{true};
};

// Start-up self-test, once per process and input format: a synthetic 528x256
// frame (not a multiple of 64 wide: padded band rows) (gradients, noise, flat blocks, edges) encoded on this GPU must equal
// the CPU reference byte for byte, else the take fails loudly instead of
// recording an undecodable file. ~50 ms (pipeline build + two tiny encodes).
std::atomic<int> gSelfTest[2] = {{0}, {0}};  // per chroma420: 0 untested, 1 passed, -1 failed

bool selfTest(const cfhd::EncoderConfig& base, bool c420, std::string* why) {
    constexpr int W = 528, H = 256;
    cfhd::EncoderConfig cfg = base;
    cfg.width = W; cfg.height = H; cfg.passTimes = false;
    std::string err;
    cfhd::Encoder* enc = cfhd::Encoder::create(cfg, &err);
    if (!enc) { *why = "test encoder: " + err; return false; }
    const int uvRows = c420 ? H / 2 : H;
    std::vector<uint16_t> f(size_t(W) * (H + uvRows));  // P210 / P010, 10 bits high
    uint32_t rng = 0x12345678u;
    auto clip = [](int v) { return uint16_t((v < 0 ? 0 : v > 1023 ? 1023 : v) << 6); };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            rng = rng * 1664525u + 1013904223u;
            f[size_t(y) * W + x] = clip(((x * 3 + y * 2) & 1023) / 2 + int(rng >> 24) % 97 + ((x / 64 + y / 64) & 1) * 300);
        }
    for (int y = 0; y < uvRows; ++y)
        for (int x = 0; x < W; ++x) {
            rng = rng * 1664525u + 1013904223u;
            f[size_t(W) * H + size_t(y) * W + x] =
                clip(512 + ((x & 1) ? (y - uvRows / 2) : (x / 2 - W / 4)) / 4 + int(rng >> 25) % 31 - 15);
        }
    // CPU: planar Y, Cb (= U, even), Cr (= V, odd); P010 chroma rows repeated
    std::vector<uint16_t> py(size_t(W) * H), pu(size_t(W / 2) * H), pv(size_t(W / 2) * H);
    for (size_t k = 0; k < py.size(); ++k) py[k] = f[k] >> 6;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W / 2; ++x) {
            const uint16_t* uv = &f[size_t(W) * H + size_t(c420 ? y / 2 : y) * W];
            pu[size_t(y) * (W / 2) + x] = uv[2 * x] >> 6;
            pv[size_t(y) * (W / 2) + x] = uv[2 * x + 1] >> 6;
        }
    bool ok = true;
    for (int q : {1, 6}) {
        cfhd::Params p;
        p.width = W; p.height = H; p.quality = q; p.chunk = cfhd::kChunk;
        const std::vector<uint8_t> ref = cfhd::encodeSample(p, py.data(), W, pu.data(), pv.data(), W / 2);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(f.data());
        enc->uploadP210(b, size_t(W) * 2, b + size_t(W) * 2 * H, size_t(W) * 2);
        std::vector<uint8_t> gpu;
        if (!enc->encode(q, gpu, nullptr, &err)) { *why = "encode: " + err; ok = false; break; }
        if (gpu != ref) {
            size_t i = 0;
            while (i < gpu.size() && i < ref.size() && gpu[i] == ref[i]) ++i;
            *why = "q" + std::to_string(q) + ": " + std::to_string(gpu.size()) + " vs " + std::to_string(ref.size()) +
                   " bytes, first difference at " + std::to_string(i);
            ok = false;
            break;
        }
    }
    delete enc;
    return ok;
}

void raise(JNIEnv* env, const std::string& msg) {
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) env->ThrowNew(cls, msg.c_str());
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_CfhdVideoEncoder_nativeCreate(JNIEnv* env, jclass, jobject assets, jint width,
                                                           jint height, jboolean chroma422, jstring cachePath) {
    const char* kNames[cfhd::kShaderCount] = {"wavelet_p210", "count", "scan", "zero", "lowpass", "write"};
    AAssetManager* mgr = AAssetManager_fromJava(env, assets);
    std::vector<uint32_t> code[cfhd::kShaderCount];
    cfhd::EncoderConfig cfg;
    cfg.width = width;
    cfg.height = height;
    cfg.p210 = true;
    cfg.chroma420 = chroma422 != JNI_TRUE;
    cfg.passTimes = true;
    for (int i = 0; i < cfhd::kShaderCount; ++i) {
        const std::string name = std::string("spirv/cfhd/") + kNames[i] + ".spv";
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
    std::string cacheFile;
    if (const char* c = cachePath ? env->GetStringUTFChars(cachePath, nullptr) : nullptr) {
        cacheFile = c;
        env->ReleaseStringUTFChars(cachePath, c);
    }
    size_t warmed = 0;
    if (!cacheFile.empty()) {
        cfg.loadCache = [&](VkPhysicalDevice gpu, VkDevice dev) { return rawlens::vpc::load(gpu, dev, cacheFile.c_str(), &warmed); };
        // Only the encoder that found no file writes it: the pipelines are always the same.
        cfg.saveCache = [&](VkDevice dev, VkPipelineCache c) {
            if (!warmed && !rawlens::vpc::save(dev, c, cacheFile.c_str())) LOGW("CineForm pipeline cache not saved");
        };
    }
    std::string err;
    std::atomic<int>& tested = gSelfTest[cfg.chroma420 ? 1 : 0];
    if (tested.load() == 0) {
        std::string why;
        const bool ok = selfTest(cfg, cfg.chroma420, &why);
        tested = ok ? 1 : -1;
        if (ok) LOGI("CineForm GPU self-test passed (%s)", cfg.chroma420 ? "P010" : "P210");
        else LOGW("CineForm GPU self-test FAILED (%s): %s", cfg.chroma420 ? "P010" : "P210", why.c_str());
    }
    if (tested.load() < 0) {
        raise(env, "CineForm GPU self-test failed on this phone (GPU output differs from the reference)");
        return 0;
    }
    cfhd::Encoder* enc = cfhd::Encoder::create(cfg, &err);
    if (!enc) {
        raise(env, "CineForm encoder init failed: " + err);
        return 0;
    }
    auto* h = new Handle();
    h->slot[0].enc = enc;
    h->slots = 1;
    if (cfhd::Encoder* enc2 = cfhd::Encoder::create(cfg, &err)) {
        h->slot[1].enc = enc2;
        h->slots = 2;
    } else {
        LOGW("second CineForm encoder unavailable (%s); encoding serially", err.c_str());
    }
    h->width = width;
    h->height = height;
    h->chroma420 = cfg.chroma420;
    LOGI("CineForm encoder %dx%d %s on %s, %d in flight", width, height,
         cfg.chroma420 ? "4:2:0 (P010, rows repeated)" : "4:2:2 (P210)", enc->deviceName(), h->slots);
    LOGI("CineForm pipelines %.1f + %.1f ms (cache %zu bytes)", enc->pipelineMs(),
         h->slot[1].enc ? h->slot[1].enc->pipelineMs() : 0.0, warmed);
    return reinterpret_cast<jlong>(h);
}

// Encodes one staging frame at SDK quality 1..6. `inputDone` (a
// java.util.concurrent.CountDownLatch, may be null) is counted down as soon as
// the input is no longer needed (after the CPU upload, or once the GPU's
// wavelet level 1 has read the imported buffer), so the recorder can reuse
// the staging slot while the rest of the encode runs. Returns the sample size
// written into `out` (direct ByteBuffer, from position 0), or a negative code:
// -1 bad args, -2 lock failed, -3 encode failed, -4 `out` too small.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CfhdVideoEncoder_nativeEncode(JNIEnv* env, jclass, jlong handle, jobject frame,
                                                           jint yStrideB, jint uvStrideB, jint quality, jobject out,
                                                           jobject inputDone) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h || !frame || !out) return -1;
    AHardwareBuffer* src = AHardwareBuffer_fromHardwareBuffer(env, frame);
    uint8_t* dst = static_cast<uint8_t*>(env->GetDirectBufferAddress(out));
    const jlong cap = env->GetDirectBufferCapacity(out);
    if (!src || !dst || yStrideB < h->width * 2 || uvStrideB < h->width * 2) return -1;
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(src, &desc);
    const int uvRows = h->chroma420 ? h->height / 2 : h->height;
    const uint64_t need = uint64_t(yStrideB) * h->height + uint64_t(uvStrideB) * uvRows;
    if (desc.format != AHARDWAREBUFFER_FORMAT_BLOB || desc.width < need) return -1;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto tA = clk::now();
    bool contended = false;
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
    h->encoded++;
    std::string err;
    // Zero-copy: the tight staging is imported into Vulkan once per buffer (the
    // recorder hands it over after its GPU fence). Else lock + upload.
    const bool tight = yStrideB == h->width * 2 && uvStrideB == h->width * 2;
    const bool imported = tight && h->importEnabled.load() && sl->enc->useInputAhb(src, &err);
    if (!imported) {
        if (tight && h->importEnabled.load() && !h->importWarned.exchange(true))
            LOGW("CineForm input import unavailable (%s); CPU upload path", err.empty() ? "no AHB import" : err.c_str());
        void* ptr = nullptr;
        if (AHardwareBuffer_lock(src, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &ptr) != 0 || !ptr) return -2;
        const uint8_t* y = static_cast<const uint8_t*>(ptr);
        sl->enc->uploadP210(y, size_t(yStrideB), y + size_t(yStrideB) * h->height, size_t(uvStrideB));
        AHardwareBuffer_unlock(src, nullptr);
    }
    static jmethodID countDown = nullptr;
    if (inputDone && !countDown) {
        jclass latch = env->GetObjectClass(inputDone);
        countDown = env->GetMethodID(latch, "countDown", "()V");
        env->DeleteLocalRef(latch);
    }
    bool released = false;
    auto release = [&]() {
        if (released || !inputDone || !countDown) return;
        released = true;
        env->CallVoidMethod(inputDone, countDown);
    };
    if (!imported) release();  // uploaded: the AHB is free already
    const auto tC = clk::now();
    cfhd::EncodeTimes t;
    size_t written = 0;
    sl->enc->onInputConsumed = release;
    const bool encOk = sl->enc->encodeInto(quality, dst, size_t(cap), &written, &t, &err);
    sl->enc->onInputConsumed = nullptr;
    if (!encOk) {
        LOGW("CineForm encode failed: %s", err.c_str());
        return err.find("too small") != std::string::npos ? -4 : -3;
    }
    const auto tD = clk::now();
    {
        std::lock_guard<std::mutex> sg(h->statMu);
        h->gpuMs = h->gpuMs == 0 ? t.gpuMs : h->gpuMs * 0.9 + t.gpuMs * 0.1;
        h->wallMs = h->wallMs == 0 ? t.wallMs : h->wallMs * 0.9 + t.wallMs * 0.1;
        const double v[Handle::NS] = {ms(tA, tB), ms(tB, tC), ms(tC, tD), t.gpuMs};
        for (int i = 0; i < Handle::NS; ++i) { h->sum[i] += v[i]; if (v[i] > h->mx[i]) h->mx[i] = v[i]; }
        for (int i = 0; i < t.passes && i < 7; ++i) h->stageSum[i] += t.passMs[i];
        h->frames++;
        if (contended) h->contended++;
    }
    if (imported) h->importedFrames++;
    return jint(written);
}

// [gpu ms EMA, wall ms EMA, frames, contended, slots, avg wait, upload, encode,
//  gpu, max wait, upload, encode, gpu, avg GPU ms per stage x7 (wavelet L1, L2,
//  L3, count, scan, zero+lowpass, write)]. The window resets on each call.
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_matthew_rawlens_CfhdVideoEncoder_nativeTimes(JNIEnv* env, jclass, jlong handle) {
    auto* h = reinterpret_cast<Handle*>(handle);
    constexpr int kN = 5 + 2 * Handle::NS + 7;
    jfloat v[kN] = {};
    if (h) {
        std::lock_guard<std::mutex> sg(h->statMu);
        v[0] = float(h->gpuMs); v[1] = float(h->wallMs);
        v[2] = float(h->frames); v[3] = float(h->contended); v[4] = float(h->slots);
        for (int i = 0; i < Handle::NS; ++i) {
            v[5 + i] = h->frames ? float(h->sum[i] / h->frames) : 0.f;
            v[5 + Handle::NS + i] = float(h->mx[i]);
            h->sum[i] = 0; h->mx[i] = 0;
        }
        for (int i = 0; i < 7; ++i) {
            v[5 + 2 * Handle::NS + i] = h->frames ? float(h->stageSum[i] / h->frames) : 0.f;
            h->stageSum[i] = 0;
        }
        h->frames = 0; h->contended = 0;
    }
    jfloatArray a = env->NewFloatArray(jsize(kN));
    if (a) env->SetFloatArrayRegion(a, 0, jsize(kN), v);
    return a;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_CfhdVideoEncoder_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h) return;
    LOGI("CineForm take: %u frames, %u zero-copy input, output grew %d+%d times", h->encoded.load(),
         h->importedFrames.load(), h->slot[0].enc ? h->slot[0].enc->grows() : 0,
         h->slot[1].enc ? h->slot[1].enc->grows() : 0);
    for (Slot& sl : h->slot) {
        std::lock_guard<std::mutex> lock(sl.mu);
        delete sl.enc;
        sl.enc = nullptr;
    }
    delete h;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_CfhdVideoEncoder_nativeSetZeroCopyInput(JNIEnv*, jclass, jlong handle, jboolean on) {
    if (auto* h = reinterpret_cast<Handle*>(handle)) h->importEnabled = on == JNI_TRUE;
}
