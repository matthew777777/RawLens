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

#include <condition_variable>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

#include "apv_encoder.h"
#include "../common/vulkan_pipeline_cache.h"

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
    bool busy = false;  // between submit and finish; guarded by Handle::slotMu
    // the frame in flight
    uint32_t frame = 0;
    int qp = 0;
    bool imported = false, check = false, contended = false;
    double waitMs = 0, uploadMs = 0;
    std::vector<uint16_t> checkIn;
};
struct Handle {
    Slot slot[2];
    int slots = 0;
    std::mutex slotMu;
    std::condition_variable slotFree;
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
    std::atomic<bool> importWarned{false};
    std::atomic<bool> importEnabled{true};
    std::atomic<uint32_t> importedFrames{0};
};

void raise(JNIEnv* env, const std::string& msg) {
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) env->ThrowNew(cls, msg.c_str());
}

// Asset spirv/apv/<stage>_<format>.spv; raises and returns false when unusable.
bool readSpv(JNIEnv* env, AAssetManager* mgr, const char* stage, bool c422, std::vector<uint32_t>* code) {
    const std::string name = std::string("spirv/apv/") + stage + (c422 ? "_p210.spv" : "_p010.spv");
    AAsset* a = mgr ? AAssetManager_open(mgr, name.c_str(), AASSET_MODE_BUFFER) : nullptr;
    const off_t len = a ? AAsset_getLength(a) : 0;
    code->resize(size_t(len > 0 ? len : 0) / 4);
    const bool ok = len > 0 && len % 4 == 0 && AAsset_read(a, code->data(), size_t(len)) == len;
    if (a) AAsset_close(a);
    if (!ok) raise(env, "bad SPIR-V asset " + name);
    return ok;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeCreate(JNIEnv* env, jclass, jobject assets, jint width,
                                                      jint height, jboolean chroma422,
                                                      jstring cachePath, jboolean highPriority) {
    const bool c422 = chroma422 == JNI_TRUE;
    apv::EncoderConfig cfg;
    cfg.width = width;
    cfg.height = height;
    cfg.p010 = true;
    cfg.chroma422 = c422;
    AAssetManager* mgr = AAssetManager_fromJava(env, assets);
    std::vector<uint32_t> one, code, dct;  // one pass, or dct + code: the encoder picks by GPU
    if (!readSpv(env, mgr, "encode", c422, &one) || !readSpv(env, mgr, "code", c422, &code) ||
        !readSpv(env, mgr, "dct", c422, &dct)) return 0;
    cfg.spv = one.data();
    cfg.spvBytes = one.size() * 4;
    cfg.codeSpv = code.data();
    cfg.codeSpvBytes = code.size() * 4;
    cfg.dctSpv = dct.data();
    cfg.dctSpvBytes = dct.size() * 4;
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
            if (!warmed && !rawlens::vpc::save(dev, c, cacheFile.c_str())) LOGW("APV pipeline cache not saved");
        };
    }
    if (highPriority == JNI_TRUE) cfg.priority = apv::EncoderConfig::Priority::High;
    std::string err;
    apv::Encoder* enc = apv::Encoder::create(cfg, &err);
    const size_t warmedFirst = warmed;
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
                if (y < height / 4) v = int(rng >> 31) * 1023;  // longest blocks: full-range noise
                syn[size_t(y) * width + x] = uint16_t(std::min(1023, std::max(0, v)) << 6);
            }
        for (int y = 0; y < uvRows; ++y)
            for (int x = 0; x < width; ++x) {
                rng = rng * 1664525u + 1013904223u;
                int v = 512 + ((x & 1) ? (y - uvRows / 2) : (x / 2 - width / 4)) / 4 + int(rng >> 25) % 31 - 15;
                syn[size_t(width) * height + size_t(y) * width + x] = uint16_t(std::min(1023, std::max(0, v)) << 6);
            }
        const uint8_t* yb = reinterpret_cast<const uint8_t*>(syn.data());
        bool ok = true;
        std::string line;
        for (int qp : {0, 14, 26, 45}) {
            enc->uploadP010(yb, size_t(width) * 2, yb + size_t(width) * 2 * height, size_t(width) * 2);
            std::vector<uint8_t> au;
            apv::EncodeTimes tt;
            ok = enc->encode(qp, au, &tt, &err);
            line = "qp " + std::to_string(qp) + ": " +
                   (ok ? apv::selfCheckP010(syn.data(), width, height, qp, au, c422, &ok) : "encode failed: " + err);
            if (!ok) break;
            LOGI("APV GPU self-test %s", line.c_str());
        }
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
    LOGI("APV pipelines %.1f + %.1f ms (cache %zu bytes), %s priority, fence wait on the %s", enc->pipelineMs(),
         h->slots > 1 ? h->slot[1].enc->pipelineMs() : 0.0, warmedFirst, enc->highPriority() ? "high" : "default",
         enc->canWaitFd() ? "GPU" : "CPU");
    return reinterpret_cast<jlong>(h);
}

namespace {
void freeSlot(Handle* h, Slot* sl) {
    { std::lock_guard<std::mutex> l(h->slotMu); sl->busy = false; }
    h->slotFree.notify_all();
}
double msSince(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}
}  // namespace

// Submits one staging frame to a free encoder (waits for one if needed).
// Returns its slot, to be given to nativeFinish exactly once, or a negative
// code: -1 bad args, -2 lock failed, -3 submit failed, -5 this frame cannot
// wait on the GPU, or no encoder is free (only with waitFd >= 0: wait for the fence, then submit with
// -1). waitFd: sync fence of the GPU work writing the staging; not consumed.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeSubmit(JNIEnv* env, jclass, jlong handle, jobject p010,
                                                      jint yStrideB, jint uvStrideB, jint qp, jint waitFd) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h || !p010) return -1;
    AHardwareBuffer* src = AHardwareBuffer_fromHardwareBuffer(env, p010);
    if (!src || yStrideB < h->width * 2 || uvStrideB < h->width * 2) return -1;
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(src, &desc);
    const int uvRows = h->chroma422 ? h->height : (h->height + 1) / 2;
    const uint64_t need = uint64_t(yStrideB) * h->height + uint64_t(uvStrideB) * uvRows;
    if (desc.format != AHARDWAREBUFFER_FORMAT_BLOB || desc.width < need) return -1;
    // The CPU upload and the CPU check read the staging here, so it must be complete.
    const bool tight = yStrideB == h->width * 2 && uvStrideB == h->width * 2;
    const bool mayImport = tight && h->importEnabled.load();
    if (waitFd >= 0 && (kSelfCheck || !mayImport || !h->slot[0].enc->canWaitFd())) return -5;
    const auto tA = std::chrono::steady_clock::now();
    Slot* sl = nullptr;
    int index = -1;
    bool contended = false;
    {
        std::unique_lock<std::mutex> l(h->slotMu);
        for (;;) {
            for (int i = 0; i < h->slots && index < 0; ++i) if (!h->slot[i].busy) index = i;
            if (index >= 0) break;
            // The caller still has to wait for its fence and free the camera buffer.
            if (waitFd >= 0) return -5;
            contended = true;
            h->slotFree.wait(l);
        }
        sl = &h->slot[index];
        sl->busy = true;
    }
    sl->contended = contended;
    sl->waitMs = msSince(tA);
    const auto tB = std::chrono::steady_clock::now();
    constexpr uint32_t kCheckEvery = 300;
    sl->frame = h->encoded.load();
    sl->qp = qp;
    sl->check = kSelfCheck && sl->frame % kCheckEvery == 0 && !h->checking.exchange(true);
    std::string err;
    // Zero-copy: tight staging is imported into Vulkan once per buffer. Else lock + upload.
    sl->imported = !sl->check && mayImport && sl->enc->useInputAhb(src, &err);
    if (!sl->imported) {
        if (waitFd >= 0) { freeSlot(h, sl); return -5; }
        if (mayImport && !sl->check && !h->importWarned.exchange(true))
            LOGW("APV input import unavailable (%s); CPU upload path", err.empty() ? "no AHB import" : err.c_str());
        void* ptr = nullptr;
        if (AHardwareBuffer_lock(src, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &ptr) != 0 || !ptr) {
            if (sl->check) h->checking = false;
            freeSlot(h, sl);
            return -2;
        }
        const uint8_t* y = static_cast<const uint8_t*>(ptr);
        sl->enc->uploadP010(y, size_t(yStrideB), y + size_t(yStrideB) * h->height, size_t(uvStrideB));
        if (sl->check) {
            const int W = h->width, H = h->height;
            sl->checkIn.resize(size_t(W) * (H + uvRows));
            for (int r = 0; r < H; ++r) memcpy(&sl->checkIn[size_t(r) * W], y + size_t(r) * yStrideB, size_t(W) * 2);
            const uint8_t* uv = y + size_t(yStrideB) * H;
            for (int r = 0; r < uvRows; ++r)
                memcpy(&sl->checkIn[size_t(W) * H + size_t(r) * W], uv + size_t(r) * uvStrideB, size_t(W) * 2);
        }
        AHardwareBuffer_unlock(src, nullptr);
    }
    sl->uploadMs = msSince(tB);
    if (!sl->enc->submit(qp, waitFd, &err)) {
        LOGW("APV submit failed: %s", err.c_str());
        if (sl->check) h->checking = false;
        freeSlot(h, sl);
        return waitFd >= 0 ? -5 : -3;
    }
    h->encoded.fetch_add(1);
    return index;
}

// Waits for the frame in [index] and writes its sample into `out` (direct
// ByteBuffer, from position 0). Returns the size, or -1 bad args, -3 encode
// failed, -4 `out` too small. Null `out`: the frame is given up; returns 0
// once the GPU no longer reads the staging.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeFinish(JNIEnv* env, jclass, jlong handle, jint index, jobject out) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h || index < 0 || index >= h->slots) return -1;
    Slot* sl = &h->slot[index];
    uint8_t* dst = out ? static_cast<uint8_t*>(env->GetDirectBufferAddress(out)) : nullptr;
    const jlong cap = dst ? env->GetDirectBufferCapacity(out) : 0;
    const auto tA = std::chrono::steady_clock::now();
    std::string err;
    apv::EncodeTimes t;
    size_t written = 0;
    const bool ok = sl->enc->finish(dst, size_t(cap), &written, &t, &err);
    if (!ok || !dst) {
        if (!ok) LOGW("APV encode failed: %s", err.c_str());
        if (sl->check) h->checking = false;
        freeSlot(h, sl);
        return ok ? 0 : err.find("too small") != std::string::npos ? -4 : -3;
    }
    if (sl->check) {
        std::vector<uint8_t> gpuAu(dst, dst + written);
        std::thread([h, W = h->width, H = h->height, qp = sl->qp, fno = sl->frame, c422 = h->chroma422,
                     in = std::move(sl->checkIn), gpuAu = std::move(gpuAu)]() {
            bool same = false;
            std::string line = apv::selfCheckP010(in.data(), W, H, qp, gpuAu, c422, &same);
            const int run = ++h->checksRun, bad = same ? h->checksFailed.load() : ++h->checksFailed;
            if (same) LOGI("APV selfcheck frame %u (%d/%d bad): %s", fno, bad, run, line.c_str());
            else LOGW("APV selfcheck frame %u (%d/%d bad): %s", fno, bad, run, line.c_str());
            h->checking = false;
        }).detach();
    }
    if (t.grows) LOGI("APV output slots grown %dx (%.0f MB GPU memory)", t.grows, double(sl->enc->gpuBytes()) / 1e6);
    if (sl->imported) h->importedFrames++;
    {
        std::lock_guard<std::mutex> sg(h->statMu);
        h->gpuMs = h->gpuMs == 0 ? t.gpuMs : h->gpuMs * 0.9 + t.gpuMs * 0.1;
        h->wallMs = h->wallMs == 0 ? t.wallMs : h->wallMs * 0.9 + t.wallMs * 0.1;
        const double v[Handle::NS] = {sl->waitMs, sl->uploadMs, msSince(tA), 0, t.gpuMs};
        for (int i = 0; i < Handle::NS; ++i) { h->sum[i] += v[i]; if (v[i] > h->mx[i]) h->mx[i] = v[i]; }
        h->frames++;
        if (sl->contended) h->contended++;
    }
    freeSlot(h, sl);
    return jint(written);
}

// [gpu ms EMA, encode wall ms EMA, frames, contended, slots,
//  avg wait, upload, encode, out, gpu, max wait, upload, encode, out, gpu]
// The window (frames, avg, max) resets on each call.
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeTimes(JNIEnv* env, jclass, jlong handle) {
    auto* h = reinterpret_cast<Handle*>(handle);
    constexpr int kN = 5 + 2 * Handle::NS;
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
        h->frames = 0; h->contended = 0;
    }
    jfloatArray a = env->NewFloatArray(jsize(kN));
    if (a) env->SetFloatArrayRegion(a, 0, jsize(kN), v);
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
    LOGI("APV selfcheck summary: %d/%d frames mismatched; %u/%u frames zero-copy input", h->checksFailed.load(),
         h->checksRun.load(), h->importedFrames.load(), h->encoded.load());
    for (Slot& sl : h->slot) {
        {
            std::unique_lock<std::mutex> l(h->slotMu);
            h->slotFree.wait(l, [&] { return !sl.busy; });
        }
        delete sl.enc;
        sl.enc = nullptr;
    }
    delete h;
}

// Test/diagnostic switch: false = always lock + CPU upload (the old input path).
extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeSetZeroCopyInput(JNIEnv*, jclass, jlong handle, jboolean on) {
    if (auto* h = reinterpret_cast<Handle*>(handle)) h->importEnabled = on == JNI_TRUE;
}
