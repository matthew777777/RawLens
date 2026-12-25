// SPDX-License-Identifier: Apache-2.0
// MFSRv2 inside an Android app: RAW16 frames in memory -> linear RGB, or the merged Bayer frame (CFA). Same code as the command-line tool with
// --native --fast; errors throw (fatal.hpp) and end here as a null result, so the caller can use another merge.
#include "../tools/nodes_main.cpp"

#include <android/log.h>
#include <jni.h>

namespace {
#include "mfsrv2_spv.inc"   // const mfsrv2::SpvEntry kSpv[]

std::mutex oneAtATime;      // the tool's switches are globals
std::string lastError;

struct Job {
    std::vector<const uint16_t*> frames;
    int W, H, stride, flipX, flipY, S, output;      // output 0 = auto (selector), 1 = RGB (no selector), 2 = CFA
    float black[4], white;                          // sensor order, row-major 2 x 2
    std::string dir, weights, cache;
    bool warm = false;                              // only to fill the pipeline cache: behind everything else on the GPU
};

float* merge(const Job& j) {
    const int F = (int)j.frames.size(), W = j.W, H = j.H;
    const size_t N = (size_t)W * H;
    fast = rgbOnly = noDump = true, stripRows = 256, robOpening = 0, learned = {};
    wantClean = j.output == 2;
    if (j.output == 1) unsetenv("MFSRV2_SELECT");
    else setenv("MFSRV2_SELECT", j.weights.c_str(), 1);
    std::vector<uint16_t> raw(N * F);
    cpu::rows(H, [&](int y) {                       // mirrored so that red is the first sample (RGGB)
        for (int n = 0; n < F; ++n) {
            const uint16_t* s = j.frames[(size_t)n] + (size_t)(j.flipY ? H - 1 - y : y) * j.stride;
            uint16_t* d = &raw[N * n + (size_t)y * W];
            if (j.flipX) for (int x = 0; x < W; ++x) d[x] = s[W - 1 - x];
            else std::memcpy(d, s, (size_t)W * 2);
        }
    });
    Fixture f;
    f.F = F, f.H = H, f.W = W, f.S = j.S, f.crossCheck = 1, f.white = j.white;
    f.raw.shape = {(size_t)F, (size_t)H, (size_t)W}, f.raw.p = raw.data();
    double top = 0;
    for (int i = 0; i < 4; ++i) f.black[i] = j.black[((i >> 1) ^ j.flipY) * 2 + ((i & 1) ^ j.flipX)], top = std::max(top, f.black[i]);
    f.floor = 1.0 / (12.0 * (f.white - top) * (f.white - top));
    Push& p = f.push;                               // the option set of an MFSRv2 run (python pipeline.mfsrv2); noise, tables, SNR-dependent
    p.W = W, p.H = H, p.S = j.S, p.T = 16, p.L = f.mcL;     // parameters and motion are computed by the run itself
    p.kStretch = 4, p.kShrink = 2, p.tBias = 0.12f, p.sMoving = 2, p.sStatic = 12, p.mTh = 0.8f, p.rMax = (float)(8.0 * (F - 1) / 19.0);   // D40
    cpu::AlignOptions& o = f.align;
    o.T = 16, o.zeroEdge = false, o.dual = o.exposure = o.noiseGate = o.cameraPrior = o.consensus = true;
    o.greyGain = 0.18898005074960422, o.floor = f.floor;
    const double g[4] = {1, 0.3081051040229288, 0.01967972611356699, 0.0013918881609401245}, c[4] = {4.066652076219413, 2.3494454188508898, 2.1495347809765053, 1.9791401854208093};
    static_assert(cpu::kLevels == 4);
    for (int i = 0; i < 4; ++i) o.pyrGain[i] = g[i], o.pyrCorr[i] = c[i];

    Context::Options opt;
    // Default queue priority: the viewfinder's own queue is high. Low cost 4-8 s of 19 with the viewfinder on (Mali-G615, 2026-12-23).
    opt.pipelineCachePath = j.cache;
    if (j.warm) opt.priority = -1;
    Gpu gpu(opt, "");
    struct Release { Fixture& f; ~Release() { f.aligner.reset(), f.net.reset(), f.track.reset(); if (f.meanRaw.valid()) f.meanRaw.wait(); } } release{f};   // images go before the GPU does, after a failure too
    say("%s\n", gpu.ctx.describe().c_str());
    runNoiseFit(f, j.dir, j.dir, true, &gpu);
    runNoise(f, j.dir, true);
    runAlign<float>(f, j.dir, j.dir, &gpu);
    std::unique_ptr<float, void (*)(void*)> out(nullptr, std::free);
    resultSink = [&](const Pixels& v, int w, int h, bool clean, int first, int end) {
        const int n = clean ? 1 : 3;
        if (!first) out.reset(static_cast<float*>(std::malloc((size_t)w * h * n * sizeof(float))));
        if (!out) fatal(1, "no memory for the %d x %d result", w, h);
        cpu::rows(end - first, [&](int r) {
            const int y = first + r;
            float* d = out.get() + (size_t)(j.flipY ? h - 1 - y : y) * w * n;
            for (int x = 0; x < w; ++x) {
                float t[3];
                toFloat(t, &v.v[((size_t)y * w + x) * 3], 3);
                if (!std::isfinite(t[0]) || !std::isfinite(t[1]) || !std::isfinite(t[2])) t[0] = t[1] = t[2] = 0;
                float* q = d + (size_t)(j.flipX ? w - 1 - x : x) * n;
                if (clean) q[0] = t[(y & 1) + (x & 1)];
                else q[0] = t[0], q[1] = t[1], q[2] = t[2];
            }
        });
    };
    runStrips(f, j.dir, gpu);
    gpu.reportPipes();
    if (!j.cache.empty()) gpu.ctx.savePipelineCache();
    if (!out) fatal(1, "the merge gave no image");
    return out.release();
}
std::string str(JNIEnv* e, jstring s) { const char* c = e->GetStringUTFChars(s, nullptr); std::string r(c ? c : ""); e->ReleaseStringUTFChars(s, c); return r; }
// One merge with the app's switches set; null and lastError on failure. The caller holds oneAtATime.
float* guarded(JNIEnv* env, const Job& j, jobjectArray lab) {
    sink() = [](const char* s) { __android_log_print(ANDROID_LOG_INFO, "RawLensMfsrv2", "%s", s); };
    embeddedSpv() = kSpv;
    std::vector<std::string> set;                   // the app's lab: "MFSRV2_X=value" switches, for this merge only
    for (jsize i = 0, m = lab ? env->GetArrayLength(lab) : 0; i < m; ++i) {
        jstring e = (jstring)env->GetObjectArrayElement(lab, i);
        const std::string kv = str(env, e);
        env->DeleteLocalRef(e);
        const size_t q = kv.find('=');
        if (kv.rfind("MFSRV2_", 0) != 0 || q == std::string::npos) continue;
        set.push_back(kv.substr(0, q)), setenv(set.back().c_str(), kv.c_str() + q + 1, 1);
        say("lab %s\n", kv.c_str());
    }
    float* out = nullptr;
    try {
        // a thread of its own: its lower CPU priority reaches the merge's helpers and ends with it
        out = std::async(std::launch::async, [&] { setpriority(PRIO_PROCESS, 0, 10); return merge(j); }).get();
    } catch (const std::exception& e) {
        lastError = e.what();
        say("failed: %s\n", e.what());
    }
    resultSink = nullptr;
    for (auto& k : set) unsetenv(k.c_str());
    return out;
}
}  // namespace

// Merges the made-up burst of warm.hpp, so that the first photo finds its shaders compiled. False: nativeLastError.
extern "C" JNIEXPORT jboolean JNICALL Java_com_matthew_rawlens_Mfsrv2Bridge_nativePrewarm(JNIEnv* env, jclass, jint scale, jint output,
        jstring dir, jstring weights, jstring cache, jobjectArray lab) {
    std::lock_guard<std::mutex> l(oneAtATime);
    lastError.clear();
    Job j{{}, kWarmSize, kWarmSize, kWarmSize, 0, 0, output == 2 ? 1 : scale, output, {64, 64, 64, 64}, 1023, str(env, dir), str(env, weights), str(env, cache)};
    j.warm = true;
    const std::vector<uint16_t> raw = warmBurst(j.black, j.white);
    for (int n = 0; n < kWarmFrames; ++n) j.frames.push_back(raw.data() + (size_t)n * kWarmSize * kWarmSize);
    float* out = guarded(env, j, lab);
    std::free(out);
    return out != nullptr;
}

extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_Mfsrv2Bridge_nativeMerge(JNIEnv* env, jclass, jobjectArray frames, jint w, jint h, jint stridePx,
        jint flipX, jint flipY, jfloatArray black, jfloat white, jint scale, jint output, jstring dir, jstring weights, jstring cache, jobjectArray lab) {
    std::lock_guard<std::mutex> l(oneAtATime);
    lastError.clear();
    Job j{{}, w, h, stridePx, flipX, flipY, output == 2 ? 1 : scale, output, {}, white, str(env, dir), str(env, weights), str(env, cache)};
    const jsize n = env->GetArrayLength(frames);
    for (jsize i = 0; i < n; ++i) {
        jobject b = env->GetObjectArrayElement(frames, i);
        const void* a = b ? env->GetDirectBufferAddress(b) : nullptr;
        const jlong bytes = b ? env->GetDirectBufferCapacity(b) : 0;
        env->DeleteLocalRef(b);
        if (!a || bytes < ((jlong)stridePx * (h - 1) + w) * 2) { lastError = "a frame has no readable samples"; return nullptr; }
        j.frames.push_back(static_cast<const uint16_t*>(a));
    }
    if (n < 2 || w < 256 || h < 256 || ((w | h) & 1) || stridePx < w || env->GetArrayLength(black) != 4 || (scale != 1 && scale != 2)) { lastError = "unsupported burst"; return nullptr; }
    env->GetFloatArrayRegion(black, 0, 4, j.black);
    float* out = guarded(env, j, lab);
    if (!out) return nullptr;
    const jlong S = j.S, values = (jlong)w * h * (output == 2 ? 1 : 3 * S * S);
    jobject r = env->NewDirectByteBuffer(out, values * 4);
    if (!r) std::free(out);
    return r;
}

// The noise of the last merge: "fit" (measured, worth keeping), "known" (MFSRV2_KNOWN_NOISE was used) or "weak", then a and b of R, G, B and
// log(flat patches / noise). Empty after a failure.
extern "C" JNIEXPORT jstring JNICALL Java_com_matthew_rawlens_Mfsrv2Bridge_nativeNoiseReport(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> l(oneAtATime);
    return env->NewStringUTF(lastError.empty() ? noiseReport.c_str() : "");
}

extern "C" JNIEXPORT jstring JNICALL Java_com_matthew_rawlens_Mfsrv2Bridge_nativeLastError(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> l(oneAtATime);
    return env->NewStringUTF(lastError.c_str());
}
