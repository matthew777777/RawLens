// SPDX-License-Identifier: GPL-3.0-or-later
//
// Fast CPU fallback for the RAW viewfinder: 2x2 Bayer quad -> canonical
// R/Gr/Gb/B bytes, normalized in Q6 fixed-point integer exactly like the
// zero-copy GPU tiers (VfLevels.kt: same formula, same ints, so bytes agree
// by construction). Replaces the old float sampler; integer needs no SIMD
// to win here (the strided Bayer gather is latency-bound at ~77 ns/sample,
// dwarfing arithmetic), so one scalar core serves ARMv7/ARM64/x86 alike.
//
// Two tiers, selected by stride:
//  - packed (pixelStride == 2, even rowStride): direct uint16 row access;
//  - generic: scalar byte-addressed loop for exotic HAL strides.
//
// Threading: output rows are split into bands over a persistent pool
// (caller + 3 workers, created once, no per-frame spawn). Bands are
// disjoint by construction. All plane access ends before return.
#include <jni.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "vf_linear_sample.h"

#include <android/log.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#define LOG_TAG "RawLensVfCpu"
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

// Result codes mirrored in VfCpuNeon.
#define VF_CPU_OK 0
#define VF_CPU_BAD_ARGUMENT 1
#define VF_CPU_OVERFLOW 2
#define VF_CPU_NOT_DIRECT 3

// Maximum VF extent per axis. Must match VfCpuNeon.MAX_EDGE (Kotlin validates
// first; this is the native backstop).
#define VF_CPU_MAX_EDGE 1080

// Q6 fixed-point scale (VfLevels.SCALE) and denominator backstop
// (VfLevels.MAX_DEN_Q): denQ in [1, MAX] keeps num * 255 in int32.
#define VF_Q6_SCALE 64
#define VF_Q6_MAX_DEN (65535 * VF_Q6_SCALE)

// Bands per dispatch: the caller plus persistent workers. Four matches the
// PhotonCamera reference and spreads the gather over little/big cores.
#define VF_CPU_THREADS 4

namespace vfcpu {

struct SuperpixelJob {
    bool packed;
    int mipiBits;  // 10/12/14: camera-packed rows read in place; 0 = 16-bit samples
    const uint16_t* src16;
    const uint8_t* src8;
    int shortsPerRow;
    int rowStride;
    int pixelStride;
    int left;
    int top;
    int width;
    int height;
    int step;
    int dx[4];
    int dy[4];
    int ch[4];
    int blackQ[4];
    int denQ[4];
    uint8_t* dst;
    bool halfOutput;
};

// Q6 normalize (VfLevels.normalizeByte): num = code*64 - blackQ;
// 0 below black, 255 at/above white, round-half-up between. All
// intermediates fit int32 (denQ <= 65535*64 by validation).
inline uint8_t normalizeInt(uint16_t code, int blackQ, int denQ) {
    const int num = static_cast<int>(code) * VF_Q6_SCALE - blackQ;
    if (num <= 0) return 0;
    if (num >= denQ) return 255;
    return static_cast<uint8_t>((num * 255 + denQ / 2) / denQ);
}

// Keep sensor precision until lens/WB/CCM. The legacy byte API is retained
// for callers that explicitly request bytes; the live VF requests half floats.
inline void storeSample(uint8_t* px, int c, uint16_t code, int blackQ, int denQ, bool halfOutput) {
    if (!halfOutput) { px[c] = normalizeInt(code, blackQ, denQ); return; }
    const uint16_t half = vflinear::toHalf(vflinear::normalize(code, blackQ, denQ));
    memcpy(px + c * 2, &half, sizeof(half));
}

// Packed band [y0, y1): pixelStride == 2, rowStride even. Each output row
// reads two adjacent source rows; per output pixel the 4 sites are permuted
// into canonical order by dx/dy. Row prefetch + threads keep the gather fed.
void packedBand(const SuperpixelJob& job, int y0, int y1) {
    const uint16_t* src = job.src16;
    const int shortsPerRow = job.shortsPerRow;
    const int left = job.left;
    const int top = job.top;
    const int width = job.width;
    const int step = job.step;
    uint8_t* dst = job.dst;
    for (int y = y0; y < y1; ++y) {
        const int quadTop = top + y * step;
        const uint16_t* row0 = src + static_cast<ptrdiff_t>(quadTop) * shortsPerRow;
        const uint16_t* row1 = row0 + shortsPerRow;
        uint8_t* outRow = dst + static_cast<ptrdiff_t>(y) * width * (job.halfOutput ? 8 : 4);
        for (int x = 0; x < width; ++x) {
            if ((x & 7) == 0) {
                // ~512 B ahead on both source rows, streaming hint: each
                // source row is visited once (step >= 2, disjoint bands),
                // so prefetched lines must not displace anything cached.
                // PRFM never faults, so no bounds check needed.
                __builtin_prefetch(row0 + left + x * step + 256, 0, 0);
                __builtin_prefetch(row1 + left + x * step + 256, 0, 0);
            }
            const int ql = left + x * step;
            uint8_t* px = outRow + x * (job.halfOutput ? 8 : 4);
            for (int c = 0; c < 4; ++c) {
                const uint16_t* row = (job.dy[c] == 0) ? row0 : row1;
                const int ch = job.ch[c];
                storeSample(px, c, row[ql + job.dx[c]], job.blackQ[ch], job.denQ[ch], job.halfOutput);
            }
        }
    }
}

// Generic band [y0, y1) for exotic strides: byte-addressed scalar loads.
// Correctness first, HALs never take this path in practice.
void genericBand(const SuperpixelJob& job, int y0, int y1) {
    const uint8_t* src = job.src8;
    const int rowStride = job.rowStride;
    const int pixelStride = job.pixelStride;
    const int left = job.left;
    const int top = job.top;
    const int width = job.width;
    const int step = job.step;
    uint8_t* dst = job.dst;
    for (int y = y0; y < y1; ++y) {
        const int quadTop = top + y * step;
        uint8_t* outRow = dst + static_cast<ptrdiff_t>(y) * width * (job.halfOutput ? 8 : 4);
        for (int x = 0; x < width; ++x) {
            const int ql = left + x * step;
            uint8_t* px = outRow + x * (job.halfOutput ? 8 : 4);
            for (int c = 0; c < 4; ++c) {
                const int sx = ql + job.dx[c];
                const int sy = quadTop + job.dy[c];
                uint16_t code = 0;
                memcpy(&code,
                       src + static_cast<ptrdiff_t>(sy) * rowStride +
                           static_cast<ptrdiff_t>(sx) * pixelStride,
                       sizeof(code));
                // Sensor planes are little-endian; NDK targets are LE.
                // No byteswap needed (verified on arm64/armv7/x86_64).
                const int ch = job.ch[c];
                storeSample(px, c, code, job.blackQ[ch], job.denQ[ch], job.halfOutput);
            }
        }
    }
}

// One sample of a camera-packed row (Android RAW10 / RAW12 / RAW14 byte layout).
template <int Bits>
inline uint16_t mipiCode(const uint8_t* row, int x) {
    if (Bits == 10) {
        const uint8_t* p = row + (x >> 2) * 5;
        return static_cast<uint16_t>((p[x & 3] << 2) | ((p[4] >> (2 * (x & 3))) & 3));
    }
    if (Bits == 12) {
        const uint8_t* p = row + (x >> 1) * 3;
        return static_cast<uint16_t>((p[x & 1] << 4) | ((p[2] >> (4 * (x & 1))) & 15));
    }
    const uint8_t* p = row + (x >> 2) * 7;
    const uint32_t low = p[4] | (uint32_t{p[5]} << 8) | (uint32_t{p[6]} << 16);
    return static_cast<uint16_t>((p[x & 3] << 6) | ((low >> (6 * (x & 3))) & 63));
}

// Bytes of a packed row up to and including sample x.
inline long long mipiBytesThrough(long long x, int bits) {
    return bits == 10 ? (x / 4 + 1) * 5 : bits == 12 ? (x / 2 + 1) * 3 : (x / 4 + 1) * 7;
}

// Camera-packed band [y0, y1): decodes only the four samples of each shown quad, so skipped
// rows are never read and no RAW16 copy of the frame is written.
template <int Bits>
void mipiBand(const SuperpixelJob& job, int y0, int y1) {
    const int pixelBytes = job.halfOutput ? 8 : 4;
    for (int y = y0; y < y1; ++y) {
        const uint8_t* row0 = job.src8 + static_cast<ptrdiff_t>(job.top + y * job.step) * job.rowStride;
        const uint8_t* rows[2] = {row0, row0 + job.rowStride};
        uint8_t* px = job.dst + static_cast<ptrdiff_t>(y) * job.width * pixelBytes;
        for (int x = 0; x < job.width; ++x, px += pixelBytes) {
            const int ql = job.left + x * job.step;
            if ((x & 7) == 0) {
                const ptrdiff_t ahead = static_cast<ptrdiff_t>(ql) * Bits / 8 + 512;
                __builtin_prefetch(rows[0] + ahead, 0, 0);
                __builtin_prefetch(rows[1] + ahead, 0, 0);
            }
            for (int c = 0; c < 4; ++c) {
                const int ch = job.ch[c];
                storeSample(px, c, mipiCode<Bits>(rows[job.dy[c]], ql + job.dx[c]),
                            job.blackQ[ch], job.denQ[ch], job.halfOutput);
            }
        }
    }
}

void runBand(const SuperpixelJob& job, int y0, int y1) {
    if (job.mipiBits == 10) mipiBand<10>(job, y0, y1);
    else if (job.mipiBits == 12) mipiBand<12>(job, y0, y1);
    else if (job.mipiBits == 14) mipiBand<14>(job, y0, y1);
    else if (job.packed) packedBand(job, y0, y1);
    else genericBand(job, y0, y1);
}

// Persistent worker pool: per-frame thread spawn costs more than the bands
// themselves at VF sizes, so workers sleep on a CV between dispatches. They
// live for the process lifetime (detached, never joined) and are only ever
// created here, under the dispatch mutex.
std::mutex gDispatchMutex;  // serializes copyNative calls: one shared job
std::mutex gWorkMutex;
std::condition_variable gWorkCv;
std::condition_variable gDoneCv;
SuperpixelJob gJob;
unsigned gGeneration = 0;
int gDoneCount = 0;
int gTotalBands = 0;
int gLiveWorkers = 0;
bool gPoolTried = false;

void workerMain(int band) {
    unsigned seen = 0;
    for (;;) {
        SuperpixelJob job{};
        int y0 = 0, y1 = 0;
        {
            std::unique_lock<std::mutex> lock(gWorkMutex);
            gWorkCv.wait(lock, [&] { return gGeneration != seen; });
            seen = gGeneration;
            if (band < gTotalBands) {
                job = gJob;
                y0 = (band * gJob.height) / gTotalBands;
                y1 = ((band + 1) * gJob.height) / gTotalBands;
            }
        }
        if (y1 > y0) {
            runBand(job, y0, y1);
        }
        {
            std::lock_guard<std::mutex> lock(gWorkMutex);
            ++gDoneCount;
        }
        gDoneCv.notify_one();
    }
}

// Caller holds gDispatchMutex. Idempotent; any failure pins single-threaded
// mode for the process lifetime.
void ensurePoolLocked() {
    if (gPoolTried) return;
    gPoolTried = true;
    for (int i = 1; i < VF_CPU_THREADS; ++i) {
        try {
            std::thread(workerMain, i).detach();
            ++gLiveWorkers;
        } catch (...) {
            LOGW("vf-cpu: worker %d failed to start; fewer bands", i);
            break;
        }
    }
}

int runThreaded(const SuperpixelJob& job) {
    std::lock_guard<std::mutex> dispatchLock(gDispatchMutex);
    ensurePoolLocked();
    const int bands = std::min(1 + gLiveWorkers, job.height);
    if (bands <= 1) {
        runBand(job, 0, job.height);
        return VF_CPU_OK;
    }
    {
        std::lock_guard<std::mutex> lock(gWorkMutex);
        gJob = job;
        gTotalBands = bands;
        gDoneCount = 0;
        ++gGeneration;
    }
    gWorkCv.notify_all();
    // Caller runs band 0 inline. Every live worker counts done exactly once
    // per generation (idlers with band >= bands do no work but still count),
    // and the caller waits for all of them, so no completion can leak into
    // the next dispatch's counter.
    const int band0End = job.height / bands;
    runBand(job, 0, band0End);
    {
        std::unique_lock<std::mutex> lock(gWorkMutex);
        gDoneCv.wait(lock, [&] { return gDoneCount >= gLiveWorkers; });
    }
    return VF_CPU_OK;
}

}  // namespace vfcpu

// mipiBits 0: 16-bit samples pixelStride bytes apart; 10/12/14: camera-packed rows (pixelStride unused).
static jint copyQuads(
    JNIEnv* env, jobject srcBuf, jint srcOffset, jint rowStride,
    jint pixelStride, jint mipiBits, jint left, jint top, jint width, jint height, jint step,
    jintArray channels, jintArray levels, jobject dstBuf, jint dstOffset, jboolean halfOutput) {
    if (!srcBuf || !dstBuf || !channels || !levels) return VF_CPU_BAD_ARGUMENT;
    if (env->GetArrayLength(channels) != 4 ||
        env->GetArrayLength(levels) != 8) {
        return VF_CPU_BAD_ARGUMENT;
    }
    if ((left & 1) != 0 || (top & 1) != 0 || step < 2 || (step & 1) != 0 ||
        width <= 0 || height <= 0 || width > VF_CPU_MAX_EDGE || height > VF_CPU_MAX_EDGE ||
        rowStride <= 0 || pixelStride <= 0 || srcOffset < 0 || dstOffset < 0) {
        return VF_CPU_BAD_ARGUMENT;
    }
    uint8_t* srcBase =
        static_cast<uint8_t*>(env->GetDirectBufferAddress(srcBuf));
    uint8_t* dstBase =
        static_cast<uint8_t*>(env->GetDirectBufferAddress(dstBuf));
    if (!srcBase || !dstBase) return VF_CPU_NOT_DIRECT;
    const jlong srcCap = env->GetDirectBufferCapacity(srcBuf);
    const jlong dstCap = env->GetDirectBufferCapacity(dstBuf);
    if (srcCap < 0 || dstCap < 0) return VF_CPU_NOT_DIRECT;

    jint chOf[4];
    jint q6[8];
    env->GetIntArrayRegion(channels, 0, 4, chOf);
    env->GetIntArrayRegion(levels, 0, 8, q6);
    if (env->ExceptionCheck()) return VF_CPU_BAD_ARGUMENT;
    for (int c = 0; c < 4; ++c) {
        if (chOf[c] < 0 || chOf[c] > 3) {
            return VF_CPU_BAD_ARGUMENT;
        }
    }
    // Q6 backstop (Kotlin computes the levels; this guards the ABI):
    // blackQ >= 0, denQ >= 1 (no division by zero) and <= MAX (no
    // num*255 overflow in 32 bit).
    for (int i = 0; i < 4; ++i) {
        if (q6[i] < 0 || q6[4 + i] <= 0 || q6[4 + i] > VF_Q6_MAX_DEN) {
            return VF_CPU_BAD_ARGUMENT;
        }
    }
    int dx[4], dy[4], ch[4];
    for (int c = 0; c < 4; ++c) {
        ch[c] = chOf[c];
        dx[c] = chOf[c] % 2;
        dy[c] = chOf[c] / 2;
    }

    // Bounds-check the last visited sample up front; the hot loops stay bare.
    const long long lastX = static_cast<long long>(left) +
                            static_cast<long long>(width - 1) * step + 1;
    const long long lastY = static_cast<long long>(top) +
                            static_cast<long long>(height - 1) * step + 1;
    if (lastX < 0 || lastY < 0) return VF_CPU_BAD_ARGUMENT;
    const long long needOut =
        static_cast<long long>(dstOffset) +
        static_cast<long long>(width) * height * (halfOutput ? 8 : 4);
    if (needOut > dstCap) return VF_CPU_OVERFLOW;

    vfcpu::SuperpixelJob job{};
    job.halfOutput = halfOutput;
    job.left = left;
    job.top = top;
    job.width = width;
    job.height = height;
    job.step = step;
    for (int c = 0; c < 4; ++c) {
        job.dx[c] = dx[c];
        job.dy[c] = dy[c];
        job.ch[c] = ch[c];
    }
    for (int i = 0; i < 4; ++i) {
        job.blackQ[i] = q6[i];
        job.denQ[i] = q6[4 + i];
    }
    uint8_t* src = srcBase + srcOffset;
    uint8_t* dst = dstBase + dstOffset;
    job.dst = dst;
    if (mipiBits != 0) {
        const long long need = srcOffset + lastY * rowStride + vfcpu::mipiBytesThrough(lastX, mipiBits);
        if (vfcpu::mipiBytesThrough(lastX, mipiBits) > rowStride || need > srcCap) return VF_CPU_OVERFLOW;
        job.mipiBits = mipiBits;
        job.src8 = src;
        job.rowStride = rowStride;
        return vfcpu::runThreaded(job);
    }
    if (pixelStride == 2 && (rowStride & 1) == 0) {
        const long long shortsPerRow = rowStride / 2;
        const long long needShorts = lastY * shortsPerRow + lastX + 1;
        if (srcOffset + needShorts * 2 > srcCap) return VF_CPU_OVERFLOW;
        job.packed = true;
        job.src16 = reinterpret_cast<const uint16_t*>(src);
        job.shortsPerRow = static_cast<int>(shortsPerRow);
        return vfcpu::runThreaded(job);
    }
    const long long needSrc = static_cast<long long>(srcOffset) +
                              lastY * rowStride + lastX * pixelStride + 2;
    if (needSrc > srcCap) return VF_CPU_OVERFLOW;
    job.packed = false;
    job.src8 = src;
    job.rowStride = rowStride;
    job.pixelStride = pixelStride;
    return vfcpu::runThreaded(job);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfCpuNeon_copyNative(
    JNIEnv* env, jobject, jobject srcBuf, jint srcOffset, jint rowStride,
    jint pixelStride, jint left, jint top, jint width, jint height, jint step,
    jintArray channels, jintArray levels, jobject dstBuf, jint dstOffset, jboolean halfOutput) {
    return copyQuads(env, srcBuf, srcOffset, rowStride, pixelStride, 0, left, top, width, height,
                     step, channels, levels, dstBuf, dstOffset, halfOutput);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfCpuNeon_copyPackedNative(
    JNIEnv* env, jobject, jobject srcBuf, jint srcOffset, jint rowStride,
    jint bits, jint left, jint top, jint width, jint height, jint step,
    jintArray channels, jintArray levels, jobject dstBuf, jint dstOffset, jboolean halfOutput) {
    if (bits != 10 && bits != 12 && bits != 14) return VF_CPU_BAD_ARGUMENT;
    return copyQuads(env, srcBuf, srcOffset, rowStride, 1, bits, left, top, width, height,
                     step, channels, levels, dstBuf, dstOffset, halfOutput);
}

namespace vfcpu {

// RAW10: 4 pixels in 5 bytes, top 8 bits first, low 2 bits shared in byte 4.
static void unpackRow10(const uint8_t* s, uint16_t* d, int width) {
    int x = 0;
#if defined(__aarch64__)
    static const uint8_t kHigh[16] = {0, 255, 1, 255, 2, 255, 3, 255, 5, 255, 6, 255, 7, 255, 8, 255};
    static const uint8_t kLow[16] = {4, 255, 4, 255, 4, 255, 4, 255, 9, 255, 9, 255, 9, 255, 9, 255};
    static const int16_t kShift[8] = {0, -2, -4, -6, 0, -2, -4, -6};
    const uint8x16_t high = vld1q_u8(kHigh), low = vld1q_u8(kLow);
    const int16x8_t shift = vld1q_s16(kShift);
    const uint16x8_t three = vdupq_n_u16(3);
    // Each step loads 16 bytes but uses 10: stop while the load stays inside the row.
    const int rowBytes = width / 4 * 5;
    for (int b = 0; b + 16 <= rowBytes; b += 10, x += 8) {
        const uint8x16_t v = vld1q_u8(s + b);
        const uint16x8_t hi = vreinterpretq_u16_u8(vqtbl1q_u8(v, high));
        const uint16x8_t lo = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, low)), shift);
        vst1q_u16(d + x, vorrq_u16(vshlq_n_u16(hi, 2), vandq_u16(lo, three)));
    }
#endif
    for (; x + 4 <= width; x += 4) {
        const uint8_t* p = s + x / 4 * 5;
        for (int i = 0; i < 4; ++i)
            d[x + i] = static_cast<uint16_t>((p[i] << 2) | ((p[4] >> (2 * i)) & 3));
    }
}

// RAW12: 2 pixels in 3 bytes, low nibbles shared in byte 2.
static void unpackRow12(const uint8_t* s, uint16_t* d, int width) {
    int x = 0;
#if defined(__aarch64__)
    for (; x + 16 <= width; x += 16) {
        const uint8x8x3_t v = vld3_u8(s + x / 2 * 3);
        uint16x8x2_t o;
        o.val[0] = vorrq_u16(vshll_n_u8(v.val[0], 4), vmovl_u8(vand_u8(v.val[2], vdup_n_u8(15))));
        o.val[1] = vorrq_u16(vshll_n_u8(v.val[1], 4), vmovl_u8(vshr_n_u8(v.val[2], 4)));
        vst2q_u16(d + x, o);
    }
#endif
    for (; x + 2 <= width; x += 2) {
        const uint8_t* p = s + x / 2 * 3;
        d[x] = static_cast<uint16_t>((p[0] << 4) | (p[2] & 15));
        d[x + 1] = static_cast<uint16_t>((p[1] << 4) | (p[2] >> 4));
    }
}

// RAW14: four high bytes followed by four six-bit tails.
static void unpackRow14(const uint8_t* s, uint16_t* d, int width) {
    for (int x = 0; x < width; x += 4, s += 7) {
        const uint32_t low = s[4] | (uint32_t{s[5]} << 8) | (uint32_t{s[6]} << 16);
        for (int i = 0; i < 4; ++i)
            d[x + i] = static_cast<uint16_t>((s[i] << 6) | ((low >> (6 * i)) & 63));
    }
}

}  // namespace vfcpu

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfCpuNeon_unpackNative(
    JNIEnv* env, jobject, jobject srcBuf, jint srcOffset, jint rowStride,
    jobject dstBuf, jint width, jint height, jint bits) {
    if (!srcBuf || !dstBuf || width <= 0 || width % 4 != 0 || height <= 0 || srcOffset < 0 ||
        (bits != 10 && bits != 12 && bits != 14)) return VF_CPU_BAD_ARGUMENT;
    const auto* src = static_cast<const uint8_t*>(env->GetDirectBufferAddress(srcBuf));
    auto* dst = static_cast<uint16_t*>(env->GetDirectBufferAddress(dstBuf));
    if (!src || !dst) return VF_CPU_NOT_DIRECT;
    const int64_t rowBytes = static_cast<int64_t>(width) * bits / 8;
    if (rowStride < rowBytes ||
        srcOffset + static_cast<int64_t>(height - 1) * rowStride + rowBytes >
            env->GetDirectBufferCapacity(srcBuf) ||
        static_cast<int64_t>(width) * height * 2 > env->GetDirectBufferCapacity(dstBuf))
        return VF_CPU_OVERFLOW;
    for (int y = 0; y < height; ++y) {
        const uint8_t* s = src + srcOffset + static_cast<int64_t>(y) * rowStride;
        uint16_t* d = dst + static_cast<int64_t>(y) * width;
        if (bits == 10) vfcpu::unpackRow10(s, d, width);
        else if (bits == 12) vfcpu::unpackRow12(s, d, width);
        else vfcpu::unpackRow14(s, d, width);
    }
    return VF_CPU_OK;
}

// ---- Merge input staging (MergeInputStaging.kt) -------------------------------------------
// A burst's RAW16 camera planes are copied out so the camera gets its buffers back while the
// merge waits. Destinations are allocated first (the only step that can fail), so the copies
// themselves cannot fail and each camera Image can be released right after its own copy.
// Packed output is Android's MIPI RAW10/RAW12 layout, read back by RawPackedUnpacker / unpackNative.

namespace {
bool stageGeometry(JNIEnv* env, jobject src, jint offset, jint rowStridePx, jint w, jint h,
                   const uint16_t** out) {
    if (!src || offset < 0 || offset % 2 || w <= 0 || h <= 0 || rowStridePx < w) return false;
    const auto* base = static_cast<const uint8_t*>(env->GetDirectBufferAddress(src));
    if (!base) return false;
    const int64_t need = offset + (static_cast<int64_t>(h - 1) * rowStridePx + w) * 2;
    if (need > env->GetDirectBufferCapacity(src)) return false;
    *out = reinterpret_cast<const uint16_t*>(base + offset);
    return true;
}
}  // namespace

// Uninitialised malloc direct buffer (no calloc page touch); free with SrpBridge.nativeFreeDirect.
extern "C" JNIEXPORT jobject JNICALL
Java_com_matthew_rawlens_VfCpuNeon_stageAlloc(JNIEnv* env, jobject, jlong bytes) {
    if (bytes <= 0 || bytes > INT32_MAX) return nullptr;
    void* p = std::malloc(static_cast<size_t>(bytes));
    if (!p) return nullptr;
    jobject buffer = env->NewDirectByteBuffer(p, bytes);
    if (!buffer) std::free(p);
    return buffer;
}

// Queued merge inputs on disk: [bytes] of the open file mapped shared, so the kernel can write the
// pages out and drop them. The blocks are reserved first; a full disk then fails here instead of
// killing the process with SIGBUS at the first write.
extern "C" JNIEXPORT jobject JNICALL
Java_com_matthew_rawlens_VfCpuNeon_spoolMap(JNIEnv* env, jobject, jint fd, jlong bytes) {
    if (fd < 0 || bytes <= 0 || bytes > INT32_MAX) return nullptr;
    if (posix_fallocate(fd, 0, static_cast<off_t>(bytes)) != 0) return nullptr;
    void* p = mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return nullptr;
    jobject buffer = env->NewDirectByteBuffer(p, bytes);
    if (!buffer) munmap(p, static_cast<size_t>(bytes));
    return buffer;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_VfCpuNeon_spoolUnmap(JNIEnv* env, jobject, jobject buffer) {
    void* p = buffer ? env->GetDirectBufferAddress(buffer) : nullptr;
    if (p) munmap(p, static_cast<size_t>(env->GetDirectBufferCapacity(buffer)));
}

// Largest sample, or -1 on bad arguments.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfCpuNeon_stageMax(JNIEnv* env, jobject, jobject src, jint offset,
                                            jint rowStridePx, jint w, jint h) {
    const uint16_t* s = nullptr;
    if (!stageGeometry(env, src, offset, rowStridePx, w, h, &s)) return -1;
    uint16_t best = 0;
#if defined(__aarch64__)
    uint16x8_t m = vdupq_n_u16(0);
#endif
    for (int y = 0; y < h; ++y) {
        const uint16_t* row = s + static_cast<int64_t>(y) * rowStridePx;
        int x = 0;
#if defined(__aarch64__)
        for (; x + 8 <= w; x += 8) m = vmaxq_u16(m, vld1q_u16(row + x));
#endif
        for (; x < w; ++x) best = std::max(best, row[x]);
    }
#if defined(__aarch64__)
    best = std::max<uint16_t>(best, vmaxvq_u16(m));
#endif
    return best;
}

// bits 16: tight RAW16 rows; 10 / 12: MIPI RAW10 / RAW12 (w % 4 == 0), samples must fit.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfCpuNeon_stageCopy(JNIEnv* env, jobject, jobject src, jint offset,
                                             jint rowStridePx, jint w, jint h, jint bits, jobject dst) {
    const uint16_t* s = nullptr;
    if (!stageGeometry(env, src, offset, rowStridePx, w, h, &s) || !dst) return VF_CPU_BAD_ARGUMENT;
    if (bits != 16 && ((bits != 10 && bits != 12) || w % 4)) return VF_CPU_BAD_ARGUMENT;
    auto* d = static_cast<uint8_t*>(env->GetDirectBufferAddress(dst));
    if (!d) return VF_CPU_NOT_DIRECT;
    const int64_t rowBytes = static_cast<int64_t>(w) * bits / 8;
    if (rowBytes * h > env->GetDirectBufferCapacity(dst)) return VF_CPU_OVERFLOW;
    for (int y = 0; y < h; ++y) {
        const uint16_t* in = s + static_cast<int64_t>(y) * rowStridePx;
        uint8_t* out = d + static_cast<int64_t>(y) * rowBytes;
        if (bits == 16) {
            std::memcpy(out, in, static_cast<size_t>(rowBytes));
        } else if (bits == 10) {
            for (int x = 0; x < w; x += 4, out += 5) {
                const uint16_t p0 = in[x], p1 = in[x + 1], p2 = in[x + 2], p3 = in[x + 3];
                out[0] = uint8_t(p0 >> 2); out[1] = uint8_t(p1 >> 2);
                out[2] = uint8_t(p2 >> 2); out[3] = uint8_t(p3 >> 2);
                out[4] = uint8_t((p0 & 3) | ((p1 & 3) << 2) | ((p2 & 3) << 4) | ((p3 & 3) << 6));
            }
        } else {
            for (int x = 0; x < w; x += 2, out += 3) {
                const uint16_t p0 = in[x], p1 = in[x + 1];
                out[0] = uint8_t(p0 >> 4); out[1] = uint8_t(p1 >> 4);
                out[2] = uint8_t((p0 & 15) | ((p1 & 15) << 4));
            }
        }
    }
    return VF_CPU_OK;
}
