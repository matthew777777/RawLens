// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Schedule of Burst Photo's (hdr-plus-swift 69cb057) align_merge_spatial_domain and align_merge_frequency_domain.
// Same maths and pass order; the kernels are fused so that little is stored, see PARITY.md.
//
// Memory follows PhotonCamera's (eszdman) MergeQueue: frames are packed Bayer quads, one companion lives on the
// GPU at a time, and two mapped upload slots let the CPU copy the next frame while the GPU merges the current one.
// The same two slots receive the output.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

#include "hdrplus_host.h"
#include "hdrplus_internal.h"
#include "hdrplus_parallel.h"
#include "hdrplus_platform.h"

namespace rawlens {
namespace hdrplus {
namespace {

constexpr std::uint32_t divUp(std::uint32_t x, std::uint32_t y) { return (x + y - 1u) / y; }
struct I2 { std::int32_t x, y; };

float half_truncate(float v) {  // what Metal keeps when it writes the weight to an r16Float texture
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits &= 0xffffe000u;
    std::memcpy(&v, &bits, 4);
    return v;
}

struct HotPixel { std::int32_t x, y; float weight; };

// find_hotpixels_bayer. One sweep over the burst average (integer sums, five rows alive per worker); the test
// against the phase mean needs the whole frame and runs on the few candidates afterwards.
// RawLens: with a noise model (slope, offset of the raw variance) a hot pixel also has to stand 5 sigma out of the burst
// average. In the dark upstream's ratio alone takes a tenth of the pixels for hot and darkens the picture. Both 0 = upstream.
// Sum: std::uint16_t while the burst's sums fit (twice the pixels per vector), else 32 bits.
template <class Sum>
std::vector<HotPixel> find_hot_pixels(const uint16_t* const* frames, int n, int w, int h, const float black[4],
                                      float threshold, float multiplier, float strength, float slope, float offset) {
    struct Candidate { std::int32_t x, y; float value, ratio; };
    struct Part { std::vector<Candidate> found; std::uint64_t sum[4] = {0, 0, 0, 0}; };
    std::vector<Part> parts(4);
    std::vector<float> blacks[2];
    for (int k = 0; k < 2; ++k)
        for (int x = 0; x < w; ++x) blacks[k].push_back(black[k * 2 + (x & 1)]);
    const float inv = 1.0f / float(n);
    const float limit = 25.0f * (1.0f + 20.0f / 144.0f) * inv;  // 5 sigma squared, the neighbours' mean included
    hdrplus_parallel(h, [&](int y0, int y1, int worker) {
        Part& part = parts[size_t(worker)];
        std::vector<Sum> ring(size_t(w) * 5u);
        std::vector<std::uint8_t> hit(static_cast<size_t>(w), 0);
        const auto row = [&](int y) { return ring.data() + size_t(y % 5) * size_t(w); };
        const auto fill = [&](int y) {
            Sum* d = row(y);
            std::fill(d, d + w, Sum(0));
            int f = 0;
            for (; f + 4 <= n; f += 4) {
                const size_t at = size_t(y) * size_t(w);
                const uint16_t *a = frames[f] + at, *b = frames[f + 1] + at, *c = frames[f + 2] + at, *e = frames[f + 3] + at;
                for (int x = 0; x < w; ++x) d[x] = Sum(d[x] + a[x] + b[x] + c[x] + e[x]);
            }
            for (; f < n; ++f) {
                const uint16_t* s = frames[f] + size_t(y) * size_t(w);
                for (int x = 0; x < w; ++x) d[x] = Sum(d[x] + s[x]);
            }
            if (y >= y0 && y < y1) {
                std::uint64_t a = 0, b = 0;
                for (int x = 0; x < w; x += 2) {
                    a += d[x];
                    b += d[x + 1];
                }
                part.sum[(y & 1) * 2] += a;
                part.sum[(y & 1) * 2 + 1] += b;
            }
        };
        for (int y = std::max(0, y0 - 2); y < std::min(h, y0 + 2); ++y) fill(y);
        for (int y = y0; y < y1; ++y) {
            if (y + 2 < h) fill(y + 2);
            if (y < 2 || y >= h - 2) continue;
            const Sum *u = row(y - 2), *c = row(y), *d = row(y + 2);
            // Branch-free test of the whole row (vectorizes), then a look at the few hits.
            const float* b = blacks[y & 1].data();
            for (int x = 2; x < w - 2; ++x) {
                const std::uint32_t near = std::uint32_t(u[x - 2]) + u[x + 2] + d[x - 2] + d[x + 2] +
                                           2u * (std::uint32_t(c[x - 2]) + c[x + 2] + u[x] + d[x]);
                const float around = std::max(1.0f, float(near) * inv / 12.0f - b[x]);
                const float value = float(c[x]) * inv - b[x], excess = value - around;
                hit[size_t(x)] = std::uint8_t((std::max(1.0f, value) >= threshold * around) &
                                              ((offset <= 0.0f) | (excess * excess > limit * (slope * around + offset))));
            }
            for (int x = 2; x < w - 2;) {
                std::uint64_t eight = 1;
                if (x + 8 <= w - 2) std::memcpy(&eight, &hit[size_t(x)], 8);
                if (eight == 0) {
                    x += 8;
                    continue;
                }
                if (hit[size_t(x)]) {
                    const std::uint32_t near = std::uint32_t(u[x - 2]) + u[x + 2] + d[x - 2] + d[x + 2] +
                                               2u * (std::uint32_t(c[x - 2]) + c[x + 2] + u[x] + d[x]);
                    const float around = std::max(1.0f, float(near) * inv / 12.0f - b[x]), value = float(c[x]) * inv;
                    part.found.push_back({x, y, value, std::max(1.0f, value - b[x]) / around});
                }
                ++x;
            }
        }
    });
    float mean[4];
    for (int k = 0; k < 4; ++k) {
        std::uint64_t sum = 0;
        for (const auto& p : parts) sum += p.sum[k];
        mean[k] = float(double(sum) / n / (double(w) * h / 4.0));
    }
    std::vector<HotPixel> out;
    for (const auto& p : parts)
        for (const auto& c : p.found) {
            const int k = (c.y & 1) * 2 + (c.x & 1);
            if (c.value < 2.0f * (mean[k] - black[k])) continue;
            const float weight =
                half_truncate(0.5f * strength * std::min(2.0f, multiplier * (c.ratio - threshold)));
            if (weight > 0.001f) out.push_back({c.x, c.y, weight});
        }
    return out;
}

// Push constants, laid out like the GLSL blocks.
struct LoadPc { float black[4], offset[4]; I2 cells; std::int32_t y0; float scale, gain; };
struct HotPc { std::int32_t first, count; };
struct Level0Pc { float factor[4]; I2 size, pad, cells; float black; };
// How a shader turns the uploaded codes into reference ones (hp_raw.glsl).
struct Level0RawPc : Level0Pc { float scale; float pivot[4], offset[4]; float gain; };
struct DownPc { I2 size, srcSize; };
struct AlignPc { I2 size, tiles, prevTiles; float scaleX, scaleY; std::int32_t tile, downscale, ssd; };
struct WarpPc { I2 size, origin, pad, cells, tiles; std::int32_t halfTile; float scale; };
struct JoinPc { float pivot[4], offset[4]; I2 blocks, first, pad, cells, tiles; std::int32_t halfTile; float scale, slope, noiseOffset, black, gain; };
static_assert(sizeof(Level0RawPc) == 84 && sizeof(JoinPc) == 96, "push constant layout");
struct MismatchPc { I2 tiles; float exposure; };
struct MeanPc { I2 lo, hi; std::int32_t width; float count; std::int32_t first = 0, slot = 0; };
struct RefPc { I2 tiles, offset, cells; float scale; };
struct MergePc {
    I2 tiles, offset, cells;
    float scale, frames, robustnessNorm, readNoise, maxMotionNorm;
    std::int32_t mapOffset;
    I2 mapCells;
    float exposure, white, black;
};
struct FinishPc { float black[4]; I2 tiles, offset, cells; float scale, frames; std::int32_t border, first; };
struct MovedPc { I2 tiles, blocks; };
struct WienerPc { I2 tiles, offset, cells; float scale, frames, slope, noiseOffset, maxMotionNorm, black, gain; std::int32_t first; };
struct InversePc { I2 tiles, offset, cells; float scale, slope, noiseOffset, level; };
struct BlurPc { I2 cells, groups; float scale, robustness; std::int32_t mapOffset; };
struct AccumPc { I2 cells; float norm; std::int32_t first; };
struct OutputPc { float black[4], inv[4]; I2 cells, offset; std::int32_t y0, y1; float scale; };
struct FinePc { I2 cells; std::int32_t first; };
struct FusePc { I2 cells; float scale; std::int32_t first; float slope, offset, black, gain; };
static_assert(sizeof(MergePc) == 68 && sizeof(FinishPc) == 56 && sizeof(OutputPc) == 60, "push constant layout");

struct Frame {
    const uint16_t* data = nullptr;
    float black[4] = {0, 0, 0, 0};
    float blackMean = 0.0f;       // integer black levels, like upstream
    float factor[4] = {1, 1, 1, 1};
    float gain = 1.0f;            // to the reference's exposure
    double exposure = 1.0;        // this frame / reference
    bool uniform = true;          // same exposure as the reference
    float strength = 13.0f;
};

ImageBinding ib(std::uint32_t b, const GpuImage* i) { return {b, i->view}; }
BufferBinding bb(std::uint32_t b, const GpuBuffer* buf) { return {b, buf->buffer, 0, VK_WHOLE_SIZE}; }

class Merge {
   public:
    Merge(HdrPlusContext* ctx, std::string& err)
        : arena(ctx->device, ctx->physical), io(ctx->device, ctx->physical), ctx_(ctx), desc_(ctx->device), err_(err) {}
    ~Merge() {
        if (pending_[0] || pending_[1]) vkDeviceWaitIdle(ctx_->device);
        for (auto f : fences_)
            if (f) vkDestroyFence(ctx_->device, f, nullptr);
        if (queries_) vkDestroyQueryPool(ctx_->device, queries_, nullptr);
        if (ctx_->prof_pool) vkDestroyQueryPool(ctx_->device, ctx_->prof_pool, nullptr);
        ctx_->prof_pool = VK_NULL_HANDLE;
        if (cmds_[0]) vkFreeCommandBuffers(ctx_->device, ctx_->pool, 2, cmds_);
    }

    std::vector<Frame> frames;
    std::uint32_t ref = 0, W = 0, H = 0;
    I2 cells{};
    float scale = 1.0f;           // stored code = raw code * scale
    float white = 65535.0f;       // the reference's
    bool uniform = true;          // whole burst
    float noiseSlope = 0.0f, noiseOffset = 0.0f;  // set = motion gate instead of strength
    bool gated() const { return noiseSlope > 0.0f || noiseOffset > 0.0f; }
    bool hq = true;
    bool shifted() const { return hq && gated(); }
    bool fused() const { return !hq && gated(); }
    bool blackKnown = true;       // exposure control on
    double noiseScale = 1.0;      // exposure_corr1 / exposure_corr2
    std::vector<HotPixel> hot;    // sorted by quad; there once takeHot() ran
    std::future<std::vector<HotPixel>> hotSearch;  // runs beside the allocations
    const float* maps = nullptr;  // N * mapCells strengths
    I2 mapCells{};
    RunArena arena, io;

    bool init();
    bool spatial(const hp::Geometry& g);
    bool spatialByNoise(const hp::Geometry& g);
    bool frequency(const hp::FrequencyGeometry& g);
    bool frequencyByNoise(const hp::FrequencyGeometry& g);
    bool finish();                // output into the upload slots, wait
    void release() { desc_.reset(); arena.reset(); }
    // Rows [y0, y1) of output half k start at out(k).
    const float* out(int k) const { return static_cast<const float*>(slots_[k].frame->mapped); }
    std::uint32_t split() const { return split_; }

   private:
    struct Slot { GpuBuffer *frame = nullptr, *hot = nullptr; };

    bool run(Shader s, std::initializer_list<ImageBinding> images, std::initializer_list<BufferBinding> buffers,
             const void* push, std::uint32_t bytes, std::uint32_t gx, std::uint32_t gy, bool barrier = true) {
        if (!record(ctx_, desc_, cmds_[cur_], s, images.begin(), std::uint32_t(images.size()), buffers.begin(),
                    std::uint32_t(buffers.size()), push, bytes, gx, gy, err_))
            return false;
        if (barrier) compute_write_barrier(cmds_[cur_]);
        return true;
    }
    template <class P>
    bool run(Shader s, std::initializer_list<ImageBinding> images, std::initializer_list<BufferBinding> buffers,
             const P& push, std::uint32_t gx, std::uint32_t gy, bool barrier = true) {
        static_assert(sizeof(P) <= 128, "push constants");
        return run(s, images, buffers, &push, sizeof(P), gx, gy, barrier);
    }
    GpuImage* image(VkFormat f, std::uint32_t w, std::uint32_t h) { return arena.image(f, w, h, err_); }
    bool takeHot();
    bool begin();
    bool submit();
    bool wait(int k);
    bool next();                  // hand the recorded work to the GPU, continue on the other slot
    // raw: only upload it, for shaders that read the slot (slot_) themselves.
    bool load(std::uint32_t index, const GpuImage* dst, bool raw = false);
    template <class P>
    void convert(const Frame& f, P& pc) const {
        for (int k = 0; k < 4; ++k) {
            pc.pivot[k] = f.black[k];
            pc.offset[k] = frames[ref].black[k] - f.black[k];
        }
        pc.gain = f.gain;
        pc.scale = scale;
    }
    // A companion by measured noise: load, align, warp into aligned_ and sum up its blocks (hp_join).
    bool companion(const hp::Geometry& g, std::uint32_t index, I2 blocks, I2 first);
    bool scratch(const hp::Geometry& g, std::uint32_t alignedW, std::uint32_t alignedH);
    bool pyramid(const hp::Geometry& g, const Frame& f, const GpuImage* quads, const std::vector<GpuImage*>& levels);
    bool align(const hp::Geometry& g, const Frame& f);
    bool makeMaps(bool hq);

    HdrPlusContext* ctx_;
    RunDescriptors desc_;
    std::string& err_;
    VkCommandBuffer cmds_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence fences_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool pending_[2] = {false, false};
    VkQueryPool queries_ = VK_NULL_HANDLE;
    int cur_ = 0;
    bool slotUsed_ = false;       // the current command buffer already reads its slot
    Slot slots_[2];
    std::uint32_t split_ = 0, bandRows_ = 0;  // cell rows
    std::uint32_t hotQuads_ = 0;
    GpuImage *refQuads_ = nullptr, *compQuads_ = nullptr, *aligned_ = nullptr, *accum_ = nullptr;
    GpuImage *soft_ = nullptr, *fine_ = nullptr, *joined_ = nullptr;  // Fast by measured noise: two parts, their weights
    GpuImage *blurred_ = nullptr, *level_ = nullptr;                  // soft part of one frame, the reference's level
    GpuImage *means_ = nullptr, *powers_ = nullptr;                   // of 2x2 quads of one frame's change
    GpuBuffer *blocks_ = nullptr, *moved_ = nullptr;                  // HQ: difference of 4x4 quads, how far they moved
    GpuImage* delta_ = nullptr;                                       // HQ by measured noise: changes, a layer per pass
    I2 deltaOffset_{};
    std::vector<GpuImage*> refLevels_, compLevels_;
    GpuBuffer* vectors_[2] = {nullptr, nullptr};
    GpuBuffer* maps_ = nullptr;
    const GpuBuffer* slot_ = nullptr;   // upload of the current companion
    BufferBinding upload() const { return {0, slot_->buffer, 0, VkDeviceSize(W) * H * 2u}; }
    bool direct() const { return gated() && VkDeviceSize(W) * H * 2u <= ctx_->storage_range; }  // no compQuads_
    const GpuBuffer* field_ = nullptr;  // finest tile vectors of the current companion
};

bool Merge::init() {
    if (!desc_.init(err_)) return false;
    cells = {std::int32_t(W / 2u), std::int32_t(H / 2u)};
    split_ = divUp(H / 2u, 2u);
    // Storage bindings are bounded (128 MiB on some phones): bands of a multiple of 64 cell rows keep offsets aligned.
    const VkDeviceSize outRow = VkDeviceSize(W) * 8u;
    bandRows_ = std::max(64u, std::uint32_t(std::min<VkDeviceSize>(ctx_->storage_range / outRow, 1u << 20)) / 64u * 64u);
    for (auto& s : slots_) {
        s.frame = io.staging(std::max(VkDeviceSize(W) * H * 2u, split_ * outRow), err_);
        if (!s.frame) return false;
    }
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx_->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 2;
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkQueryPoolCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2;
    if (vkAllocateCommandBuffers(ctx_->device, &ai, cmds_) != VK_SUCCESS ||
        vkCreateFence(ctx_->device, &fi, nullptr, &fences_[0]) != VK_SUCCESS ||
        vkCreateFence(ctx_->device, &fi, nullptr, &fences_[1]) != VK_SUCCESS ||
        vkCreateQueryPool(ctx_->device, &qi, nullptr, &queries_) != VK_SUCCESS) {
        err_ = "hdrplus: command objects failed";
        return false;
    }
    // Per-dispatch profile (dev only).
    bool profile = std::getenv("HDRPLUS_PROFILE") != nullptr;
#ifdef __ANDROID__
    char v[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.rawlens.hdrp_prof", v) > 0 && v[0] == '1') profile = true;
#endif
    ctx_->prof_shaders.clear();
    ctx_->prof_cap = 0;
    if (profile) {
        qi.queryCount = 8192;
        if (vkCreateQueryPool(ctx_->device, &qi, nullptr, &ctx_->prof_pool) == VK_SUCCESS)
            ctx_->prof_cap = qi.queryCount;
        else
            ctx_->prof_pool = VK_NULL_HANDLE;
    }
    if (!begin()) return false;
    vkCmdResetQueryPool(cmds_[0], queries_, 0, 2);
    vkCmdWriteTimestamp(cmds_[0], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_, 0);
    if (ctx_->prof_pool) {
        vkCmdResetQueryPool(cmds_[0], ctx_->prof_pool, 0, ctx_->prof_cap);
        vkCmdWriteTimestamp(cmds_[0], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx_->prof_pool, 0);
    }
    return true;
}

// The hot pixels are needed from the first upload on.
bool Merge::takeHot() {
    if (hotSearch.valid()) hot = hotSearch.get();
    for (size_t i = 0; i < hot.size(); ++i)
        if (i == 0 || (hot[i].x >> 1) != (hot[i - 1].x >> 1) || (hot[i].y >> 1) != (hot[i - 1].y >> 1)) ++hotQuads_;
    for (auto& s : slots_)
        if (!(s.hot = io.staging(VkDeviceSize(std::max(hotQuads_, 1u)) * 16u, err_))) return false;
    return true;
}

bool Merge::begin() {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    slotUsed_ = false;
    if (vkResetCommandBuffer(cmds_[cur_], 0) == VK_SUCCESS && vkBeginCommandBuffer(cmds_[cur_], &bi) == VK_SUCCESS)
        return true;
    err_ = "hdrplus: vkBeginCommandBuffer failed";
    return false;
}

bool Merge::submit() {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmds_[cur_];
    if (vkEndCommandBuffer(cmds_[cur_]) != VK_SUCCESS || vkResetFences(ctx_->device, 1, &fences_[cur_]) != VK_SUCCESS ||
        vkQueueSubmit(ctx_->queue, 1, &si, fences_[cur_]) != VK_SUCCESS) {
        err_ = "hdrplus: vkQueueSubmit failed";
        return false;
    }
    pending_[cur_] = true;
    return true;
}

bool Merge::wait(int k) {
    if (!pending_[k]) return true;
    if (vkWaitForFences(ctx_->device, 1, &fences_[k], VK_TRUE, 60'000'000'000ull) != VK_SUCCESS) {
        err_ = "hdrplus: GPU wait failed";  // the destructor drains the queue before anything is freed
        return false;
    }
    pending_[k] = false;
    return true;
}

bool Merge::next() {
    if (!submit()) return false;
    cur_ ^= 1;
    if (!wait(cur_) || !begin()) return false;
    compute_write_barrier(cmds_[cur_]);  // after the other command buffer's work
    return true;
}

// Frame -> packed quads: prepare_texture_bayer without the padding.
bool Merge::load(std::uint32_t index, const GpuImage* dst, bool raw) {
    if (slots_[0].hot == nullptr && !takeHot()) return false;
    if (slotUsed_ && !next()) return false;
    slotUsed_ = true;
    const Frame& f = frames[index];
    const Slot& slot = slots_[cur_];
    const size_t row = size_t(W) * 2u;
    hdrplus_parallel(int(H), [&](int a, int b, int) {
        std::memcpy(static_cast<char*>(slot.frame->mapped) + size_t(a) * row, f.data + size_t(a) * W, size_t(b - a) * row);
    });
    if (raw) {  // shaders read the upload itself: hot pixels go into the copy
        slot_ = slot.frame;
        auto* d = static_cast<uint16_t*>(slot.frame->mapped);
        for (const HotPixel& h : hot) {
            const uint16_t* p = f.data + size_t(h.y) * W + h.x;
            const float mean = 0.25f * float(p[-2] + p[2] + p[-std::ptrdiff_t(2 * W)] + p[2 * W]);
            d[size_t(h.y) * W + h.x] = uint16_t(h.weight * mean + (1.0f - h.weight) * float(p[0]) + 0.5f);
        }
        return true;
    }
    LoadPc pc{};
    for (int k = 0; k < 4; ++k) {
        pc.black[k] = blackKnown ? f.black[k] : 0.0f;
        pc.offset[k] = frames[ref].black[k] - f.black[k];
    }
    pc.cells = cells;
    pc.scale = scale;
    pc.gain = f.gain;
    for (std::uint32_t y = 0; y < std::uint32_t(cells.y); y += bandRows_) {
        const std::uint32_t rows = std::min(bandRows_, std::uint32_t(cells.y) - y);
        pc.y0 = std::int32_t(y);
        if (!run(Shader::Load, {ib(1, dst)}, {{0, slot.frame->buffer, y * 2u * row, rows * 2u * row}}, pc,
                 divUp(W / 2u, 16), divUp(rows, 8), false))
            return false;
    }
    compute_write_barrier(cmds_[cur_]);
    if (hotQuads_ == 0) return true;

    const auto code = [&](int x, int y, float weight) {
        const uint16_t* p = f.data + size_t(y) * W + x;
        float v = p[0];
        if (weight > 0.0f)
            v = weight * 0.25f * float(p[-2] + p[2] + p[-std::ptrdiff_t(2 * W)] + p[2 * W]) + (1.0f - weight) * v;
        const int k = (y & 1) * 2 + (x & 1);
        if (f.gain != 1.0f) v = (v - pc.black[k]) * f.gain + pc.black[k];
        return std::uint32_t(std::clamp((v + pc.offset[k]) * scale + 0.5f, 0.0f, 65535.0f));
    };
    auto* list = static_cast<std::uint32_t*>(slot.hot->mapped);
    for (size_t i = 0; i < hot.size();) {
        const int qx = hot[i].x >> 1, qy = hot[i].y >> 1;
        float w[4] = {0, 0, 0, 0};
        for (; i < hot.size() && (hot[i].x >> 1) == qx && (hot[i].y >> 1) == qy; ++i)
            w[(hot[i].y & 1) * 2 + (hot[i].x & 1)] = hot[i].weight;
        list[0] = std::uint32_t(qx) | std::uint32_t(qy) << 16;
        list[1] = code(2 * qx, 2 * qy, w[0]) | code(2 * qx + 1, 2 * qy, w[1]) << 16;
        list[2] = code(2 * qx, 2 * qy + 1, w[2]) | code(2 * qx + 1, 2 * qy + 1, w[3]) << 16;
        list[3] = 0;
        list += 4;
    }
    // Dispatches are bounded to 65535 groups, bindings to storage_range.
    const std::uint32_t most = std::uint32_t(std::min<VkDeviceSize>(ctx_->storage_range / 16u, 1u << 20)) / 64u * 64u;
    for (std::uint32_t at = 0; at < hotQuads_; at += most) {
        const std::uint32_t n = std::min(most, hotQuads_ - at);
        HotPc hc{0, std::int32_t(n)};
        if (!run(Shader::Hot, {ib(1, dst)}, {{0, slot.hot->buffer, VkDeviceSize(at) * 16u, VkDeviceSize(n) * 16u}}, hc,
                 divUp(n, 64), 1))
            return false;
    }
    return true;
}

bool Merge::scratch(const hp::Geometry& g, std::uint32_t alignedW, std::uint32_t alignedH) {
    const VkFormat quad = VK_FORMAT_R16G16B16A16_UINT;
    const VkFormat level = ctx_->half_levels ? VK_FORMAT_R16_SFLOAT : VK_FORMAT_R32_SFLOAT;
    refQuads_ = image(quad, W / 2u, H / 2u);
    if (!direct() && refQuads_ && !(compQuads_ = image(quad, W / 2u, H / 2u))) return false;
    aligned_ = refQuads_ ? image(fused() ? VK_FORMAT_R16G16B16A16_SFLOAT : quad, alignedW, alignedH) : nullptr;
    if (!aligned_) return false;
    if (fused()) {
        const std::uint32_t hw = divUp(W / 2u, 2), hh = divUp(H / 2u, 2);
        fine_ = image(VK_FORMAT_R16G16B16A16_SFLOAT, W / 2u, H / 2u);
        for (GpuImage** i : {&soft_, &joined_, &blurred_, &level_, &means_})
            if (!fine_ || !(*i = image(VK_FORMAT_R16G16B16A16_SFLOAT, hw, hh))) return false;
        if (!(powers_ = image(VK_FORMAT_R32_SFLOAT, hw, hh))) return false;
    } else if (!shifted() && !(accum_ = image(VK_FORMAT_R32G32B32A32_SFLOAT, W / 2u, H / 2u))) {
        return false;
    }
    VkDeviceSize tiles = 1;
    for (const auto& l : g.levels) {
        refLevels_.push_back(image(level, l.width, l.height));
        if (!refLevels_.back()) return false;
        compLevels_.push_back(image(level, l.width, l.height));
        if (!compLevels_.back()) return false;
        tiles = std::max(tiles, VkDeviceSize(l.tilesX) * l.tilesY);
    }
    for (auto& v : vectors_)
        if (!(v = arena.buffer(tiles * 8u, err_))) return false;
    return true;
}

bool Merge::pyramid(const hp::Geometry& g, const Frame& f, const GpuImage* quads, const std::vector<GpuImage*>& levels) {
    Level0Pc lp{};
    for (int k = 0; k < 4; ++k) lp.factor[k] = f.factor[k] / scale;
    lp.size = {std::int32_t(g.levels[0].width), std::int32_t(g.levels[0].height)};
    lp.pad = {std::int32_t(g.padLeft / 2u), std::int32_t(g.padTop / 2u)};
    lp.cells = cells;
    lp.black = f.blackMean;
    const std::uint32_t gx = divUp(g.levels[0].width, 16), gy = divUp(g.levels[0].height, 8);
    if (quads) {
        if (!run(Shader::Level0, {ib(0, quads), ib(1, levels[0])}, {}, lp, gx, gy)) return false;
    } else {
        Level0RawPc rp{};
        static_cast<Level0Pc&>(rp) = lp;
        convert(f, rp);
        if (!run(Shader::Level0Raw, {ib(1, levels[0])}, {upload()}, rp, gx, gy)) return false;
    }
    for (size_t i = 1; i < levels.size(); ++i) {
        const auto &l = g.levels[i], &s = g.levels[i - 1];
        DownPc dp{{std::int32_t(l.width), std::int32_t(l.height)}, {std::int32_t(s.width), std::int32_t(s.height)}};
        if (!run(Shader::Down, {ib(0, levels[i - 1]), ib(1, levels[i])}, {}, dp, divUp(l.width, 8), divUp(l.height, 8)))
            return false;
    }
    return true;
}

bool Merge::align(const hp::Geometry& g, const Frame& f) {
    int prev = 0;
    for (size_t i = g.levels.size(); i-- > 0;) {
        const auto& l = g.levels[i];
        const bool coarsest = i + 1 == g.levels.size();
        const I2 before = coarsest ? I2{1, 1} : I2{std::int32_t(g.levels[i + 1].tilesX), std::int32_t(g.levels[i + 1].tilesY)};
        AlignPc ap{{std::int32_t(l.width), std::int32_t(l.height)}, {std::int32_t(l.tilesX), std::int32_t(l.tilesY)}, before,
                   float(double(l.tilesX) / before.x), float(double(l.tilesY) / before.y),
                   std::int32_t(l.tileSize), coarsest ? 0 : 2, i != 0 ? 1 : 0};
        if (!run(gated() ? (i == 0 ? Shader::AlignFinest : Shader::AlignQuick) : f.uniform ? Shader::Align : Shader::AlignEv, {ib(0, refLevels_[i]), ib(1, compLevels_[i])},
                 {bb(2, vectors_[prev]), bb(3, vectors_[prev ^ 1])}, ap, l.tilesX, l.tilesY))
            return false;
        prev ^= 1;
    }
    field_ = vectors_[prev];
    return true;
}

// RawLens strength maps, converted once through the formulas the global strength uses.
bool Merge::makeMaps(bool hq) {
    const size_t count = maps ? frames.size() * size_t(mapCells.x) * size_t(mapCells.y) : 0;
    maps_ = arena.staging(std::max<size_t>(count, 4u) * (hq ? 3u : 1u) * sizeof(float), err_);
    if (!maps_) return false;
    auto* d = static_cast<float*>(maps_->mapped);
    for (size_t k = 0; k < count; ++k) {
        if (hq) {
            const auto n = hp::frequencyNorms(maps[k]);
            d[3 * k] = n.robustnessNorm;
            d[3 * k + 1] = n.readNoise;
            d[3 * k + 2] = n.maxMotionNorm;
        } else {
            d[k] = hp::robustness(maps[k]);
        }
    }
    return true;
}

bool Merge::companion(const hp::Geometry& g, std::uint32_t index, I2 blocks, I2 first) {
    const Frame& f = frames[index];
    JoinPc jp{};
    convert(f, jp);
    jp.blocks = blocks;
    jp.first = first;
    jp.pad = {std::int32_t(g.padLeft / 2u), std::int32_t(g.padTop / 2u)};
    jp.cells = cells;
    jp.tiles = {std::int32_t(g.levels[0].tilesX), std::int32_t(g.levels[0].tilesY)};
    jp.halfTile = std::int32_t(g.levels[0].tileSize);
    jp.slope = noiseSlope;
    jp.noiseOffset = noiseOffset;
    jp.black = frames[ref].blackMean;
    const std::uint32_t per = fused() ? 4u : 2u;  // blocks a workgroup holds each way
    const std::uint32_t gx = divUp(std::uint32_t(blocks.x), per), gy = divUp(std::uint32_t(blocks.y), per);
    if (!load(index, compQuads_, direct()) || !pyramid(g, f, compQuads_, compLevels_) || !align(g, f)) return false;
    // Unused bindings of a build are left out.
    const ImageBinding src = direct() ? ib(1, aligned_) : ib(0, compQuads_);
    const BufferBinding vectors = bb(2, field_), raw = direct() ? upload() : vectors;
    return fused() ? run(direct() ? Shader::JoinChangeRaw : Shader::JoinChange,
                         {src, ib(1, aligned_), ib(3, refQuads_), ib(4, means_), ib(5, powers_)}, {raw, vectors}, jp, gx, gy)
                   : run(direct() ? Shader::JoinRaw : Shader::Join, {src, ib(1, aligned_), ib(3, refQuads_)},
                         {raw, vectors, bb(4, blocks_), bb(5, moved_)}, jp, gx, gy);
}

// Fast by measured noise.
bool Merge::spatialByNoise(const hp::Geometry& g) {
    const std::uint32_t cw = W / 2u, ch = H / 2u, hx = divUp(cw, 16), hy = divUp(ch, 16);
    if (!scratch(g, cw, ch)) return false;
    arena.transition_all_to_general(cmds_[cur_]);
    FusePc fp{cells, scale, 1, noiseSlope, noiseOffset, frames[ref].blackMean, 1.0f};
    if (!load(ref, refQuads_) || !pyramid(g, frames[ref], refQuads_, refLevels_) ||
        !run(Shader::SoftRef, {ib(0, refQuads_), ib(1, level_)}, {}, fp, hx, hy))
        return false;
    for (std::uint32_t i = 0; i < frames.size(); ++i) {
        if (i == ref) continue;
        fp.gain = frames[i].gain;
        if (!companion(g, i, {std::int32_t(divUp(cw, 2)), std::int32_t(divUp(ch, 2))}, {0, 0}) ||
            !run(Shader::Soft, {ib(0, means_), ib(5, powers_), ib(1, blurred_), ib(2, level_), ib(3, soft_), ib(4, joined_)}, {}, fp, hx, hy) ||
            !run(Shader::Fine, {ib(0, aligned_), ib(1, blurred_), ib(2, joined_), ib(3, fine_)}, {}, FinePc{cells, fp.first}, divUp(cw, 8), divUp(ch, 8)))
            return false;
        fp.first = 0;
    }
    return true;
}

bool Merge::spatial(const hp::Geometry& g) {
    const std::uint32_t cw = W / 2u, ch = H / 2u, gx = divUp(cw, 16), gy = divUp(ch, 32);
    if (!scratch(g, cw, ch) || !makeMaps(false)) return false;
    GpuImage* refBlur = image(VK_FORMAT_R16G16B16A16_UINT, cw, ch);
    GpuImage* weight = refBlur ? image(VK_FORMAT_R32_SFLOAT, cw, ch) : nullptr;
    GpuBuffer* sums = weight ? arena.buffer(VkDeviceSize(gx) * gy * 4u, err_) : nullptr;
    GpuBuffer* noise = sums ? arena.buffer(16, err_) : nullptr;
    if (!noise) return false;
    arena.transition_all_to_general(cmds_[cur_]);

    const float norm = scale * float(frames.size());
    BlurPc bp{cells, {std::int32_t(gx), std::int32_t(gy)}, scale, 0.0f, -1};
    MeanPc mp{{0, 0}, {std::int32_t(gx), std::int32_t(gy)}, std::int32_t(gx), float(cw) * float(ch)};
    AccumPc ap{cells, norm, 1};
    if (!load(ref, refQuads_) || !pyramid(g, frames[ref], refQuads_, refLevels_) ||
        !run(Shader::BlurRef, {ib(0, refQuads_), ib(1, refBlur)}, {bb(2, sums)}, bp, gx, gy) ||
        !run(Shader::Mean, {}, {bb(0, sums), bb(1, noise)}, mp, 1, 1))
        return false;
    WarpPc wp{cells, {std::int32_t(g.padLeft / 2u), std::int32_t(g.padTop / 2u)},
              {std::int32_t(g.padLeft / 2u), std::int32_t(g.padTop / 2u)}, cells,
              {std::int32_t(g.levels[0].tilesX), std::int32_t(g.levels[0].tilesY)}, std::int32_t(g.levels[0].tileSize), scale};
    for (std::uint32_t i = 0; i < frames.size(); ++i) {
        if (i == ref) continue;
        const Frame& f = frames[i];
        bp.robustness = hp::robustness(f.strength);
        bp.mapOffset = maps ? std::int32_t(i) * mapCells.x * mapCells.y : -1;
        if (!load(i, compQuads_) || !pyramid(g, f, compQuads_, compLevels_) || !align(g, f) ||
            !run(Shader::Warp, {ib(0, compQuads_), ib(1, aligned_)}, {bb(2, field_)}, wp, divUp(cw, 8), divUp(ch, 8)))
            return false;
        if (!run(Shader::BlurWeight, {ib(0, aligned_), ib(1, refBlur), ib(2, weight)}, {bb(3, noise), bb(4, maps_)}, bp, gx, gy) ||
            !run(Shader::Accum, {ib(0, refQuads_), ib(1, aligned_), ib(2, weight), ib(3, accum_)}, {}, ap, gx, divUp(ch, 8)))
            return false;
        ap.first = 0;
    }
    return true;
}

bool Merge::frequency(const hp::FrequencyGeometry& fg) {
    const std::uint32_t tx = fg.tilesX, ty = fg.tilesY, tiles = tx * ty;
    if (!scratch(fg.align, fg.rgbaWidth, fg.rgbaHeight) || !makeMaps(true)) return false;
    // The running spectrum stays fp32: half precision costs ~2 dB of denoising over a long burst.
    GpuImage* merged = image(VK_FORMAT_R32G32B32A32_SFLOAT, fg.rgbaWidth, fg.rgbaHeight);
    GpuBuffer* blocks = merged ? arena.buffer(VkDeviceSize(tiles) * 64u, err_) : nullptr;
    GpuBuffer* rms = blocks ? arena.buffer(VkDeviceSize(tiles) * 16u, err_) : nullptr;
    GpuBuffer* mismatch = rms ? arena.buffer(VkDeviceSize(tiles) * 4u, err_) : nullptr;
    GpuBuffer* total = mismatch ? arena.buffer(VkDeviceSize(tiles) * 4u, err_) : nullptr;
    GpuBuffer* mean = total ? arena.buffer(16, err_) : nullptr;
    if (!mean) return false;
    arena.transition_all_to_general(cmds_[cur_]);
    if (!load(ref, refQuads_)) return false;

    const I2 grid{std::int32_t(tx), std::int32_t(ty)};
    hp::Geometry g = fg.align;
    for (std::uint32_t pass = 0; pass < 4u; ++pass) {
        g.padLeft = fg.padLeft(pass);
        g.padTop = fg.padTop(pass);
        const I2 pad{std::int32_t(g.padLeft / 2u), std::int32_t(g.padTop / 2u)};
        const I2 crop{std::int32_t(fg.cropX / 2u), std::int32_t(fg.cropY / 2u)};
        const I2 offset{crop.x - pad.x, crop.y - pad.y};  // frame cell of rgba cell 0
        RefPc rp{grid, offset, cells, scale};
        if (!pyramid(g, frames[ref], refQuads_, refLevels_) ||
            !run(Shader::Ref, {ib(0, refQuads_), ib(1, merged)}, {bb(2, rms), bb(3, total)}, rp, tx, ty))
            return false;
        WarpPc wp{{std::int32_t(fg.rgbaWidth), std::int32_t(fg.rgbaHeight)}, crop, pad, cells,
                  {std::int32_t(g.levels[0].tilesX), std::int32_t(g.levels[0].tilesY)}, std::int32_t(g.levels[0].tileSize), scale};
        // Mean over the tiles that lie on the frame: the shifted sides lose one row / column.
        const std::int32_t left = fg.shiftLeft(pass) ? 1 : 0, top = fg.shiftTop(pass) ? 1 : 0;
        MeanPc mp{{left, top}, {grid.x - (1 - left), grid.y - (1 - top)}, grid.x, float(grid.x - 1) * float(grid.y - 1)};
        for (std::uint32_t i = 0; i < frames.size(); ++i) {
            if (i == ref) continue;
            const Frame& f = frames[i];
            // Upstream's non-uniform bursts start two strength steps lower (28.5 instead of 26.5).
            const double rev = 0.5 * ((uniform ? 26.5 : 28.5) - double(int(f.strength + 0.5f)));
            const double motion = std::max(1.0, std::pow(1.3, 11.0 - rev));
            MergePc xp{grid, offset, cells, scale, float(frames.size()), float(noiseScale * std::pow(2.0, -rev + 7.5)),
                       float(std::pow(std::pow(2.0, -rev + 10.0), 1.6)),
                       float(uniform ? motion : std::min(4.0, f.exposure) * std::sqrt(motion)),
                       maps ? std::int32_t(i) * mapCells.x * mapCells.y * 3 : -1, mapCells,
                       float(f.exposure), white, f.blackMean};
            MismatchPc ip{grid, float(f.exposure)};
            if (!load(i, compQuads_) || !pyramid(g, f, compQuads_, compLevels_) || !align(g, f) ||
                !run(Shader::WarpDiff, {ib(0, compQuads_), ib(1, aligned_), ib(3, refQuads_)}, {bb(2, field_), bb(4, blocks)}, wp, tx, ty) ||
                !run(Shader::Mismatch, {}, {bb(0, blocks), bb(1, rms), bb(2, mismatch)}, ip, divUp(tx, 8), divUp(ty, 8)) ||
                !run(Shader::Mean, {}, {bb(0, mismatch), bb(1, mean)}, mp, 1, 1) ||
                !run(uniform ? Shader::Merge : Shader::MergeEv, {ib(0, refQuads_), ib(1, aligned_), ib(2, merged)},
                     {bb(3, rms), bb(4, mismatch), bb(5, mean), bb(6, total), bb(7, maps_)}, xp, tx, ty))
                return false;
        }
        FinishPc fp{};
        for (int k = 0; k < 4; ++k) fp.black[k] = std::trunc(frames[ref].black[k]);
        fp.tiles = grid;
        fp.offset = offset;
        fp.cells = cells;
        fp.scale = scale;
        fp.frames = float(frames.size());
        fp.border = blackKnown ? 1 : 0;
        fp.first = pass == 0u ? 1 : 0;
        if (!run(Shader::Finish, {ib(0, merged), ib(1, refQuads_), ib(2, accum_)}, {bb(3, total)}, fp, tx, ty)) return false;
    }
    return true;
}

// HQ by measured noise. Burst Photo repeats loading, pyramid, alignment and warp in each of its four half-tile shifted
// passes; the vectors barely depend on the shift, so here every companion is aligned and warped once and joins all four
// passes together. Each pass keeps only what the companions change, small enough for halves.
bool Merge::frequencyByNoise(const hp::FrequencyGeometry& fg) {
    const std::uint32_t tx = fg.tilesX, ty = fg.tilesY, tiles = tx * ty, bx = 2u * tx + 1u, by = 2u * ty + 1u;
    if (!scratch(fg.align, W / 2u, H / 2u)) return false;
    delta_ = arena.image(VK_FORMAT_R16G16B16A16_SFLOAT, fg.rgbaWidth, fg.rgbaHeight, err_, 4);
    GpuBuffer *rms = nullptr, *total = nullptr, *mismatch = nullptr, *gate = nullptr, *mean = nullptr;
    if (!delta_ || !(rms = arena.buffer(VkDeviceSize(tiles) * 64u, err_)) || !(total = arena.buffer(VkDeviceSize(tiles) * 16u, err_)) ||
        !(mismatch = arena.buffer(VkDeviceSize(tiles) * 16u, err_)) || !(gate = arena.buffer(VkDeviceSize(tiles) * 16u, err_)) ||
        !(mean = arena.buffer(16u, err_)) || !(blocks_ = arena.buffer(VkDeviceSize(bx) * by * 16u, err_)) ||
        !(moved_ = arena.buffer(VkDeviceSize(bx) * by * 4u, err_)))
        return false;
    arena.transition_all_to_general(cmds_[cur_]);

    const I2 grid{std::int32_t(tx), std::int32_t(ty)}, blockGrid{std::int32_t(bx), std::int32_t(by)};
    // Frame cell of cell 0 in pass 1, shifted both ways; the others start four cells later (the shaders know).
    deltaOffset_ = {(std::int32_t(fg.cropX) - std::int32_t(fg.padLeft(1))) / 2, (std::int32_t(fg.cropY) - std::int32_t(fg.padTop(1))) / 2};
    if (!load(ref, refQuads_) || !pyramid(fg.align, frames[ref], refQuads_, refLevels_) ||
        !run(Shader::Rms, {ib(0, refQuads_)}, {bb(1, rms), bb(2, total)}, RefPc{grid, deltaOffset_, cells, scale}, divUp(4u * tx, 8), divUp(ty, 8)))
        return false;

    const float black = frames[ref].blackMean;
    WienerPc xp{grid, deltaOffset_, cells, scale, float(frames.size()), noiseSlope, noiseOffset,
                float(std::pow(1.3, 11.0 - 0.5 * (26.5 - 13.0))), black, 1.0f, 1};
    for (std::uint32_t i = 0; i < frames.size(); ++i) {
        if (i == ref) continue;
        xp.gain = frames[i].gain;
        if (!companion(fg.align, i, blockGrid, deltaOffset_) ||
            !run(Shader::Moved, {}, {bb(0, blocks_), bb(1, rms), bb(2, mismatch), bb(3, moved_), bb(4, gate)}, MovedPc{grid, blockGrid},
                 divUp(4u * tx, 8), divUp(ty, 8)))
            return false;
        for (std::int32_t k = 0; k < 4; ++k) {  // over the tiles that lie on the frame: the shifted sides lose one row / column
            const std::int32_t l = hp::FrequencyGeometry::shiftLeft(std::uint32_t(k)) ? 1 : 0, t = hp::FrequencyGeometry::shiftTop(std::uint32_t(k)) ? 1 : 0;
            if (!run(Shader::Mean, {}, {bb(0, mismatch), bb(1, mean)},
                     MeanPc{{l, t}, {grid.x - (1 - l), grid.y - (1 - t)}, grid.x, float(grid.x - 1) * float(grid.y - 1),
                            k * std::int32_t(tiles), k},
                     1, 1, k == 3))
                return false;
        }
        if (!run(Shader::Wiener, {ib(0, refQuads_), ib(1, aligned_), ib(2, delta_), ib(8, delta_)},
                 {bb(3, rms), bb(4, mismatch), bb(5, mean), bb(6, total), bb(7, gate)}, xp, 4u * tx, ty))
            return false;
        xp.first = 0;
    }
    const float share = 1.0f / float(frames.size());
    InversePc ip{grid, deltaOffset_, cells, scale, noiseSlope * share, noiseOffset * share, black};
    return run(Shader::Inverse, {ib(0, delta_), ib(4, delta_), ib(1, refQuads_)}, {bb(2, total), bb(3, rms)}, ip, 2u * tx, ty);
}

bool Merge::finish() {
    // The other slot may still feed the previous submission; both are rewritten below.
    if (!next()) return false;
    OutputPc op{};
    for (int k = 0; k < 4; ++k) {
        op.black[k] = frames[ref].black[k];
        op.inv[k] = 1.0f / std::max(1.0f, white - frames[ref].black[k]);
    }
    op.cells = cells;
    op.scale = scale;
    op.offset = deltaOffset_;
    const VkDeviceSize row = VkDeviceSize(W) * 8u;
    for (int k = 0; k < 2; ++k) {
        const std::uint32_t first = k ? split_ : 0u, last = k ? std::uint32_t(cells.y) : split_;
        for (std::uint32_t y = first; y < last; y += bandRows_) {
            const std::uint32_t rows = std::min(bandRows_, last - y);
            op.y0 = std::int32_t(y);
            op.y1 = std::int32_t(y + rows);
            const BufferBinding dst{1, slots_[k].frame->buffer, (y - first) * row, rows * row};
            if (!(fused() ? run(Shader::OutputFuse, {ib(0, refQuads_), ib(2, soft_), ib(3, fine_), ib(4, joined_)}, {dst}, op,
                                divUp(W / 2u, 16), divUp(rows, 8), false)
                  : shifted() ? run(Shader::OutputDelta, {ib(0, refQuads_), ib(2, delta_)},
                                    {dst}, op, divUp(W / 2u, 16), divUp(rows, 8), false)
                          : run(Shader::Output, {ib(0, accum_)}, {dst}, op, divUp(W / 2u, 16), divUp(rows, 8), false)))
                return false;
        }
    }
    VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cmds_[cur_], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0,
                         nullptr, 0, nullptr);
    vkCmdWriteTimestamp(cmds_[cur_], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, 1);
    if (!submit() || !wait(cur_ ^ 1) || !wait(cur_)) return false;

    const VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;
    std::uint64_t stamps[2] = {0, 0};
    if (vkGetQueryPoolResults(ctx_->device, queries_, 0, 2, sizeof(stamps), stamps, 8, flags) == VK_SUCCESS)
        ctx_->last_gpu_ms = double(stamps[1] - stamps[0]) * ctx_->timestamp_period_ns / 1e6;
    if (ctx_->prof_pool && !ctx_->prof_shaders.empty()) {
        std::vector<std::uint64_t> ts(ctx_->prof_shaders.size() + 1u, 0);
        if (vkGetQueryPoolResults(ctx_->device, ctx_->prof_pool, 0, std::uint32_t(ts.size()), ts.size() * 8u, ts.data(), 8,
                                  flags) == VK_SUCCESS) {
            std::map<std::uint32_t, std::pair<double, int>> per;
            for (size_t i = 1; i < ts.size(); ++i) {
                auto& e = per[ctx_->prof_shaders[i - 1]];
                e.first += double(ts[i] - ts[i - 1]) * ctx_->timestamp_period_ns / 1e6;
                e.second++;
            }
            for (const auto& kv : per)
                HP_LOGI("hdrplus prof %-16s %8.1fms x%d", shader_asset_name(static_cast<Shader>(kv.first)), kv.second.first,
                        kv.second.second);
        }
    }
    return true;
}

// Exposure relative to the reference in upstream's units (1/100 EV, rounded); the darkest frame is the reference.
void set_brackets(Merge& m, const float* isoTime) {
    const size_t n = m.frames.size();
    for (size_t i = 0; i < n; ++i)
        if (!(isoTime[i] > 0.0f) || !std::isfinite(isoTime[i])) return;  // unknown exposure: uniform merge
    const auto [lo, hi] = std::minmax_element(isoTime, isoTime + n);
    if (*hi - *lo <= 1e-6f * *hi) return;
    m.ref = std::uint32_t(lo - isoTime);
    m.uniform = false;
    double corr1 = 0.0, corr2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        Frame& f = m.frames[i];
        const int stops = int(std::round((std::log2(double(isoTime[i]) / *lo) - 2.0) * 100.0)) + 200;
        f.exposure = std::pow(2.0, stops / 100.0);
        f.gain = float(std::pow(2.0, -stops / 100.0));
        f.uniform = stops == 0;
        corr1 += 0.5 + 0.5 / f.exposure;
        corr2 += std::min(4.0, f.exposure);
    }
    m.noiseScale = corr1 / corr2;
}

}  // namespace
}  // namespace hdrplus
}  // namespace rawlens

extern "C" {

void hdrplus_default_params(HdrPlusParams* p) {
    if (p == nullptr) return;
    *p = HdrPlusParams{};
    p->strength = 13.0f;
    p->tile_size = 32;
    p->search_distance = 64;
    p->high_quality = 1;  // matches HdrPlusSettings default (HQ frequency)
    p->exposure_control = 1;
}

int hdrplus_merge(HdrPlusContext* ctx, const uint16_t* const* frames, const float* black_by_phase, const float* white,
                  int frame_count, int width, int height, int ref_index, const HdrPlusParams* params, float* out,
                  char* errmsg, size_t errmsg_len) {
    using namespace rawlens::hdrplus;
    std::string err;
    const auto fail = [&](const std::string& m) -> int {
        if (errmsg != nullptr && errmsg_len > 0) {
            std::strncpy(errmsg, m.c_str(), errmsg_len - 1);
            errmsg[errmsg_len - 1] = '\0';
        }
        return -1;
    };
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE) return fail("hdrplus: null context");
    if (ctx->loaded_shaders != kShaderCount) return fail("hdrplus: shaders not loaded");
    if (frames == nullptr || black_by_phase == nullptr || white == nullptr || params == nullptr ||
        (out == nullptr && params->write_output == nullptr))
        return fail("hdrplus: null merge argument");
    if (frame_count < 2 || frame_count > 64) return fail("hdrplus: need 2..64 frames");
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) return fail("hdrplus: dimensions must be nonzero/even");
    if (ref_index < 0 || ref_index >= frame_count) return fail("hdrplus: ref_index out of range");
    for (int i = 0; i < frame_count; ++i)
        if (frames[i] == nullptr) return fail("hdrplus: null frame pointer");

    hp::Config config;
    config.strength = params->strength;
    config.tileSize = params->tile_size;
    config.searchDistance = params->search_distance;
    if (!hp::valid(config)) return fail("hdrplus: invalid config (strength 1..22, tile 16/32, search 32/64/128)");
    const auto strengths = [](const float* v, size_t n) {
        return v == nullptr || std::all_of(v, v + n, [](float s) { return s >= 1.0f && s <= 22.0f; });
    };
    int mapW = 0, mapH = 0;
    hdrplus_strength_map_cells(width, height, &mapW, &mapH);
    if (!strengths(params->frame_strengths, size_t(frame_count)))
        return fail("hdrplus: frame_strengths must hold frame_count finite 1..22 values");
    if (!strengths(params->strength_maps, size_t(frame_count) * size_t(mapW) * size_t(mapH)))
        return fail("hdrplus: strength_maps must hold N*mw*mh finite 1..22 values");

    const bool hq = params->high_quality != 0;
    hp::Geometry spatial;
    hp::FrequencyGeometry freq;
    try {
        if (hq)
            freq = hp::makeFrequencyGeometry(std::uint32_t(width), std::uint32_t(height), config);
        else
            spatial = hp::makeGeometry(std::uint32_t(width), std::uint32_t(height), config);
    } catch (const std::exception& e) {
        return fail(std::string("hdrplus geometry: ") + e.what());
    }

    arena_reset_peak();
    Merge m(ctx, err);
    m.W = std::uint32_t(width);
    m.H = std::uint32_t(height);
    m.ref = std::uint32_t(ref_index);
    m.blackKnown = params->exposure_control != 0;
    m.maps = params->strength_maps;
    m.mapCells = {mapW, mapH};
    float top = 1.0f, blackSum[4] = {0, 0, 0, 0};
    double isoSum = 0.0;
    for (int i = 0; i < frame_count; ++i) {
        Frame f;
        f.data = frames[i];
        f.strength = params->frame_strengths ? params->frame_strengths[i] : params->strength;
        for (int k = 0; k < 4; ++k) {
            f.black[k] = black_by_phase[i * 4 + k];
            if (m.blackKnown) {
                f.blackMean += std::trunc(f.black[k]) / 4.0f;
                blackSum[k] += std::trunc(f.black[k]);
            }
        }
        const float* c = params->color_factors ? params->color_factors + 3 * i : nullptr;
        if (m.blackKnown && c && c[0] > 0.0f && c[1] > 0.0f && c[2] > 0.0f) {
            // Factors go by position in the quad, whatever the CFA, like upstream.
            const float mean = 0.25f * (c[0] + 2.0f * c[1] + c[2]);
            f.factor[0] = mean / c[0];
            f.factor[1] = f.factor[2] = mean / c[1];
            f.factor[3] = mean / c[2];
        }
        top = std::max(top, white[i]);
        if (params->iso_time) isoSum += params->iso_time[i];
        m.frames.push_back(f);
    }
    // Codes use the whole 16 bits, so warped samples keep fractions of a raw code.
    m.scale = std::ldexp(1.0f, std::max(0, 16 - int(std::ceil(std::log2(double(top) + 1.0)))));
    if (params->brackets != 0 && params->iso_time != nullptr) set_brackets(m, params->iso_time);
    m.white = white[m.ref];
    m.hq = hq;
    if (m.uniform && m.blackKnown && (params->noise_slope > 0.0f || params->noise_offset > 0.0f)) {
        m.noiseSlope = std::max(0.0f, params->noise_slope);
        m.noiseOffset = std::max(0.0f, params->noise_offset);
        // The gate compares raw values, so exposure drift has to be evened out first.
        const float* t = params->iso_time;
        if (t != nullptr && std::all_of(t, t + frame_count, [](float v) { return v > 0.0f && std::isfinite(v); }))
            for (int i = 0; i < frame_count; ++i) m.frames[i].gain = t[m.ref] / t[i];
    }

    // find_hotpixels: full correction when the exposure is unknown, else by the light the burst gathered.
    float strength = 1.0f;
    if (m.blackKnown && params->iso_time != nullptr && params->iso_time[0] > 0.0f)
        strength = float((std::clamp(isoSum / std::sqrt(double(frame_count)), 5.0, 80.0) - 5.0) / 75.0);
    if (strength > 0.001f && width > 4 && height > 4) {
        for (float& b : blackSum) b = m.blackKnown ? b / float(frame_count) : -1.0f;
        // White is the largest code only for well-behaved sensors, so leave a factor of two.
        const bool narrow = 2.0 * double(top) * frame_count < 65536.0 && top <= 4095.0f;
        const auto search = narrow ? find_hot_pixels<std::uint16_t> : find_hot_pixels<std::uint32_t>;
        const std::array<float, 4> black{blackSum[0], blackSum[1], blackSum[2], blackSum[3]};
        const float threshold = m.blackKnown ? 2.0f : 1.0f, multiplier = m.blackKnown ? 1.0f : 2.0f;
        m.hotSearch = std::async(std::launch::async, [=, slope = m.noiseSlope, offset = m.noiseOffset] {
            auto found = search(frames, frame_count, width, height, black.data(), threshold, multiplier, strength, slope, offset);
            std::sort(found.begin(), found.end(), [](const HotPixel& a, const HotPixel& b) {
                return std::pair(a.y >> 1, a.x >> 1) < std::pair(b.y >> 1, b.x >> 1);
            });
            return found;
        });
    }

    if (!m.init() || !(m.shifted() ? m.frequencyByNoise(freq) : hq ? m.frequency(freq) : m.fused() ? m.spatialByNoise(spatial) : m.spatial(spatial)) || !m.finish())
        return fail(err.empty() ? "hdrplus: merge failed" : err);
    // Only the staged result (4 B/px) is alive while a sink allocates its output.
    m.release();
    for (int k = 0; k < 2; ++k) {
        const size_t first = k ? size_t(m.split()) * 2u * size_t(width) : 0u;
        const size_t last = k ? size_t(width) * size_t(height) : size_t(m.split()) * 2u * size_t(width);
        if (out != nullptr)
            hdrplus_copy(out + first, m.out(k), (last - first) * sizeof(float));
        else if (params->write_output(params->write_output_user, m.out(k), first, last - first) != 0)
            return fail("hdrplus: output sink failed");
    }
    HP_LOGI("hdrplus merge %s %dx%d N=%d ref=%u%s gpu=%.1fms hot=%zu peak %.0f MB (%.1f B/px)",
            hq ? "frequency" : "spatial", width, height, frame_count, m.ref, m.uniform ? "" : " brackets",
            ctx->last_gpu_ms, m.hot.size(), double(arena_peak_bytes()) / 1048576.0,
            double(arena_peak_bytes()) / (double(width) * height));
    return 0;
}

}  // extern "C"
