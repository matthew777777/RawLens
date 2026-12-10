// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Translation of the upstream pipeline/src/HdrPlusRecorder.cpp (recordReference,
// per-companion prepare/align/merge, recordFinalize, and the frequency
// recorder) plus the runHdrPlus/runHdrPlusFrequency drive loops from
// AndroidBurstCoordinator.cpp.
//
// Preserved exactly: descriptor bindings, dispatch group counts, barrier
// placement and semantics, pass order, the align-slot copy, and the
// total-mismatch clear. Host-only differences (no effect on output bits):
// run-scoped allocation instead of the upstream aliasing arena, one descriptor
// set per dispatch from a run pool, sequential uploads through one staging
// frame followed by one compute submission, and one whole-run GPU timestamp
// pair instead of per-chunk queries.
//
// Intentional deviations from upstream toward Burst Photo (hdr-plus-swift
// 69cb057, exposure-control-off uniform path; see PARITY.md): the tile
// border pass is skipped (upstream returns early for unknown black), the
// frame count divides instead of multiplying by a reciprocal, and the
// reference accumulates in frame order over a cleared accumulator.
#include <array>
#include <cstdlib>
#include <map>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
#include <cmath>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hdrplus_host.h"
#include "hdrplus_internal.h"
#include "hdrplus_platform.h"

namespace rawlens {
namespace hdrplus {
namespace {

constexpr std::uint32_t divUp(std::uint32_t x, std::uint32_t y) { return (x + y - 1u) / y; }

// The fence must complete before the CPU overwrites staging or any resource
// is freed. The final transfer barrier also makes uploads visible to compute
// in the later submission on this same queue.
bool upload_frames(HdrPlusContext* ctx, RunArena& inputsArena,
                   const std::vector<GpuImage*>& inputs, const uint16_t* const* frames,
                   VkDeviceSize frameBytes, std::string& err) {
    RunArena stagingArena(ctx->device, ctx->physical);
    GpuBuffer* stage = stagingArena.staging(frameBytes, err);
    if (stage == nullptr) return false;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkResult result = vkAllocateCommandBuffers(ctx->device, &ai, &cmd);
    if (result != VK_SUCCESS) {
        err = "hdrplus: upload command buffer allocation failed";
        return false;
    }
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    result = vkCreateFence(ctx->device, &fi, nullptr, &fence);
    for (size_t i = 0; result == VK_SUCCESS && i < inputs.size(); ++i) {
        std::memcpy(stage->mapped, frames[i], static_cast<size_t>(frameBytes));
        result = vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (result == VK_SUCCESS) result = vkBeginCommandBuffer(cmd, &bi);
        if (result != VK_SUCCESS) break;
        if (i == 0) inputsArena.transition_all_to_general(cmd);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {inputs[i]->width, inputs[i]->height, 1};
        vkCmdCopyBufferToImage(cmd, stage->buffer, inputs[i]->image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &barrier, 0, nullptr, 0, nullptr);
        result = vkEndCommandBuffer(cmd);
        if (result == VK_SUCCESS) result = vkResetFences(ctx->device, 1, &fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (result == VK_SUCCESS) result = vkQueueSubmit(ctx->queue, 1, &si, fence);
        if (result == VK_SUCCESS) {
            result = vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 60'000'000'000ull);
            // A timeout does not cancel submitted work. Drain before freeing
            // the upload resources (device loss also permits cleanup).
            if (result != VK_SUCCESS) vkDeviceWaitIdle(ctx->device);
        }
    }
    if (fence) vkDestroyFence(ctx->device, fence, nullptr);
    vkFreeCommandBuffers(ctx->device, ctx->pool, 1, &cmd);
    if (result != VK_SUCCESS) {
        err = "hdrplus: frame upload failed (VkResult " + std::to_string(result) + ")";
        return false;
    }
    HP_LOGI("hdrplus upload: %zu frames, staging=%llu bytes (released before merge scratch)",
            inputs.size(), static_cast<unsigned long long>(frameBytes));
    return true;
}

// Push-constant structs mirror the GLSL blocks (copied from the upstream
// HdrPlusRecorder.cpp anonymous namespace; ivec2 members are 8-byte aligned),
// except AccumulatePc/MismatchNormPc carry the frame count for an upstream-
// exact division instead of its reciprocal multiply.
struct PreparePc {
    float blackDelta[4];
    std::int32_t padX, padY, width, height, paddedWidth, paddedHeight;
};
struct HotPixelPc {
    std::int32_t count, alignPad, padX, padY, width, height;
};
struct SizePc {
    std::int32_t width, height;
};
struct BlurPc {
    std::int32_t width, height, srcX, srcY, dstX, dstY, kernelSize, stride, direction, quantizeHalf;
};
struct UpsamplePc {
    std::int32_t srcX, srcY, dstX, dstY;
    float scaleX, scaleY;
};
struct TileCostPc {
    std::int32_t levelWidth, levelHeight, tilesX, tilesY, downscale, tileSize, useSsd;
};
struct BestTilePc {
    std::int32_t tilesX, tilesY, downscale;
};
struct WarpPc {
    std::int32_t width, height, padX, padY, paddedWidth, paddedHeight, tilesX, tilesY, halfTileSize;
};
struct ColorDiffPc {
    std::int32_t cellsX, cellsY, aX, aY, bX, bY;
};
struct MeanPc {
    std::int32_t count;
    float pixels;
};
struct WeightPc {
    std::int32_t cellsX, cellsY;
    float robustness;
    std::int32_t mapOffset;  // <0 keeps the upstream path (map ignored)
    std::int32_t pad;
};
// Uploaded strength maps: all N maps concatenated in one device buffer,
// sliceFloats floats each (Fast: one robustness per block; HQ: one
// robustnessNorm/readNoise/maxMotionNorm triple per block). use=false
// binds the buffer but records mapOffset -1 (upstream path). mapW/mapH
// are the unpadded map dims (HQ clamps padded tiles into them).
struct MapBinding {
    const GpuBuffer* buffer = nullptr;
    std::uint32_t sliceFloats = 0;
    bool use = false;
    std::int32_t mapW = 0, mapH = 0;
};
struct AccumulatePc {
    std::int32_t width, height, padX, padY, cellsX, cellsY;
    std::int32_t count;  // upstream divides by N (not multiply by 1/N)
    std::int32_t mode;
};
struct FinalizePc {
    float black[4];
    float white;
    std::int32_t alignPad, width, height;
};
struct TilesPc {
    std::int32_t tilesX, tilesY;
};
struct ToRgbaPc {
    std::int32_t width, height, cropX, cropY, offsetX, offsetY, paddedWidth, paddedHeight;
};
struct WarpRgbaPc {
    std::int32_t width, height, cropX, cropY, paddedWidth, paddedHeight, tilesX, tilesY, halfTileSize;
    std::int32_t alignPad;  // ivec2 offset is 8-byte aligned in the GLSL block
    std::int32_t offsetX, offsetY;
    std::int32_t continuous;
};
struct WarpRgbaRawPc {
    WarpRgbaPc warp;
    std::int32_t alignPad[3];  // vec4 blackDelta is 16-byte aligned
    float blackDelta[4];
    std::int32_t padX, padY, rawWidth, rawHeight;
};
static_assert(sizeof(WarpRgbaRawPc) == 96, "WarpRgbaRawPc layout");
struct MismatchPc {
    std::int32_t tilesX, tilesY, rgbaWidth, rgbaHeight;
};
struct RegionPc {
    std::int32_t originX, originY, width, height;
};
struct MismatchNormPc {
    std::int32_t tilesX, tilesY;
    std::int32_t frames;  // upstream divides by N (not multiply by 1/N)
};
struct FreqMergePc {
    std::int32_t tilesX, tilesY;
    float robustnessNorm, readNoise, maxMotionNorm;
    std::int32_t mapOffset;  // <0 keeps the upstream path (map ignored)
    std::int32_t mapOriginX, mapOriginY;  // unpadded origin in padded-raw px
    std::int32_t mapW, mapH;  // unpadded map dims
};
struct BackwardPc {
    std::int32_t tilesX, tilesY;
    float frames;
};
struct FreqAccumulatePc {
    std::int32_t width, height, offsetX, offsetY, mode;
};

// Guards against compiler padding surprises (sizes derived from the GLSL
// std430 layouts, cross-checked with the upstream structs).
static_assert(sizeof(PreparePc) == 40, "PreparePc layout");
static_assert(sizeof(HotPixelPc) == 24, "HotPixelPc layout");
static_assert(sizeof(BlurPc) == 40, "BlurPc layout");
static_assert(sizeof(TileCostPc) == 28, "TileCostPc layout");
static_assert(sizeof(WarpPc) == 36, "WarpPc layout");
static_assert(sizeof(AccumulatePc) == 32, "AccumulatePc layout");
static_assert(sizeof(FinalizePc) == 32, "FinalizePc layout");
static_assert(sizeof(WarpRgbaPc) == 52, "WarpRgbaPc layout");
static_assert(sizeof(FreqMergePc) == 40, "FreqMergePc layout");

VkDeviceSize alignUp256(VkDeviceSize v) { return (v + 255u) / 256u * 256u; }

std::string levelName(bool reference, std::size_t level) {
    return std::string(reference ? "hdrp_ref_l" : "hdrp_comp_l") + std::to_string(level);
}

struct RawNormalization {
    float blackByPhase[4] = {0, 0, 0, 0};
    float whiteLevel = 1.0f;
};

}  // namespace

// Named scratch store with arena-like lookup (image(name)/buffer(name)).
class Scratch {
   public:
    Scratch(RunArena& arena, std::string& err) : arena_(arena), err_(err) {}

    bool addImage(const std::string& name, VkFormat format, std::uint32_t w, std::uint32_t h) {
        GpuImage* img = arena_.image(format, w, h, err_);
        if (img == nullptr) return false;
        images_[name] = img;
        return true;
    }
    // Second name for an image whose lifetime does not overlap [existing]'s (same format and size):
    // same floats, one allocation fewer (upstream aliases by lifetime too).
    bool alias(const std::string& name, const std::string& existing) {
        images_[name] = images_.at(existing);
        return true;
    }
    bool addBuffer(const std::string& name, VkDeviceSize bytes) {
        GpuBuffer* buf = arena_.buffer(bytes, err_);
        if (buf == nullptr) return false;
        buffers_[name] = buf;
        return true;
    }
    const GpuImage& image(const std::string& name) const { return *images_.at(name); }
    const GpuBuffer& buffer(const std::string& name) const { return *buffers_.at(name); }
    // Debug dumps must not fail merges whose layout lacks the resource
    // (spatial-only images in frequency runs): presence queries for those.
    bool hasImage(const std::string& name) const { return images_.count(name) != 0u; }
    bool hasBuffer(const std::string& name) const { return buffers_.count(name) != 0u; }

    // Upstream makeHdrPlusScratchLayout, omitting the unused RGBA output.
    // Lifetimes drive upstream aliasing; this host uses one allocation each.
    bool buildSpatial(const hp::Geometry& g) {
        const std::uint32_t cellsX = g.width / 2u, cellsY = g.height / 2u;
        if (!addImage("hdrp_ref_padded", VK_FORMAT_R32_SFLOAT, g.paddedWidth, g.paddedHeight) ||
            !addImage("hdrp_comp_padded", VK_FORMAT_R32_SFLOAT, g.paddedWidth, g.paddedHeight) ||
            !addImage("hdrp_aligned", VK_FORMAT_R32_SFLOAT, g.width, g.height) ||
            !addImage("hdrp_ref_blur", VK_FORMAT_R32_SFLOAT, g.width, g.height) ||
            !addImage("hdrp_comp_blur", VK_FORMAT_R32_SFLOAT, g.width, g.height) ||
            !addImage("hdrp_diff", VK_FORMAT_R32_SFLOAT, cellsX, cellsY) ||
            !addImage("hdrp_weight", VK_FORMAT_R32_SFLOAT, cellsX, cellsY) ||
            !addImage("hdrp_accum", VK_FORMAT_R32_SFLOAT, g.width, g.height) ||
            // Finalize writes cfa after the last companion merge read comp_blur: -4 B/px.
            !alias("hdrp_cfa", "hdrp_comp_blur") ||
            !addImage("hdrp_pyr_tmp_b", VK_FORMAT_R32_SFLOAT, g.levels.front().width,
                      g.levels.front().height))
            return false;
        std::uint64_t maxTiles = 1u;
        for (std::size_t i = 0; i < g.levels.size(); ++i) {
            if (!addImage(levelName(true, i), VK_FORMAT_R32_SFLOAT, g.levels[i].width,
                          g.levels[i].height) ||
                !addImage(levelName(false, i), VK_FORMAT_R32_SFLOAT, g.levels[i].width,
                          g.levels[i].height))
                return false;
            maxTiles = std::max<std::uint64_t>(
                maxTiles, std::uint64_t(g.levels[i].tilesX) * g.levels[i].tilesY);
        }
        return addBuffer("hdrp_align_a", maxTiles * 8u) && addBuffer("hdrp_align_b", maxTiles * 8u) &&
               addBuffer("hdrp_align_c", maxTiles * 8u) &&
               addBuffer("hdrp_tile_cost", maxTiles * 25u * 4u) &&
               addBuffer("hdrp_columns", std::uint64_t(cellsX) * 8u) && addBuffer("hdrp_noise", 16u);
    }

    // Upstream makeHdrPlusFrequencyScratchLayout without the unused RGBA output.
    bool buildFrequency(const hp::FrequencyGeometry& f, std::uint32_t width, std::uint32_t height,
                        std::uint32_t frameCount) {
        const auto& g = f.align;
        if (!addImage("hdrp_ref_padded", VK_FORMAT_R32_SFLOAT, g.paddedWidth, g.paddedHeight) ||
            !addImage("hdrp_comp_padded", VK_FORMAT_R32_SFLOAT, g.paddedWidth, g.paddedHeight) ||
            !addImage("hdrp_pyr_tmp_b", VK_FORMAT_R32_SFLOAT, g.levels.front().width,
                      g.levels.front().height))
            return false;
        std::uint64_t maxTiles = 1u;
        for (std::size_t i = 0; i < g.levels.size(); ++i) {
            if (!addImage(levelName(true, i), VK_FORMAT_R32_SFLOAT, g.levels[i].width,
                          g.levels[i].height) ||
                !addImage(levelName(false, i), VK_FORMAT_R32_SFLOAT, g.levels[i].width,
                          g.levels[i].height))
                return false;
            maxTiles = std::max<std::uint64_t>(
                maxTiles, std::uint64_t(g.levels[i].tilesX) * g.levels[i].tilesY);
        }
        if (!addImage("hdrq_ref_rgba", VK_FORMAT_R32G32B32A32_SFLOAT, f.rgbaWidth, f.rgbaHeight) ||
            !addImage("hdrq_aligned_rgba", VK_FORMAT_R32G32B32A32_SFLOAT, f.rgbaWidth, f.rgbaHeight) ||
            // The pass finish (backward DFT -> accumulate) runs after the pass's last read of aligned_rgba: -4 B/px.
            !alias("hdrq_out_rgba", "hdrq_aligned_rgba") ||
            !addImage("hdrq_ref_ft", VK_FORMAT_R16G16B16A16_SFLOAT, 2u * f.rgbaWidth, f.rgbaHeight) ||
            !addImage("hdrq_aligned_ft", VK_FORMAT_R16G16B16A16_SFLOAT, 2u * f.rgbaWidth,
                      f.rgbaHeight) ||
            !addImage("hdrq_final_ft", VK_FORMAT_R32G32B32A32_SFLOAT, 2u * f.rgbaWidth, f.rgbaHeight) ||
            !addImage("hdrq_rms", VK_FORMAT_R32G32B32A32_SFLOAT, f.tilesX, f.tilesY) ||
            !addImage("hdrq_mismatch", VK_FORMAT_R32_SFLOAT, f.tilesX, f.tilesY) ||
            !addImage("hdrq_total_mismatch", VK_FORMAT_R32_SFLOAT, f.tilesX, f.tilesY) ||
            !addImage("hdrq_shift_tex", VK_FORMAT_R32G32B32A32_SFLOAT, 32u, 49u) ||
            !addImage("hdrp_accum", VK_FORMAT_R32_SFLOAT, width, height) ||
            // hdrp_finalize is per texel (reads accum at q, then writes cfa at q): in place, -4 B/px.
            !alias("hdrp_cfa", "hdrp_accum"))
            return false;
        const auto& level0 = g.levels.front();
        return addBuffer("hdrp_align_a", maxTiles * 8u) && addBuffer("hdrp_align_b", maxTiles * 8u) &&
               addBuffer("hdrp_align_c", maxTiles * 8u) &&
               addBuffer("hdrp_tile_cost", maxTiles * 25u * 4u) && addBuffer("hdrq_mean", 16u) &&
               addBuffer("hdrq_shift_table", 49u * 64u * 8u) &&
               // Slots are indexed by original frame index, including the
               // reference slot. Retain stride/alignment, allocate N slots.
               addBuffer("hdrq_align_store", frameCount *
                                                 alignUp256(std::uint64_t(level0.tilesX) *
                                                            level0.tilesY * 8u));
    }

   private:
    RunArena& arena_;
    std::string& err_;
    std::unordered_map<std::string, GpuImage*> images_;
    std::unordered_map<std::string, GpuBuffer*> buffers_;
};

namespace {
ImageBinding ib(std::uint32_t b, const GpuImage& i) { return {b, i.view}; }
BufferBinding bb(std::uint32_t b, const GpuBuffer& buf) {
    return {b, buf.buffer, 0, buf.bytes};
}
}  // namespace

// 1:1 port of rawr::raw_gpu_pipeline::HdrPlusRecorder.
class Recorder {
   public:
    Recorder(HdrPlusContext* ctx, RunDescriptors& desc, VkCommandBuffer& cmd, Scratch& scratch,
             hp::Config config, hp::Geometry geometry, const float* frameStrengths, MapBinding maps,
             std::string& err)
        : ctx_(ctx),
          desc_(desc),
          cmd_(cmd),
          scratch_(scratch),
          config_(config),
          geometry_(std::move(geometry)),
          frameStrengths_(frameStrengths),
          maps_(maps),
          err_(err) {}

    void setHotPixels(VkBuffer buffer, std::uint32_t count) noexcept {
        hotPixelBuffer_ = buffer;
        hotPixelCount_ = count;
    }
    void setPads(std::uint32_t left, std::uint32_t top) noexcept {
        geometry_.padLeft = left;
        geometry_.padTop = top;
    }
    std::uint32_t levelCount() const noexcept { return std::uint32_t(geometry_.levels.size()); }
    // hdrp_prepare's mapping for a frame, for consumers that read RAW16 directly.
    bool hasHotPixels() const noexcept { return hotPixelBuffer_ != VK_NULL_HANDLE && hotPixelCount_ != 0u; }
    void prepareParams(const RawNormalization& frame, float blackDelta[4], std::int32_t pad[2],
                       std::int32_t size[2]) const noexcept {
        for (int i = 0; i < 4; ++i) blackDelta[i] = reference_.blackByPhase[i] - frame.blackByPhase[i];
        pad[0] = std::int32_t(geometry_.padLeft);
        pad[1] = std::int32_t(geometry_.padTop);
        size[0] = std::int32_t(geometry_.width);
        size[1] = std::int32_t(geometry_.height);
    }

    bool recordReference(VkImageView rawU16, const RawNormalization& frame, std::uint32_t frameCount);
    bool recordReferenceAccumulate(std::uint32_t frameCount);
    bool recordReferencePrepare(VkImageView rawU16, const RawNormalization& frame);
    bool recordCompanionPadded(VkImageView rawU16, const RawNormalization& frame);
    bool recordCompanionPrepare(VkImageView rawU16, const RawNormalization& frame);
    bool recordCompanionAlignLevel(std::uint32_t n);
    bool recordCompanionMerge(std::uint32_t frameCount, std::uint32_t frameIndex);
    bool recordFinalize();

   private:
    bool run(Shader shader, std::initializer_list<ImageBinding> images,
             std::initializer_list<BufferBinding> buffers, const void* push, std::uint32_t pushBytes,
             std::uint32_t gx, std::uint32_t gy) {
        return record(ctx_, desc_, cmd_, shader, images.begin(),
                      static_cast<std::uint32_t>(images.size()), buffers.begin(),
                      static_cast<std::uint32_t>(buffers.size()), push, pushBytes, gx, gy, err_);
    }
    bool recordPrepare(bool reference, VkImageView rawU16, const RawNormalization& frame);
    bool recordPyramid(bool reference);
    bool recordBlur(const GpuImage& src, std::array<std::int32_t, 2> srcOffset,
                    const GpuImage& dst, std::uint32_t w, std::uint32_t h, std::int32_t kernelSize,
                    std::int32_t stride, bool quantizeHalf);

    HdrPlusContext* ctx_;
    RunDescriptors& desc_;
    VkCommandBuffer& cmd_;  // the active command buffer (companion streaming switches it)
    Scratch& scratch_;
    hp::Config config_{};
    hp::Geometry geometry_{};
    // Optional per-frame strengths (caller-owned, frame_count entries);
    // nullptr merges every companion at config_.strength.
    const float* frameStrengths_ = nullptr;
    // Strength maps (always bound; use=false records mapOffset -1).
    MapBinding maps_;
    RawNormalization reference_{};
    VkBuffer hotPixelBuffer_ = VK_NULL_HANDLE;
    std::uint32_t hotPixelCount_ = 0;
    std::string& err_;
};

bool Recorder::recordPrepare(bool reference, VkImageView rawU16, const RawNormalization& frame) {
    const auto& dst = scratch_.image(reference ? "hdrp_ref_padded" : "hdrp_comp_padded");
    PreparePc pc{};
    for (int i = 0; i < 4; ++i) pc.blackDelta[i] = reference_.blackByPhase[i] - frame.blackByPhase[i];
    pc.padX = std::int32_t(geometry_.padLeft);
    pc.padY = std::int32_t(geometry_.padTop);
    pc.width = std::int32_t(geometry_.width);
    pc.height = std::int32_t(geometry_.height);
    pc.paddedWidth = std::int32_t(geometry_.paddedWidth);
    pc.paddedHeight = std::int32_t(geometry_.paddedHeight);
    if (!run(Shader::HdrpPrepare, {{0u, rawU16}, ib(1, dst)}, {}, &pc, sizeof(pc),
             divUp(geometry_.paddedWidth, 16), divUp(geometry_.paddedHeight, 16)))
        return false;
    compute_write_barrier(cmd_);
    if (hotPixelBuffer_ && hotPixelCount_) {
        HotPixelPc hpc{std::int32_t(hotPixelCount_), 0, pc.padX, pc.padY, pc.width, pc.height};
        if (!run(Shader::HdrpHotPixel, {ib(0, dst)}, {{1u, hotPixelBuffer_}}, &hpc, sizeof(hpc),
                 divUp(hotPixelCount_, 64), 1))
            return false;
        compute_write_barrier(cmd_);
    }
    return true;
}

bool Recorder::recordBlur(const GpuImage& src, std::array<std::int32_t, 2> srcOffset,
                          const GpuImage& dst, std::uint32_t w, std::uint32_t h,
                          std::int32_t kernelSize, std::int32_t stride, bool quantizeHalf) {
    // One dispatch runs both separable passes (hdrp_blur.comp, bit-identical
    // to upstream's x-into-temp then y), so no full-size temp image.
    BlurPc x{std::int32_t(w), std::int32_t(h), srcOffset[0], srcOffset[1], 0, 0, kernelSize, stride,
             0,           quantizeHalf ? 1 : 0};
    // Mobile variant (hdrp_blur16.comp, same floats): Bayer quads, gathers, vec4 staging.
    if (kernelSize == 16 && stride == 2 && w % 2u == 0u && h % 2u == 0u) {
        if (!run(Shader::HdrpBlur16, {ib(0, src), ib(1, dst)}, {}, &x, sizeof(x), divUp(w / 2u, 16),
                 divUp(h / 2u, 32)))
            return false;
        compute_write_barrier(cmd_);
        return true;
    }
    if (!run(Shader::HdrpBlur, {ib(0, src), ib(1, dst)}, {}, &x, sizeof(x), divUp(w, 16),
             divUp(h, 16)))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

bool Recorder::recordPyramid(bool reference) {
    const auto& padded = scratch_.image(reference ? "hdrp_ref_padded" : "hdrp_comp_padded");
    const auto& tmpB = scratch_.image("hdrp_pyr_tmp_b");
    for (std::size_t i = 0; i < geometry_.levels.size(); ++i) {
        const auto& level = geometry_.levels[i];
        const auto& dst = scratch_.image(levelName(reference, i));
        const GpuImage* src = &padded;
        if (i > 0) {
            // Upstream build_pyramid: blur(previous level, pattern 1, kernel 2), then pool.
            const auto& prev = geometry_.levels[i - 1];
            if (!recordBlur(scratch_.image(levelName(reference, i - 1)), {0, 0}, tmpB,
                            prev.width, prev.height, 2, 1, true))
                return false;
            src = &tmpB;
        }
        SizePc pc{std::int32_t(level.width), std::int32_t(level.height)};
        if (!run(Shader::HdrpAvgPool, {ib(0, *src), ib(1, dst)}, {}, &pc, sizeof(pc),
                 divUp(level.width, 16), divUp(level.height, 16)))
            return false;
        compute_write_barrier(cmd_);
    }
    return true;
}

bool Recorder::recordReference(VkImageView rawU16, const RawNormalization& frame,
                               std::uint32_t frameCount) {
    (void)frameCount;  // the reference's own accumulation happens in frame order (below)
    reference_ = frame;
    if (!recordPrepare(true, rawU16, frame)) return false;
    if (!recordPyramid(true)) return false;
    const auto& padded = scratch_.image("hdrp_ref_padded");
    const auto& blur = scratch_.image("hdrp_ref_blur");
    const std::array<std::int32_t, 2> pad{std::int32_t(geometry_.padLeft),
                                         std::int32_t(geometry_.padTop)};
    if (!recordBlur(padded, pad, blur, geometry_.width,
                    geometry_.height, 16, 2, false))
        return false;
    // Noise level: mean per-cell |ref - blur(ref)| (upstream estimate_color_noise).
    const std::uint32_t cellsX = geometry_.width / 2u, cellsY = geometry_.height / 2u;
    const auto& diff = scratch_.image("hdrp_diff");
    ColorDiffPc cd{std::int32_t(cellsX), std::int32_t(cellsY), pad[0], pad[1], 0, 0};
    if (!run(Shader::HdrpColorDiff, {ib(0, padded), ib(1, blur), ib(2, diff)}, {}, &cd, sizeof(cd),
             divUp(cellsX, 16), divUp(cellsY, 16)))
        return false;
    compute_write_barrier(cmd_);
    SizePc cs{std::int32_t(cellsX), std::int32_t(cellsY)};
    if (!run(Shader::HdrpColumnSum, {ib(0, diff)}, {bb(1, scratch_.buffer("hdrp_columns"))}, &cs,
             sizeof(cs), divUp(cellsX, 64), 1))
        return false;
    compute_write_barrier(cmd_);
    MeanPc mp{std::int32_t(cellsX), float(cellsX) * float(cellsY)};
    if (!run(Shader::HdrpMean, {},
             {bb(0, scratch_.buffer("hdrp_columns")), bb(1, scratch_.buffer("hdrp_noise"))}, &mp,
             sizeof(mp), 1, 1))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

// The reference's own contribution (ref / N) is accumulated in frame order
// with the companions (upstream adds it when the frame loop reaches ref_idx;
// accumulating first would associate the running sum differently).
bool Recorder::recordReferenceAccumulate(std::uint32_t frameCount) {
    const auto& padded = scratch_.image("hdrp_ref_padded");
    const std::uint32_t cellsX = geometry_.width / 2u, cellsY = geometry_.height / 2u;
    AccumulatePc ap{std::int32_t(geometry_.width),  std::int32_t(geometry_.height),
                    std::int32_t(geometry_.padLeft), std::int32_t(geometry_.padTop),
                    std::int32_t(cellsX), std::int32_t(cellsY), std::int32_t(frameCount), 0};
    if (!run(Shader::HdrpAccumulate,
             {ib(0, padded), ib(1, scratch_.image("hdrp_aligned")), ib(2, scratch_.image("hdrp_weight")),
              ib(3, scratch_.image("hdrp_accum"))},
             {}, &ap, sizeof(ap), divUp(geometry_.width, 16), divUp(geometry_.height, 16)))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

// 1:1 port of rawr::raw_gpu_pipeline::HdrPlusFrequencyRecorder.
class FrequencyRecorder {
   public:
    FrequencyRecorder(HdrPlusContext* ctx, RunDescriptors& desc, VkCommandBuffer& cmd, Scratch& scratch,
                      hp::Config config, hp::FrequencyGeometry geometry, const float* frameStrengths,
                      MapBinding fastMaps, MapBinding hqMaps, std::string& err)
        : ctx_(ctx),
          desc_(desc),
          cmd_(cmd),
          scratch_(scratch),
          config_(config),
          geometry_(std::move(geometry)),
          frameStrengths_(frameStrengths),
          hqMaps_(hqMaps),
          align_(ctx, desc, cmd, scratch, config, geometry_.align, frameStrengths, fastMaps, err),
          err_(err) {}

    Recorder& alignment() noexcept { return align_; }
    void beginPass(std::uint32_t pass) noexcept {
        pass_ = pass;
        // Align-once keeps every frame in the pass-0 padding; passOffset() maps.
        const std::uint32_t prepared = config_.frequencyAlignOnce ? 0u : pass;
        align_.setPads(geometry_.padLeft(prepared), geometry_.padTop(prepared));
    }
    bool alignsThisPass() const noexcept { return !config_.frequencyAlignOnce || pass_ == 0u; }
    bool recordReference(VkImageView rawU16, const RawNormalization& frame);
    bool recordCompanionAlign(VkImageView rawU16, const RawNormalization& frame, std::uint32_t slot);
    bool recordCompanionMerge(std::uint32_t frameCount, std::uint32_t slot);
    bool recordPassFinish(std::uint32_t frameCount);
    bool recordFinalize() { return align_.recordFinalize(); }

   private:
    bool run(Shader shader, std::initializer_list<ImageBinding> images,
             std::initializer_list<BufferBinding> buffers, const void* push, std::uint32_t pushBytes,
             std::uint32_t gx, std::uint32_t gy) {
        return record(ctx_, desc_, cmd_, shader, images.begin(),
                      static_cast<std::uint32_t>(images.size()), buffers.begin(),
                      static_cast<std::uint32_t>(buffers.size()), push, pushBytes, gx, gy, err_);
    }
    std::array<std::int32_t, 2> passOffset() const noexcept {
        if (!config_.frequencyAlignOnce) return {0, 0};
        return {std::int32_t(geometry_.padLeft(0)) - std::int32_t(geometry_.padLeft(pass_)),
                std::int32_t(geometry_.padTop(0)) - std::int32_t(geometry_.padTop(pass_))};
    }
    VkDeviceSize alignSlotBytes() const noexcept {
        const auto& level0 = geometry_.align.levels.front();
        return alignUp256(VkDeviceSize(level0.tilesX) * level0.tilesY * 8u);
    }

    HdrPlusContext* ctx_;
    RunDescriptors& desc_;
    VkCommandBuffer& cmd_;  // the active command buffer (companion streaming switches it)
    Scratch& scratch_;
    hp::Config config_{};
    hp::FrequencyGeometry geometry_{};
    // Optional per-frame strengths (caller-owned, frame_count entries);
    // nullptr merges every companion at config_.strength.
    const float* frameStrengths_ = nullptr;
    // HQ norm triples (always bound; use=false records mapOffset -1).
    MapBinding hqMaps_;
    Recorder align_;
    std::uint32_t pass_ = 0;
    // Align-once passes after the first: the companion's RAW16 view and
    // normalization, warped straight from the codes (no prepare copy).
    VkImageView compRaw_ = VK_NULL_HANDLE;
    RawNormalization compNorm_{};
    std::string& err_;
};

bool FrequencyRecorder::recordCompanionAlign(VkImageView rawU16, const RawNormalization& frame,
                                             std::uint32_t slot) {
    compRaw_ = VK_NULL_HANDLE;
    if (!alignsThisPass()) {
        // hdrq_warp_rgba_raw needs even cell origins (crop + pass offset) and even half tiles.
        const auto off = passOffset();
        const bool even = ((geometry_.cropX + std::uint32_t(off[0])) % 2u == 0u) &&
                          ((geometry_.cropY + std::uint32_t(off[1])) % 2u == 0u) &&
                          geometry_.align.levels.front().tileSize % 2u == 0u;
        if (!align_.hasHotPixels() && even) {
            compRaw_ = rawU16;
            compNorm_ = frame;
            return true;
        }
        return align_.recordCompanionPadded(rawU16, frame);
    }
    if (!align_.recordCompanionPrepare(rawU16, frame)) return false;
    for (std::uint32_t level = align_.levelCount(); level-- > 0;) {
        if (!align_.recordCompanionAlignLevel(level)) return false;
    }
    if (!config_.frequencyAlignOnce) return true;
    if (slot >= hp::kMaxFrequencyFrames) {
        err_ = "hdrplus frequency: too many frames";
        return false;
    }
    const auto& level0 = geometry_.align.levels.front();
    VkMemoryBarrier toTransfer{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         1, &toTransfer, 0, nullptr, 0, nullptr);
    const VkBufferCopy copy{0, slot * alignSlotBytes(), VkDeviceSize(level0.tilesX) * level0.tilesY * 8u};
    vkCmdCopyBuffer(cmd_, scratch_.buffer("hdrp_align_a").buffer,
                    scratch_.buffer("hdrq_align_store").buffer, 1, &copy);
    VkMemoryBarrier toCompute{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &toCompute, 0, nullptr, 0, nullptr);
    return true;
}

bool FrequencyRecorder::recordReference(VkImageView rawU16, const RawNormalization& frame) {
    if (pass_ == 0u) {
        if (!run(Shader::HdrqShiftTable, {}, {bb(0, scratch_.buffer("hdrq_shift_table"))}, nullptr,
                 0u, divUp(49u * 64u, 64u), 1))
            return false;
        // Same bytes as a 32x49 RGBA32F texture for hdrq_merge2 (row = shift, two bins per texel).
        VkMemoryBarrier toTransfer{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             1, &toTransfer, 0, nullptr, 0, nullptr);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {32u, 49u, 1u};
        vkCmdCopyBufferToImage(cmd_, scratch_.buffer("hdrq_shift_table").buffer,
                               scratch_.image("hdrq_shift_tex").image, VK_IMAGE_LAYOUT_GENERAL, 1, &bic);
        VkMemoryBarrier toCompute{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                  VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &toCompute, 0, nullptr, 0, nullptr);
    }
    if (alignsThisPass() && !align_.recordReferencePrepare(rawU16, frame)) return false;
    const auto& rgba = scratch_.image("hdrq_ref_rgba");
    const std::uint32_t tx = geometry_.tilesX, ty = geometry_.tilesY;
    const auto offset = passOffset();
    ToRgbaPc tr{std::int32_t(geometry_.rgbaWidth),         std::int32_t(geometry_.rgbaHeight),
                std::int32_t(geometry_.cropX),             std::int32_t(geometry_.cropY),
                offset[0],                                 offset[1],
                std::int32_t(geometry_.align.paddedWidth), std::int32_t(geometry_.align.paddedHeight)};
    if (!run(Shader::HdrqToRgba, {ib(0, scratch_.image("hdrp_ref_padded")), ib(1, rgba)}, {}, &tr,
             sizeof(tr), divUp(geometry_.rgbaWidth, 16), divUp(geometry_.rgbaHeight, 16)))
        return false;
    compute_write_barrier(cmd_);
    TilesPc tp{std::int32_t(tx), std::int32_t(ty)};
    if (!run(Shader::HdrqRms, {ib(0, rgba), ib(1, scratch_.image("hdrq_rms"))}, {}, &tp, sizeof(tp),
             divUp(tx, 16), divUp(ty, 16)))
        return false;
    // The reference spectrum seeds both the reference (fp16, merge input) and the running merge (fp32).
    if (!run(Shader::HdrqForwardDft2H, {ib(0, rgba), ib(1, scratch_.image("hdrq_ref_ft"))}, {}, &tp,
             sizeof(tp), tx, ty))
        return false;
    // fp16 ref_ft cannot seed the fp32 running spectrum by image copy (formats differ): the same transform
    // runs again into final_ft in fp32, as upstream does (same input, disjoint outputs, no hazard).
    if (!run(Shader::HdrqForwardDft2, {ib(0, rgba), ib(1, scratch_.image("hdrq_final_ft"))}, {}, &tp,
             sizeof(tp), tx, ty))
        return false;
    compute_write_barrier(cmd_);
    // Per-pass total mismatch starts at zero.
    VkMemoryBarrier toTransfer{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &toTransfer, 0, nullptr, 0, nullptr);
    const VkClearColorValue zero{};
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd_, scratch_.image("hdrq_total_mismatch").image, VK_IMAGE_LAYOUT_GENERAL,
                         &zero, 1, &range);
    VkMemoryBarrier toCompute{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &toCompute, 0, nullptr, 0, nullptr);
    return true;
}

bool FrequencyRecorder::recordCompanionMerge(std::uint32_t frameCount, std::uint32_t slot) {
    const auto& a = geometry_.align;
    const auto& level0 = a.levels.front();
    const std::uint32_t tx = geometry_.tilesX, ty = geometry_.tilesY;
    const auto& refRgba = scratch_.image("hdrq_ref_rgba");
    const auto& alignedRgba = scratch_.image("hdrq_aligned_rgba");
    const auto& mismatch = scratch_.image("hdrq_mismatch");
    const auto offset = passOffset();
    WarpRgbaPc wp{std::int32_t(geometry_.rgbaWidth), std::int32_t(geometry_.rgbaHeight),
                  std::int32_t(geometry_.cropX), std::int32_t(geometry_.cropY),
                  std::int32_t(a.paddedWidth), std::int32_t(a.paddedHeight),
                  std::int32_t(level0.tilesX), std::int32_t(level0.tilesY),
                  std::int32_t(level0.tileSize), 0, offset[0], offset[1],
                  config_.frequencyAlignOnce ? 1 : 0};
    // Align-once: this companion's pass-0 shifts from its store slot.
    const GpuBuffer& alignStore = scratch_.buffer("hdrq_align_store");
    const GpuBuffer& alignA = scratch_.buffer("hdrp_align_a");
    const BufferBinding shifts =
        config_.frequencyAlignOnce
            ? BufferBinding{2u, alignStore.buffer, slot * alignSlotBytes(),
                            VkDeviceSize(level0.tilesX) * level0.tilesY * 8u}
            : bb(2, alignA);
    if (compRaw_ != VK_NULL_HANDLE) {
        WarpRgbaRawPc rp{};
        rp.warp = wp;
        std::int32_t pad[2], size[2];
        align_.prepareParams(compNorm_, rp.blackDelta, pad, size);
        rp.padX = pad[0];
        rp.padY = pad[1];
        rp.rawWidth = size[0];
        rp.rawHeight = size[1];
        if (!run(Shader::HdrqWarpRgbaRaw, {{0u, compRaw_}, ib(1, alignedRgba)}, {shifts}, &rp, sizeof(rp),
                 divUp(geometry_.rgbaWidth, 16), divUp(geometry_.rgbaHeight, 16)))
            return false;
    } else {
        // Mobile variant (hdrq_warp_rgba2, same floats): gathered 2x2 blocks from the padded frame.
        WarpRgbaRawPc rp{};
        rp.warp = wp;
        if (!run(Shader::HdrqWarpRgba2, {ib(0, scratch_.image("hdrp_comp_padded")), ib(1, alignedRgba)},
                 {shifts}, &rp, sizeof(rp), divUp(geometry_.rgbaWidth, 16), divUp(geometry_.rgbaHeight, 16)))
            return false;
    }
    compute_write_barrier(cmd_);
    MismatchPc mp{std::int32_t(tx), std::int32_t(ty), std::int32_t(geometry_.rgbaWidth),
                  std::int32_t(geometry_.rgbaHeight)};
    if (!run(Shader::HdrqMismatch2,
             {ib(0, refRgba), ib(1, alignedRgba), ib(2, scratch_.image("hdrq_rms")), ib(3, mismatch)},
             {}, &mp, sizeof(mp), tx, ty))
        return false;
    // Upstream only barriers here when a profiling mark is set; the mismatch
    // image is consumed by HdrqRegionMean/HdrqMerge after the forward DFT
    // below, whose own barrier orders them. Keep the upstream exact barrier
    // placement: no barrier here.
    TilesPc tp{std::int32_t(tx), std::int32_t(ty)};
    if (!run(Shader::HdrqForwardDft2H, {ib(0, alignedRgba), ib(1, scratch_.image("hdrq_aligned_ft"))}, {},
             &tp, sizeof(tp), tx, ty))
        return false;
    compute_write_barrier(cmd_);
    // Mean mismatch excluding the tile row/column introduced by this pass's shift.
    const std::uint32_t left = hp::FrequencyGeometry::shiftLeft(pass_) ? 1u : 0u;
    const std::uint32_t right = hp::FrequencyGeometry::shiftLeft(pass_) ? 0u : 1u;
    const std::uint32_t top = hp::FrequencyGeometry::shiftTop(pass_) ? 1u : 0u;
    const std::uint32_t bottom = hp::FrequencyGeometry::shiftTop(pass_) ? 0u : 1u;
    RegionPc rp{std::int32_t(left), std::int32_t(top), std::int32_t(tx - left - right),
                std::int32_t(ty - top - bottom)};
    // Mobile variant (hdrq_region_mean2, same float): chunked staging, same sequential sum.
    if (!run(Shader::HdrqRegionMean2, {ib(0, mismatch)}, {bb(1, scratch_.buffer("hdrq_mean"))}, &rp,
             sizeof(rp), 1, 1))
        return false;
    compute_write_barrier(cmd_);
    MismatchNormPc np{std::int32_t(tx), std::int32_t(ty), std::int32_t(frameCount)};
    if (!run(Shader::HdrqMismatchNorm,
             {ib(0, mismatch), ib(1, scratch_.image("hdrq_total_mismatch"))},
             {bb(2, scratch_.buffer("hdrq_mean"))}, &np, sizeof(np), divUp(tx, 16), divUp(ty, 16)))
        return false;
    compute_write_barrier(cmd_);
    // slot is the companion's frame index (upstream passes i as the slot).
    const float companionStrength =
        frameStrengths_ != nullptr ? frameStrengths_[slot] : config_.strength;
    const auto norms = hp::frequencyNorms(companionStrength);
    const std::int32_t mapOffset =
        hqMaps_.use ? std::int32_t(slot) * std::int32_t(hqMaps_.sliceFloats) : -1;
    FreqMergePc fm{std::int32_t(tx),
                   std::int32_t(ty),
                   norms.robustnessNorm,
                   norms.readNoise,
                   norms.maxMotionNorm,
                   mapOffset,
                   std::int32_t(geometry_.padLeft(pass_)) - std::int32_t(geometry_.cropX),
                   std::int32_t(geometry_.padTop(pass_)) - std::int32_t(geometry_.cropY),
                   hqMaps_.mapW,
                   hqMaps_.mapH};
    // Mobile variant (hdrq_merge2.comp, same floats): sampled inputs, shift table as a texture.
    if (!run(Shader::HdrqMerge2,
             {ib(0, scratch_.image("hdrq_ref_ft")), ib(1, scratch_.image("hdrq_aligned_ft")),
              ib(2, scratch_.image("hdrq_final_ft")), ib(3, scratch_.image("hdrq_rms")), ib(4, mismatch),
              ib(5, scratch_.image("hdrq_shift_tex"))},
             {bb(6, *hqMaps_.buffer)}, &fm, sizeof(fm), tx, ty))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

bool FrequencyRecorder::recordPassFinish(std::uint32_t frameCount) {
    const std::uint32_t tx = geometry_.tilesX, ty = geometry_.tilesY;
    const auto& finalFt = scratch_.image("hdrq_final_ft");
    const auto& out = scratch_.image("hdrq_out_rgba");
    TilesPc tp{std::int32_t(tx), std::int32_t(ty)};
    if (!run(Shader::HdrqDeconvolute, {ib(0, finalFt), ib(1, scratch_.image("hdrq_total_mismatch"))}, {},
             &tp, sizeof(tp), tx, ty))
        return false;
    compute_write_barrier(cmd_);
    BackwardPc bp{std::int32_t(tx), std::int32_t(ty), float(frameCount)};
    if (!run(Shader::HdrqBackwardDft, {ib(0, finalFt), ib(1, out)}, {}, &bp, sizeof(bp), tx, ty))
        return false;
    compute_write_barrier(cmd_);
    // No tile-border pass: upstream's reduce_artifacts_tile_border returns
    // early when the black level is unknown (-1), which is exactly the
    // exposure-control-off path this port matches — running it with a
    // synthetic floor would blend every tile border away from upstream.
    // (HdrqBorder stays vendored + loaded for provenance, undispatched.)
    const auto& accum = scratch_.image("hdrp_accum");
    FreqAccumulatePc ap{std::int32_t(accum.width), std::int32_t(accum.height),
                        std::int32_t(geometry_.padLeft(pass_) - geometry_.cropX),
                        std::int32_t(geometry_.padTop(pass_) - geometry_.cropY), pass_ == 0u ? 0 : 1};
    if (!run(Shader::HdrqAccumulate, {ib(0, out), ib(1, accum)}, {}, &ap, sizeof(ap),
             divUp(accum.width, 16), divUp(accum.height, 16)))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

bool Recorder::recordCompanionPadded(VkImageView rawU16, const RawNormalization& frame) {
    return recordPrepare(false, rawU16, frame);
}

bool Recorder::recordReferencePrepare(VkImageView rawU16, const RawNormalization& frame) {
    reference_ = frame;
    return recordPrepare(true, rawU16, frame) && recordPyramid(true);
}

bool Recorder::recordCompanionPrepare(VkImageView rawU16, const RawNormalization& frame) {
    return recordPrepare(false, rawU16, frame) && recordPyramid(false);
}

bool Recorder::recordCompanionAlignLevel(std::uint32_t n) {
    if (n >= geometry_.levels.size()) {
        err_ = "hdrplus recorder: invalid alignment level";
        return false;
    }
    const auto& cur = scratch_.buffer("hdrp_align_a");
    const auto& prev = scratch_.buffer("hdrp_align_b");
    const auto& corrected = scratch_.buffer("hdrp_align_c");
    const auto& cost = scratch_.buffer("hdrp_tile_cost");
    const auto& level = geometry_.levels[n];
    const bool coarsest = n + 1u == geometry_.levels.size();
    // Alignment from the next-coarser level, in its (2x smaller) pixel units.
    const std::int32_t srcX = coarsest ? 1 : std::int32_t(geometry_.levels[n + 1u].tilesX);
    const std::int32_t srcY = coarsest ? 1 : std::int32_t(geometry_.levels[n + 1u].tilesY);
    const std::int32_t downscale = coarsest ? 0 : 2;
    UpsamplePc up{srcX, srcY, std::int32_t(level.tilesX), std::int32_t(level.tilesY),
                  float(double(level.tilesX) / double(srcX)), float(double(level.tilesY) / double(srcY))};
    if (!run(Shader::HdrpUpsampleAlign, {}, {bb(0, cur), bb(1, prev)}, &up, sizeof(up),
             divUp(level.tilesX, 16), divUp(level.tilesY, 16)))
        return false;
    compute_write_barrier(cmd_);
    const auto& refLevel = scratch_.image(levelName(true, n));
    const auto& compLevel = scratch_.image(levelName(false, n));
    TileCostPc tc{std::int32_t(level.width), std::int32_t(level.height), std::int32_t(level.tilesX),
                  std::int32_t(level.tilesY), downscale, std::int32_t(level.tileSize), n != 0u ? 1 : 0};
    // Mobile variants (texture-unit reads, same floats); tile sizes dividing 64 (8, 16, 32).
    const bool tex = level.tileSize <= 32u && 64u % level.tileSize == 0u;
    if (!run(tex ? Shader::HdrpCorrectUpsampling2 : Shader::HdrpCorrectUpsampling, {ib(0, refLevel), ib(1, compLevel)},
             {bb(2, prev), bb(3, corrected)}, &tc, sizeof(tc), level.tilesX, level.tilesY))
        return false;
    compute_write_barrier(cmd_);
    if (!run(tex ? Shader::HdrpTileDiff2 : Shader::HdrpTileDiff, {ib(0, refLevel), ib(1, compLevel)}, {bb(2, corrected), bb(3, cost)},
             &tc, sizeof(tc), level.tilesX, level.tilesY))
        return false;
    compute_write_barrier(cmd_);
    BestTilePc bt{std::int32_t(level.tilesX), std::int32_t(level.tilesY), downscale};
    if (!run(Shader::HdrpBestTile, {}, {bb(0, cost), bb(1, corrected), bb(2, cur)}, &bt, sizeof(bt),
             divUp(level.tilesX, 16), divUp(level.tilesY, 16)))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

bool Recorder::recordCompanionMerge(std::uint32_t frameCount, std::uint32_t frameIndex) {
    const auto& level0 = geometry_.levels.front();
    const auto& aligned = scratch_.image("hdrp_aligned");
    WarpPc wp{std::int32_t(geometry_.width), std::int32_t(geometry_.height), std::int32_t(geometry_.padLeft),
              std::int32_t(geometry_.padTop), std::int32_t(geometry_.paddedWidth),
              std::int32_t(geometry_.paddedHeight), std::int32_t(level0.tilesX), std::int32_t(level0.tilesY),
              std::int32_t(level0.tileSize)};
    if (!run(Shader::HdrpWarp,
             {ib(0, scratch_.image("hdrp_comp_padded")), ib(1, aligned)},
             {bb(2, scratch_.buffer("hdrp_align_a"))}, &wp, sizeof(wp), divUp(geometry_.width, 16),
             divUp(geometry_.height, 16)))
        return false;
    compute_write_barrier(cmd_);
    const auto& compBlur = scratch_.image("hdrp_comp_blur");
    if (!recordBlur(aligned, {0, 0}, compBlur, geometry_.width,
                    geometry_.height, 16, 2, false))
        return false;
    const std::uint32_t cellsX = geometry_.width / 2u, cellsY = geometry_.height / 2u;
    const auto& diff = scratch_.image("hdrp_diff");
    const auto& weight = scratch_.image("hdrp_weight");
    ColorDiffPc cd{std::int32_t(cellsX), std::int32_t(cellsY), 0, 0, 0, 0};
    if (!run(Shader::HdrpColorDiff, {ib(0, scratch_.image("hdrp_ref_blur")), ib(1, compBlur), ib(2, diff)},
             {}, &cd, sizeof(cd), divUp(cellsX, 16), divUp(cellsY, 16)))
        return false;
    compute_write_barrier(cmd_);
    const float companionStrength =
        frameStrengths_ != nullptr ? frameStrengths_[frameIndex] : config_.strength;
    const std::int32_t mapOffset =
        maps_.use ? std::int32_t(frameIndex) * std::int32_t(maps_.sliceFloats) : -1;
    WeightPc wt{std::int32_t(cellsX), std::int32_t(cellsY), hp::robustness(companionStrength),
                mapOffset, 0};
    if (!run(Shader::HdrpMergeWeight, {ib(0, diff), ib(1, weight)},
             {bb(2, scratch_.buffer("hdrp_noise")), bb(3, *maps_.buffer)}, &wt, sizeof(wt),
             divUp(cellsX, 16), divUp(cellsY, 16)))
        return false;
    compute_write_barrier(cmd_);
    AccumulatePc ap{std::int32_t(geometry_.width), std::int32_t(geometry_.height),
                    std::int32_t(geometry_.padLeft), std::int32_t(geometry_.padTop),
                    std::int32_t(cellsX), std::int32_t(cellsY), std::int32_t(frameCount), 1};
    if (!run(Shader::HdrpAccumulate,
             {ib(0, scratch_.image("hdrp_ref_padded")), ib(1, aligned), ib(2, weight),
              ib(3, scratch_.image("hdrp_accum"))},
             {}, &ap, sizeof(ap), divUp(geometry_.width, 16), divUp(geometry_.height, 16)))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

bool Recorder::recordFinalize() {
    FinalizePc fp{};
    for (int i = 0; i < 4; ++i) fp.black[i] = reference_.blackByPhase[i];
    fp.white = reference_.whiteLevel;
    fp.width = std::int32_t(geometry_.width);
    fp.height = std::int32_t(geometry_.height);
    if (!run(Shader::HdrpFinalize,
             {ib(0, scratch_.image("hdrp_accum")), ib(2, scratch_.image("hdrp_cfa"))},
             {}, &fp, sizeof(fp), divUp(geometry_.width, 16), divUp(geometry_.height, 16)))
        return false;
    compute_write_barrier(cmd_);
    return true;
}

// Returns the view holding frame i's raw u16 codes, valid until the next
// call for a different companion; VK_NULL_HANDLE (with err set) on failure.
using FrameViews = std::function<VkImageView(std::uint32_t)>;

// Drive loops mirroring AndroidBurstCoordinator::runHdrPlus /
// runHdrPlusFrequency (same pass/companion/level order; the upstream chunk
// submissions are collapsed into one command buffer — submission
// boundaries only schedule work, they cannot change output bits).
bool run_spatial(HdrPlusContext* ctx, RunDescriptors& desc, VkCommandBuffer& cmd, Scratch& scratch,
                 const hp::Config& config, const hp::Geometry& geometry,
                 const FrameViews& views, const std::vector<RawNormalization>& norms,
                 std::uint32_t ref, VkBuffer hotPixels, std::uint32_t hotPixelPairs,
                 const float* frameStrengths, MapBinding maps, std::string& err) {
    Recorder recorder(ctx, desc, cmd, scratch, config, geometry, frameStrengths, maps, err);
    if (hotPixels != VK_NULL_HANDLE && hotPixelPairs > 0) recorder.setHotPixels(hotPixels, hotPixelPairs);
    const auto frameCount = std::uint32_t(norms.size());
    const VkImageView refView = views(ref);
    if (refView == VK_NULL_HANDLE) return false;
    if (!recorder.recordReference(refView, norms[ref], frameCount)) return false;
    // Upstream zero-fills the final texture and adds every frame — reference
    // included — in frame order; the accumulator starts cleared here so the
    // reference lands at its own loop position with the same association.
    VkMemoryBarrier accumClearBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &accumClearBar, 0, nullptr, 0, nullptr);
    const VkClearColorValue accumZero{};
    const VkImageSubresourceRange accumRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, scratch.image("hdrp_accum").image, VK_IMAGE_LAYOUT_GENERAL, &accumZero,
                         1, &accumRange);
    VkMemoryBarrier accumUseBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &accumUseBar, 0, nullptr, 0, nullptr);
    for (std::uint32_t i = 0; i < frameCount; ++i) {
        if (i == ref) {
            if (!recorder.recordReferenceAccumulate(frameCount)) return false;
            continue;
        }
        const VkImageView view = views(i);
        if (view == VK_NULL_HANDLE) return false;
        if (!recorder.recordCompanionPrepare(view, norms[i])) return false;
        for (std::uint32_t level = recorder.levelCount(); level-- > 0;) {
            if (!recorder.recordCompanionAlignLevel(level)) return false;
        }
        if (!recorder.recordCompanionMerge(frameCount, i)) return false;
    }
    return recorder.recordFinalize();
}

bool run_frequency(HdrPlusContext* ctx, RunDescriptors& desc, VkCommandBuffer& cmd, Scratch& scratch,
                   const hp::Config& config, const hp::FrequencyGeometry& geometry,
                   const FrameViews& views, const std::vector<RawNormalization>& norms,
                   std::uint32_t ref, VkBuffer hotPixels, std::uint32_t hotPixelPairs,
                   const float* frameStrengths, MapBinding fastMaps, MapBinding hqMaps,
                   std::string& err) {
    FrequencyRecorder recorder(ctx, desc, cmd, scratch, config, geometry, frameStrengths, fastMaps,
                               hqMaps, err);
    if (hotPixels != VK_NULL_HANDLE && hotPixelPairs > 0)
        recorder.alignment().setHotPixels(hotPixels, hotPixelPairs);
    const auto frameCount = std::uint32_t(norms.size());
    for (std::uint32_t pass = 0; pass < 4u; ++pass) {
        recorder.beginPass(pass);
        const VkImageView refView = views(ref);
        if (refView == VK_NULL_HANDLE) return false;
        if (!recorder.recordReference(refView, norms[ref])) return false;
        for (std::uint32_t i = 0; i < frameCount; ++i) {
            if (i == ref) continue;
            // Upstream passes the frame index as the align-store slot.
            const VkImageView view = views(i);
            if (view == VK_NULL_HANDLE) return false;
            if (!recorder.recordCompanionAlign(view, norms[i], i)) return false;
            if (!recorder.recordCompanionMerge(frameCount, i)) return false;
        }
        if (!recorder.recordPassFinish(frameCount)) return false;
    }
    return recorder.recordFinalize();
}

}  // namespace hdrplus
}  // namespace rawlens

namespace {
void set_err(char* errmsg, size_t n, const std::string& s) {
    if (errmsg != nullptr && n > 0) {
        std::strncpy(errmsg, s.c_str(), n - 1);
        errmsg[n - 1] = '\0';
    }
}
}  // namespace

extern "C" {

void hdrplus_default_params(HdrPlusParams* p) {
    if (p == nullptr) return;
    p->strength = 13.0f;
    p->tile_size = 32;
    p->search_distance = 64;
    p->high_quality = 1;  // matches HdrPlusSettings default (HQ frequency)
    p->frequency_align_once = 1;
    p->frame_strengths = nullptr;  // uniform strength for every companion
    p->strength_maps = nullptr;  // exact upstream merge-weight path
    p->write_output = nullptr;
    p->write_output_user = nullptr;
}

int hdrplus_merge(HdrPlusContext* ctx, const uint16_t* const* frames, const float* black_by_phase,
                  const float* white, int frame_count, int width, int height, int ref_index,
                  const int32_t* hot_pixels, int hot_pixel_count, const HdrPlusParams* params, float* out,
                  char* errmsg, size_t errmsg_len) {
    using namespace rawlens::hdrplus;
    std::string err;
    auto fail = [&](const std::string& m) -> int {
        set_err(errmsg, errmsg_len, m);
        return -1;
    };
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE) return fail("hdrplus: null context");
    if (ctx->loaded_shaders != kShaderCount) return fail("hdrplus: shaders not loaded");
    if (frames == nullptr || black_by_phase == nullptr || white == nullptr || params == nullptr ||
        (out == nullptr && params->write_output == nullptr))
        return fail("hdrplus: null merge argument");
    if (frame_count < 2 || frame_count > 64) return fail("hdrplus: need 2..64 frames");
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1))
        return fail("hdrplus: dimensions must be nonzero/even");
    if (ref_index < 0 || ref_index >= frame_count) return fail("hdrplus: ref_index out of range");
    for (int i = 0; i < frame_count; ++i) {
        if (frames[i] == nullptr) return fail("hdrplus: null frame pointer");
    }

    hp::Config config;
    config.strength = params->strength;
    config.tileSize = params->tile_size;
    config.searchDistance = params->search_distance;
    config.frequencyAlignOnce = params->frequency_align_once != 0;
    if (!hp::valid(config)) return fail("hdrplus: invalid config (strength 1..22, tile 16/32, search 32/64/128)");
    if (params->frame_strengths != nullptr) {
        for (int i = 0; i < frame_count; ++i) {
            const float s = params->frame_strengths[i];
            if (!(s >= 1.0f && s <= 22.0f))
                return fail("hdrplus: frame_strengths must hold frame_count finite 1..22 values");
        }
    }

    const std::uint32_t W = static_cast<std::uint32_t>(width), H = static_cast<std::uint32_t>(height);
    const std::uint32_t N = static_cast<std::uint32_t>(frame_count);
    const bool frequency = params->high_quality != 0;
    int mapW = 0, mapH = 0;
    hdrplus_strength_map_cells(width, height, &mapW, &mapH);
    const size_t mapFloats = static_cast<size_t>(mapW) * static_cast<size_t>(mapH);
    if (params->strength_maps != nullptr) {
        for (size_t k = 0; k < static_cast<size_t>(N) * mapFloats; ++k) {
            const float s = params->strength_maps[k];
            if (!(s >= 1.0f && s <= 22.0f))
                return fail("hdrplus: strength_maps must hold N*mw*mh finite 1..22 values");
        }
    }

    hp::Geometry spatial;
    hp::FrequencyGeometry freq;
    try {
        if (frequency) {
            freq = hp::makeFrequencyGeometry(W, H, config);
        } else {
            spatial = hp::makeGeometry(W, H, config);
        }
    } catch (const std::exception& e) {
        return fail(std::string("hdrplus geometry: ") + e.what());
    }

    // Inputs stream through two device slots instead of N resident frames:
    // the reference lives in its own slot for the whole run, and companions
    // share one slot refilled from the host frames right before use (the
    // command buffer is split per companion; submission boundaries only
    // schedule work, so output bits are unchanged). At 50 MP x8 this drops
    // ~600 MB of the GPU peak (logcat 2026-11-12 lmkd system-wide kill).
    // Inputs keep their own arena so the merge's UNDEFINED -> GENERAL
    // transitions cannot discard the completed reference upload.
    arena_reset_peak();
    RunArena inputArena(ctx->device, ctx->physical);
    const VkDeviceSize frameBytes = VkDeviceSize(W) * H * 2u;
    const std::uint32_t refIdx = static_cast<std::uint32_t>(ref_index);
    GpuImage* refSlot = inputArena.image(VK_FORMAT_R16_UINT, W, H, err);
    if (refSlot == nullptr) return fail(err);
    GpuImage* compSlot = inputArena.image(VK_FORMAT_R16_UINT, W, H, err);
    if (compSlot == nullptr) return fail(err);
    // Double-buffered companion streaming (RawLens mobile host): the next companion
    // uploads into the other slot while the GPU still runs the previous one's work,
    // instead of a CPU copy + full GPU drain per companion (28x per HQ merge).
    // Submission boundaries only schedule work, so the output bits are unchanged.
    // Up to 64 MB frames (32 MP); larger frames keep one slot for memory.
    const bool doubleBuffer = frameBytes <= (VkDeviceSize(64) << 20);
    GpuImage* compSlot2 = doubleBuffer ? inputArena.image(VK_FORMAT_R16_UINT, W, H, err) : compSlot;
    if (compSlot2 == nullptr) return fail(err);
    {
        const std::vector<GpuImage*> refOnly{refSlot};
        const uint16_t* refFrame[] = {frames[refIdx]};
        if (!upload_frames(ctx, inputArena, refOnly, refFrame, frameBytes, err)) return fail(err);
    }

    // Host-visible frame staging, also the merged-output download (below): its own arena so the
    // scratch and input slots can be freed before the output is handed to [params->write_output].
    RunArena ioArena(ctx->device, ctx->physical);
    RunArena arena(ctx->device, ctx->physical);
    RunDescriptors desc(ctx->device);
    if (!desc.init(err)) return fail(err);
    Scratch scratch(arena, err);
    if (frequency) {
        if (!scratch.buildFrequency(freq, W, H, N)) return fail(err);
    } else {
        if (!scratch.buildSpatial(spatial)) return fail(err);
    }

    // Hot pixels: flat ivec2 list in a device-local buffer (upstream caps at 2^20 pairs).
    GpuBuffer* hotBuf = nullptr;
    GpuBuffer* hotStage = nullptr;
    std::uint32_t hotPairs = 0;
    if (hot_pixels != nullptr && hot_pixel_count > 0) {
        hotPairs = std::min<std::uint32_t>(static_cast<std::uint32_t>(hot_pixel_count),
                                           1u << 20);
        hotStage = arena.staging(VkDeviceSize(hotPairs) * 2u * sizeof(std::int32_t), err);
        if (hotStage == nullptr) return fail(err);
        std::memcpy(hotStage->mapped, hot_pixels, static_cast<size_t>(hotPairs) * 2u * sizeof(std::int32_t));
        hotBuf = arena.buffer(VkDeviceSize(hotPairs) * 2u * sizeof(std::int32_t), err);
        if (hotBuf == nullptr) return fail(err);
    }
    // Strength maps: N concatenated mw*mh robustness maps in one
    // device-local buffer (always allocated + bound; zeroed when absent
    // — the shader only reads with mapOffset >= 0). Strengths convert
    // once here through the same robustness() the push path uses.
    const VkDeviceSize mapsBytes = VkDeviceSize(N) * mapFloats * sizeof(float);
    GpuBuffer* mapsStage = arena.staging(mapsBytes, err);
    if (mapsStage == nullptr) return fail(err);
    GpuBuffer* mapsBuf = arena.buffer(mapsBytes, err);
    if (mapsBuf == nullptr) return fail(err);
    float* mapsDst = static_cast<float*>(mapsStage->mapped);
    if (params->strength_maps != nullptr) {
        for (size_t k = 0; k < static_cast<size_t>(N) * mapFloats; ++k)
            mapsDst[k] = hp::robustness(params->strength_maps[k]);
    } else {
        std::memset(mapsDst, 0, static_cast<size_t>(mapsBytes));
    }
    // HQ twin: interleaved robustnessNorm/readNoise/maxMotionNorm triples
    // converted once through the same frequencyNorms() the push path uses.
    const VkDeviceSize hqMapsBytes = VkDeviceSize(N) * mapFloats * 3u * sizeof(float);
    GpuBuffer* hqMapsStage = arena.staging(hqMapsBytes, err);
    if (hqMapsStage == nullptr) return fail(err);
    GpuBuffer* hqMapsBuf = arena.buffer(hqMapsBytes, err);
    if (hqMapsBuf == nullptr) return fail(err);
    float* hqDst = static_cast<float*>(hqMapsStage->mapped);
    if (params->strength_maps != nullptr) {
        for (size_t k = 0; k < static_cast<size_t>(N) * mapFloats; ++k) {
            const auto triple = hp::frequencyNorms(params->strength_maps[k]);
            hqDst[3u * k] = triple.robustnessNorm;
            hqDst[3u * k + 1u] = triple.readNoise;
            hqDst[3u * k + 2u] = triple.maxMotionNorm;
        }
    } else {
        std::memset(hqDst, 0, static_cast<size_t>(hqMapsBytes));
    }
    // The merged float plane (4 B/px) downloads into the two companion staging buffers (2 B/px each, idle
    // after the last companion upload): top half rows into one, bottom half into the other. A separate
    // download buffer was 4 B/px more at the GPU peak. Single-slot runs add a second half for it.
    GpuBuffer* frameStage = ioArena.staging(frameBytes, err);
    if (frameStage == nullptr) return fail(err);
    GpuBuffer* frameStage2 = doubleBuffer ? ioArena.staging(frameBytes, err) : frameStage;
    if (frameStage2 == nullptr) return fail(err);
    GpuBuffer* downloadLow = doubleBuffer ? frameStage2 : ioArena.staging(frameBytes, err);
    if (downloadLow == nullptr) return fail(err);
    GpuBuffer* const downloadHalves[2] = {frameStage, downloadLow};
    const std::uint32_t halfRows = H / 2u;  // H is even

    VkCommandBuffer cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = ctx->pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 2;
    if (vkAllocateCommandBuffers(ctx->device, &cai, cmds) != VK_SUCCESS)
        return fail("hdrplus: command buffer allocation failed");
    VkCommandBuffer cmd = cmds[0];  // the active one; recorders hold a reference

    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2;
    if (vkCreateQueryPool(ctx->device, &qci, nullptr, &queryPool) != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, ctx->pool, 2, cmds);
        return fail("hdrplus: query pool creation failed");
    }
    // Per-dispatch profile (dev only): one timestamp per record() call.
    bool profile = std::getenv("HDRPLUS_PROFILE") != nullptr;
#ifdef __ANDROID__
    {
        char v[PROP_VALUE_MAX] = {0};
        if (__system_property_get("debug.rawlens.hdrp_prof", v) > 0 && v[0] == '1') profile = true;
    }
#endif
    ctx->prof_shaders.clear();
    ctx->prof_pool = VK_NULL_HANDLE;
    ctx->prof_cap = 0;
    if (profile) {
        VkQueryPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        pci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        pci.queryCount = 8192;
        if (vkCreateQueryPool(ctx->device, &pci, nullptr, &ctx->prof_pool) == VK_SUCCESS)
            ctx->prof_cap = pci.queryCount;
        else
            ctx->prof_pool = VK_NULL_HANDLE;
    }
    VkFence fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool pending[2] = {false, false};
    std::uint32_t cur = 0;  // active command buffer index
    VkFence fence = VK_NULL_HANDLE;  // the final submission's
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fci, nullptr, &fences[0]) != VK_SUCCESS ||
        vkCreateFence(ctx->device, &fci, nullptr, &fences[1]) != VK_SUCCESS) {
        if (fences[0]) vkDestroyFence(ctx->device, fences[0], nullptr);
        vkDestroyQueryPool(ctx->device, queryPool, nullptr);
        if (ctx->prof_pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx->device, ctx->prof_pool, nullptr);
            ctx->prof_pool = VK_NULL_HANDLE;
            ctx->prof_shaders.clear();
        }
        vkFreeCommandBuffers(ctx->device, ctx->pool, 2, cmds);
        return fail("hdrplus: fence creation failed");
    }

    struct DumpStage {
        std::string path;
        GpuBuffer* stage;
        VkDeviceSize bytes;
    };
    std::vector<DumpStage> dumpStages;
    bool ok = false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS) {
        vkCmdResetQueryPool(cmd, queryPool, 0, 2);
        arena.transition_all_to_general(cmd);
        if (hotBuf != nullptr && hotStage != nullptr) {
            VkBufferCopy hotCopy{0, 0, VkDeviceSize(hotPairs) * 2u * sizeof(std::int32_t)};
            vkCmdCopyBuffer(cmd, hotStage->buffer, hotBuf->buffer, 1, &hotCopy);
        }
        VkBufferCopy mapsCopy{0, 0, mapsBytes};
        vkCmdCopyBuffer(cmd, mapsStage->buffer, mapsBuf->buffer, 1, &mapsCopy);
        VkBufferCopy hqMapsCopy{0, 0, hqMapsBytes};
        vkCmdCopyBuffer(cmd, hqMapsStage->buffer, hqMapsBuf->buffer, 1, &hqMapsCopy);
        // Barrier: transfer writes visible to compute.
        VkMemoryBarrier upBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &upBar, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
        if (ctx->prof_pool != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd, ctx->prof_pool, 0, ctx->prof_cap);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->prof_pool, 0);
        }

        std::vector<RawNormalization> norms;
        for (std::uint32_t i = 0; i < N; ++i) {
            RawNormalization rn{};
            for (int k = 0; k < 4; ++k) rn.blackByPhase[k] = black_by_phase[i * 4 + k];
            rn.whiteLevel = white[i];
            norms.push_back(rn);
        }
        const std::uint32_t ref = refIdx;
        // Companion loader: flush the recorded work, wait for it (the slot
        // may still be read by it), refill the slot and keep recording.
        std::uint32_t loaded[2] = {UINT32_MAX, UINT32_MAX};  // companion held by each slot
        std::uint32_t loads = 0;
        bool cmdOpen = true;
        GpuImage* slots[2] = {compSlot, compSlot2};
        GpuBuffer* stages[2] = {frameStage, frameStage2};
        const FrameViews views = [&](std::uint32_t i) -> VkImageView {
            if (i == ref) return refSlot->view;
            const std::uint32_t last = (loads + 1u) & 1u;  // slot of the latest load
            if (loads > 0 && loaded[last] == i) return slots[last]->view;
            const std::uint32_t slot = doubleBuffer ? (loads & 1u) : 0u;
            if (loads > 0) {
                // Flush the recorded work (it may read the other slot) without waiting for it.
                if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
                    err = "hdrplus: vkEndCommandBuffer (stream) failed";
                    return VK_NULL_HANDLE;
                }
                cmdOpen = false;
                VkSubmitInfo ssi{};
                ssi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                ssi.commandBufferCount = 1;
                ssi.pCommandBuffers = &cmd;
                if (vkResetFences(ctx->device, 1, &fences[cur]) != VK_SUCCESS ||
                    vkQueueSubmit(ctx->queue, 1, &ssi, fences[cur]) != VK_SUCCESS) {
                    err = "hdrplus: vkQueueSubmit (stream) failed";
                    return VK_NULL_HANDLE;
                }
                pending[cur] = true;
                // Single slot: this submission reads the slot we refill, wait for it.
                // Double: the other command buffer held the work on this slot and
                // staging buffer (two loads ago); wait for that one only.
                const std::uint32_t next = doubleBuffer ? cur ^ 1u : cur;
                if (pending[next]) {
                    if (vkWaitForFences(ctx->device, 1, &fences[next], VK_TRUE, 60'000'000'000ull) !=
                        VK_SUCCESS) {
                        vkDeviceWaitIdle(ctx->device);
                        err = "hdrplus: GPU wait (stream) failed";
                        return VK_NULL_HANDLE;
                    }
                    pending[next] = false;
                }
                cur = next;
                cmd = cmds[cur];
                if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS ||
                    vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
                    err = "hdrplus: vkBeginCommandBuffer (stream) failed";
                    return VK_NULL_HANDLE;
                }
                cmdOpen = true;
            }
            std::memcpy(stages[slot]->mapped, frames[i], static_cast<size_t>(frameBytes));
            VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &pre, 0, nullptr, 0, nullptr);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {W, H, 1};
            vkCmdCopyBufferToImage(cmd, stages[slot]->buffer, slots[slot]->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                   &region);
            VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                 VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &post, 0, nullptr, 0, nullptr);
            loaded[slot] = i;
            loads++;
            return slots[slot]->view;
        };
        VkBuffer hotHandle = hotBuf != nullptr ? hotBuf->buffer : VK_NULL_HANDLE;
        // Buffers stay bound everywhere so descriptors never dangle;
        // use=false records mapOffset -1 (upstream path per dispatch).
        const bool haveMaps = params->strength_maps != nullptr;
        const MapBinding fastMaps{mapsBuf, static_cast<std::uint32_t>(mapFloats), haveMaps,
                                  mapW, mapH};
        const MapBinding hqMaps{hqMapsBuf, static_cast<std::uint32_t>(mapFloats) * 3u, haveMaps,
                                mapW, mapH};
        if (frequency) {
            ok = run_frequency(ctx, desc, cmd, scratch, config, freq, views, norms, ref, hotHandle,
                               hotPairs, params->frame_strengths, fastMaps, hqMaps, err);
        } else {
            // Spatial geometry lives in `spatial`; run_spatial takes it by value.
            ok = run_spatial(ctx, desc, cmd, scratch, config, spatial, views, norms, ref, hotHandle,
                             hotPairs, params->frame_strengths, fastMaps, err);
        }
        if (ok && std::getenv("HDRPLUS_DUMP_DIR") != nullptr) {
            // Diagnostic readback (dev only): alignment vectors, warped
            // companion, and merge weights, for parity debugging.
            struct DumpItem {
                const char* name;
                bool isImage;
            };
            const DumpItem items[] = {{"hdrp_align_a", false},
                                      {"hdrp_aligned", true},
                                      {"hdrp_weight", true},
                                      {"hdrp_tile_cost", false},
                                      {"hdrp_ref_l0", true},
                                      {"hdrp_comp_l0", true},
                                      {"hdrp_ref_padded", true},
                                      {"hdrp_comp_padded", true}};
            for (const auto& item : items) {
                if (item.isImage && !scratch.hasImage(item.name)) continue;
                if (!item.isImage && !scratch.hasBuffer(item.name)) continue;
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/%s.bin", std::getenv("HDRPLUS_DUMP_DIR"),
                              item.name);
                VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &bar, 0, nullptr, 0,
                                     nullptr);
                if (item.isImage) {
                    const GpuImage& img = scratch.image(item.name);
                    GpuBuffer* stage =
                        arena.staging(VkDeviceSize(img.width) * img.height * sizeof(float), err);
                    if (stage == nullptr) {
                        ok = false;
                        break;
                    }
                    VkBufferImageCopy region{};
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    region.imageExtent = {img.width, img.height, 1};
                    vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, stage->buffer,
                                           1, &region);
                    dumpStages.push_back(
                        {std::string(path), stage, VkDeviceSize(img.width) * img.height * 4u});
                } else {
                    const GpuBuffer& buf = scratch.buffer(item.name);
                    GpuBuffer* stage = arena.staging(buf.bytes, err);
                    if (stage == nullptr) {
                        ok = false;
                        break;
                    }
                    VkBufferCopy region{0, 0, buf.bytes};
                    vkCmdCopyBuffer(cmd, buf.buffer, stage->buffer, 1, &region);
                    dumpStages.push_back({std::string(path), stage, buf.bytes});
                }
            }
            VkMemoryBarrier backBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &backBar, 0, nullptr,
                                 0, nullptr);
        }
        if (ok) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
            // Download: merged CFA (hdrp_cfa, normalized float) into the two staging halves. The barrier also
            // orders these writes after the companion uploads' transfer reads of the same buffers.
            VkMemoryBarrier downBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &downBar, 0, nullptr, 0,
                                 nullptr);
            const GpuImage& cfa = scratch.image("hdrp_cfa");
            for (std::uint32_t half = 0; half < 2u; ++half) {
                VkBufferImageCopy region{};
                region.bufferOffset = 0;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageOffset = {0, std::int32_t(half * halfRows), 0};
                region.imageExtent = {W, halfRows, 1};
                vkCmdCopyImageToBuffer(cmd, cfa.image, VK_IMAGE_LAYOUT_GENERAL,
                                       downloadHalves[half]->buffer, 1, &region);
            }
        }
        ok = ok && cmdOpen && vkEndCommandBuffer(cmd) == VK_SUCCESS;
    } else {
        err = "hdrplus: vkBeginCommandBuffer failed";
    }

    if (ok) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        fence = fences[cur];
        ok = vkResetFences(ctx->device, 1, &fence) == VK_SUCCESS &&
             vkQueueSubmit(ctx->queue, 1, &si, fence) == VK_SUCCESS;
        if (ok) pending[cur] = true;
        if (!ok) err = "hdrplus: vkQueueSubmit failed";
    }
    if (ok) {
        // Every streamed submission must be done before results and teardown.
        for (int k = 0; k < 2 && ok; ++k) {
            if (!pending[k]) continue;
            ok = vkWaitForFences(ctx->device, 1, &fences[k], VK_TRUE, 60'000'000'000ull) == VK_SUCCESS;
            if (ok) pending[k] = false;
        }
        if (!ok) {
            err = "hdrplus: GPU wait failed";
            // Timeout leaves work pending; do not free its descriptors,
            // command buffer, or arena while the GPU can still use them.
            vkDeviceWaitIdle(ctx->device);
        }
    }
    if (ok) {
        std::uint64_t stamps[2] = {0, 0};
        if (vkGetQueryPoolResults(ctx->device, queryPool, 0, 2, sizeof(stamps), stamps,
                                  sizeof(std::uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            ctx->last_gpu_ms =
                (stamps[1] - stamps[0]) * ctx->timestamp_period_ns / 1'000'000.0;
        }
        if (ctx->prof_pool != VK_NULL_HANDLE && !ctx->prof_shaders.empty()) {
            const std::uint32_t n = static_cast<std::uint32_t>(ctx->prof_shaders.size()) + 1;
            std::vector<std::uint64_t> ts(n, 0);
            if (vkGetQueryPoolResults(ctx->device, ctx->prof_pool, 0, n, n * sizeof(std::uint64_t),
                                      ts.data(), sizeof(std::uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) ==
                VK_SUCCESS) {
                std::map<std::uint32_t, std::pair<double, std::uint32_t>> per;
                for (std::uint32_t i = 1; i < n; ++i) {
                    auto& e = per[ctx->prof_shaders[i - 1]];
                    const double ms = (ts[i] - ts[i - 1]) * ctx->timestamp_period_ns / 1e6;
                    e.first += ms;
                    if (ms > 20.0)
                        HP_LOGI("hdrplus prof #%u %s %.1fms", i - 1,
                                shader_asset_name(static_cast<Shader>(ctx->prof_shaders[i - 1])), ms);
                    e.second++;
                }
                for (const auto& kv : per)
                    HP_LOGI("hdrplus prof %-22s %8.1fms x%u",
                            shader_asset_name(static_cast<Shader>(kv.first)), kv.second.first,
                            kv.second.second);
            }
        }
        const size_t halfFloats = static_cast<size_t>(W) * halfRows;
        if (out != nullptr) {
            std::memcpy(out, downloadHalves[0]->mapped, halfFloats * sizeof(float));
            std::memcpy(out + halfFloats, downloadHalves[1]->mapped, halfFloats * sizeof(float));
        }
        for (const auto& d : dumpStages) {
            FILE* f = std::fopen(d.path.c_str(), "wb");
            if (f != nullptr) {
                std::fwrite(d.stage->mapped, 1, static_cast<size_t>(d.bytes), f);
                std::fclose(f);
            }
        }
    }
    if (pending[0] || pending[1]) vkDeviceWaitIdle(ctx->device);
    vkDestroyFence(ctx->device, fences[0], nullptr);
    vkDestroyFence(ctx->device, fences[1], nullptr);
    vkDestroyQueryPool(ctx->device, queryPool, nullptr);
    vkFreeCommandBuffers(ctx->device, ctx->pool, 2, cmds);
    if (!ok) return fail(err.empty() ? "hdrplus: merge failed" : err);
    if (out == nullptr) {
        // Sink: free the scratch and input slots first, so only the staged result (4 B/px) is alive
        // while the caller allocates its output.
        desc.reset();
        arena.reset();
        inputArena.reset();
        const size_t halfFloats = static_cast<size_t>(W) * halfRows;
        for (std::uint32_t half = 0; half < 2u; ++half) {
            if (params->write_output(params->write_output_user,
                                     static_cast<const float*>(downloadHalves[half]->mapped),
                                     half * halfFloats, halfFloats) != 0)
                return fail("hdrplus: output sink failed");
        }
    }
    HP_LOGI("hdrplus merge %s %ux%u N=%u ref=%d gpu=%.1fms arena peak %.0f MB (%.1f B/px)",
            frequency ? "frequency" : "spatial", W, H, N, ref_index, ctx->last_gpu_ms,
            double(arena_peak_bytes()) / 1048576.0, double(arena_peak_bytes()) / (double(W) * H));
    return 0;
}

}  // extern "C"
