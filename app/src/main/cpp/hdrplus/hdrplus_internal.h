// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// hdrplus host internals: context, per-shader descriptor layouts, run-scoped image/buffer allocation, and the
// record() helper.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

#include "RawMergeHdrPlusGpu.h"

// Forward declaration; completed after the namespace (host .cpps see the
// full definition through this header).
struct HdrPlusContext;

namespace rawlens {
namespace hdrplus {

namespace hp = ::rawr::raw_merge_hdrplus_gpu;

// Programs under assets spirv/hdrplus/ (hdrplus_host.cpp holds names and bindings in this order).
enum class Shader : std::uint32_t {
    Load = 0,
    Hot,
    Level0,
    Down,
    Align,
    AlignEv,
    Warp,
    WarpDiff,
    Mismatch,
    Mean,
    Ref,
    Merge,
    MergeEv,
    Finish,
    BlurRef,
    BlurWeight,
    Accum,
    Output,
    Rms,
    Moved,
    Wiener,
    Inverse,
    OutputDelta,
    Soft,
    SoftRef,
    Fine,
    OutputFuse,
    AlignQuick,
    AlignFinest,
    Level0Raw,
    Join,
    JoinRaw,
    JoinChange,
    JoinChangeRaw,
    Count
};

constexpr std::uint32_t kShaderCount = static_cast<std::uint32_t>(Shader::Count);

// Asset file stem under spirv/hdrplus/ (".spv" appended at load). halfLevels: the r16f pyramid build. fullPrecision: no 16-bit arithmetic.
const char* shader_asset_name(Shader s, bool halfLevels = false, bool subgroups = false, bool fullPrecision = false);

// Descriptor bindings declared by each shader.
struct BindingInfo {
    std::uint32_t binding;
    VkDescriptorType type;  // STORAGE_IMAGE, STORAGE_BUFFER or COMBINED_IMAGE_SAMPLER (nearest/clamp)
    bool linear = false;    // filter
};
struct ProgramLayout {
    const BindingInfo* bindings;
    std::uint32_t binding_count;
};
const ProgramLayout& shader_layout(Shader s);

struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint32_t width = 0, height = 0;
    VkDeviceSize allocBytes = 0;  // driver allocation size (memory accounting)
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize bytes = 0;
    void* mapped = nullptr;  // set for host-visible staging only
    VkDeviceSize allocBytes = 0;  // driver allocation size (memory accounting)
};

// Live / peak bytes of every RunArena allocation (all merges; reset the peak per merge).
void arena_note_alloc(VkDeviceSize bytes) noexcept;
void arena_note_free(VkDeviceSize bytes) noexcept;
void arena_reset_peak() noexcept;
VkDeviceSize arena_peak_bytes() noexcept;

struct Program {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const ProgramLayout* bindings = nullptr;  // descriptor type per binding (snapshot)
};

struct ImageBinding {
    std::uint32_t binding;
    VkImageView view;
};

struct BufferBinding {
    std::uint32_t binding;
    VkBuffer buffer;
    VkDeviceSize offset = 0;
    VkDeviceSize range = VK_WHOLE_SIZE;
};

// Run-scoped resources: every image/buffer created for one merge, freed
// together at the end.
class RunArena {
   public:
    RunArena(VkDevice device, VkPhysicalDevice physical) : device_(device), physical_(physical) {
        // image()/buffer()/staging() hand out pointers into these vectors, so they must never reallocate:
        // <= 16 pyramid levels (2 images each) and ~10 fixed images, ~16 buffers.
        images_.reserve(64);
        buffers_.reserve(32);
    }
    ~RunArena() { reset(); }
    RunArena(const RunArena&) = delete;
    RunArena& operator=(const RunArena&) = delete;

    // Storage image in GENERAL layout (transition recorded by caller via
    // transition_all_to_general), usable as STORAGE + transfer src/dst.
    // layers > 0: an array image of that many.
    GpuImage* image(VkFormat format, std::uint32_t w, std::uint32_t h, std::string& err, std::uint32_t layers = 0);
    // Device-local storage buffer (transfer src/dst capable).
    GpuBuffer* buffer(VkDeviceSize bytes, std::string& err);
    // Host-visible storage buffer, persistently mapped (CPU-cached memory when the device has it).
    GpuBuffer* staging(VkDeviceSize bytes, std::string& err);

    void transition_all_to_general(VkCommandBuffer cmd);
    void reset() noexcept;

   private:
    VkDevice device_;
    VkPhysicalDevice physical_;
    std::vector<GpuImage> images_;
    std::vector<GpuBuffer> buffers_;
};

// Descriptor helper: one immutable set per dispatch from a run-scoped pool.
class RunDescriptors {
   public:
    RunDescriptors(VkDevice device) : device_(device) {}
    ~RunDescriptors() { reset(); }
    RunDescriptors(const RunDescriptors&) = delete;
    RunDescriptors& operator=(const RunDescriptors&) = delete;

    bool init(std::string& err);
    // Allocates + writes a set for `bindings` against `program.dsl`.
    VkDescriptorSet snapshot(const Program& program, const ImageBinding* images, std::uint32_t image_count,
                             const BufferBinding* buffers, std::uint32_t buffer_count, std::string& err);
    void reset() noexcept;

   private:
    VkDevice device_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
};

// Bind pipeline, push constants (at most 128 bytes), descriptors, dispatch.
bool record(HdrPlusContext* ctx, RunDescriptors& desc, VkCommandBuffer cmd, Shader shader,
            const ImageBinding* images, std::uint32_t image_count, const BufferBinding* buffers,
            std::uint32_t buffer_count, const void* push, std::uint32_t push_bytes, std::uint32_t gx,
            std::uint32_t gy, std::string& err);

// SHADER_WRITE -> SHADER_READ|WRITE.
void compute_write_barrier(VkCommandBuffer cmd);

}  // namespace hdrplus
}  // namespace rawlens

// Completes the hdrplus_host.h forward declaration at global scope (the C
// API names ::HdrPlusContext; in-namespace code refers to it unqualified).
struct HdrPlusContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    double timestamp_period_ns = 0.0;
    rawlens::hdrplus::Program programs[rawlens::hdrplus::kShaderCount];
    std::uint32_t loaded_shaders = 0;
    bool subgroups = false;    // subgroup sums, 16 lanes or more
    bool full_precision = false;  // builds without 16-bit arithmetic (Qualcomm)
    bool half_levels = false;  // r16f storage images available (pyramid levels at 2 B instead of 4)
    VkDeviceSize storage_range = 0;  // maxStorageBufferRange
    double last_gpu_ms = 0.0;
    // Opt-in per-dispatch profile (HDRPLUS_PROFILE / debug.rawlens.hdrp_prof):
    // record() writes a timestamp after each dispatch while prof_pool is set.
    VkQueryPool prof_pool = VK_NULL_HANDLE;
    std::uint32_t prof_cap = 0;
    std::vector<std::uint32_t> prof_shaders;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;  // nearest, clamp to edge, unnormalized off
    std::string pipeline_cache_path;  // empty = in-memory cache only
};

// Lazily creates ctx->pipeline_cache, warming it from
// pipeline_cache_path when set. The result (possibly null on failure;
// null means "no cache") is the cache argument for pipeline creation.
VkPipelineCache hdrplus_pipeline_cache(HdrPlusContext* ctx);
// Persists ctx->pipeline_cache to pipeline_cache_path when a path is set.
// No-op otherwise; never fatal.
void hdrplus_save_pipeline_cache(HdrPlusContext* ctx);
