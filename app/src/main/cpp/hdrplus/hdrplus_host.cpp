// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// hdrplus host: Vulkan context, SPIR-V load, run arena, descriptors, record.
#include "hdrplus_internal.h"

#include "hdrplus_platform.h"
#include "../common/vulkan_pipeline_cache.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <utility>

namespace rawlens {
namespace hdrplus {
namespace {

constexpr VkDescriptorType kImg = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr VkDescriptorType kBuf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr VkDescriptorType kTex = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

const BindingInfo kLoad[] = {{0, kBuf}, {1, kImg}};
const BindingInfo kJoin[] = {{0, kTex}, {1, kImg}, {2, kBuf}, {3, kTex}, {4, kBuf}, {5, kBuf}};
const BindingInfo kJoinRaw[] = {{0, kBuf}, {1, kImg}, {2, kBuf}, {3, kTex}, {4, kBuf}, {5, kBuf}};
const BindingInfo kJoinChange[] = {{0, kTex}, {1, kImg}, {2, kBuf}, {3, kTex}, {4, kImg}, {5, kImg}};
const BindingInfo kJoinChangeRaw[] = {{0, kBuf}, {1, kImg}, {2, kBuf}, {3, kTex}, {4, kImg}, {5, kImg}};
const BindingInfo kLevel[] = {{0, kTex}, {1, kImg}};
const BindingInfo kAlign[] = {{0, kTex}, {1, kTex}, {2, kBuf}, {3, kBuf}};
const BindingInfo kWarp[] = {{0, kTex}, {1, kImg}, {2, kBuf}};
const BindingInfo kWarpDiff[] = {{0, kTex}, {1, kImg}, {2, kBuf}, {3, kTex}, {4, kBuf}};
const BindingInfo kMismatch[] = {{0, kBuf}, {1, kBuf}, {2, kBuf}};
const BindingInfo kRms[] = {{0, kTex}, {1, kBuf}, {2, kBuf}};
const BindingInfo kInverse[] = {{0, kImg}, {1, kTex}, {2, kBuf}, {3, kBuf}, {4, kTex}};
const BindingInfo kOutputDelta[] = {{0, kTex}, {1, kBuf}, {2, kTex}};
const BindingInfo kMoved[] = {{0, kBuf}, {1, kBuf}, {2, kBuf}, {3, kBuf}, {4, kBuf}};
const BindingInfo kMean[] = {{0, kBuf}, {1, kBuf}};
const BindingInfo kRef[] = {{0, kTex}, {1, kImg}, {2, kBuf}, {3, kBuf}};
const BindingInfo kMerge[] = {{0, kTex}, {1, kTex}, {2, kImg}, {3, kBuf}, {4, kBuf},
                              {5, kBuf}, {6, kBuf}, {7, kBuf}};
const BindingInfo kWiener[] = {{0, kTex}, {1, kTex}, {2, kImg}, {3, kBuf}, {4, kBuf},
                               {5, kBuf}, {6, kBuf}, {7, kBuf}, {8, kTex}};
const BindingInfo kFinish[] = {{0, kImg}, {1, kTex}, {2, kImg}, {3, kBuf}};
const BindingInfo kBlurRef[] = {{0, kTex}, {1, kImg}, {2, kBuf}};
const BindingInfo kBlurWeight[] = {{0, kTex}, {1, kTex}, {2, kImg}, {3, kBuf}, {4, kBuf}};
const BindingInfo kAccum[] = {{0, kTex}, {1, kTex}, {2, kTex}, {3, kImg}};
const BindingInfo kOutput[] = {{0, kImg}, {1, kBuf}};
const BindingInfo kSoft[] = {{0, kTex}, {1, kImg}, {2, kTex}, {3, kImg}, {4, kImg}, {5, kTex}};
const BindingInfo kFine[] = {{0, kTex}, {1, kTex, true}, {2, kTex, true}, {3, kImg}};
const BindingInfo kOutputFuse[] = {{0, kTex}, {1, kBuf}, {2, kTex, true}, {3, kTex}, {4, kTex, true}};

#define LAYOUT(name) \
    { k##name, static_cast<std::uint32_t>(sizeof(k##name) / sizeof(k##name[0])) }

const char* kAssetNames[kShaderCount] = {
    "hp_load",     "hp_hot",   "hp_level0", "hp_down",     "hp_align",       "hp_align_ev",
    "hp_warp",     "hp_warp_diff", "hp_mismatch", "hp_mean", "hp_ref",       "hp_merge",
    "hp_merge_ev", "hp_finish", "hp_blur_ref", "hp_blur_weight", "hp_accum", "hp_output",
    "hp_rms", "hp_moved", "hp_wiener", "hp_inverse", "hp_output_delta", "hp_soft", "hp_soft_ref", "hp_fine", "hp_output_fuse",
    "hp_align_quick", "hp_align_finest", "hp_level0_raw", "hp_join", "hp_join_raw", "hp_join_change", "hp_join_change_raw"};

const ProgramLayout kLayouts[kShaderCount] = {
    LAYOUT(Load),  LAYOUT(Load),     LAYOUT(Level),    LAYOUT(Level),      LAYOUT(Align), LAYOUT(Align),
    LAYOUT(Warp),  LAYOUT(WarpDiff), LAYOUT(Mismatch), LAYOUT(Mean),       LAYOUT(Ref),   LAYOUT(Merge),
    LAYOUT(Merge), LAYOUT(Finish),   LAYOUT(BlurRef),  LAYOUT(BlurWeight), LAYOUT(Accum), LAYOUT(Output),
    LAYOUT(Rms), LAYOUT(Moved), LAYOUT(Wiener), LAYOUT(Inverse), LAYOUT(OutputDelta), LAYOUT(Soft), LAYOUT(Level), LAYOUT(Fine), LAYOUT(OutputFuse),
    LAYOUT(Align), LAYOUT(Align), LAYOUT(Load), LAYOUT(Join), LAYOUT(JoinRaw), LAYOUT(JoinChange), LAYOUT(JoinChangeRaw)};

bool find_memory_type(VkPhysicalDevice physical, std::uint32_t bits, VkMemoryPropertyFlags want,
                      std::uint32_t* index) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    for (std::uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) {
            *index = i;
            return true;
        }
    }
    return false;
}

}  // namespace

namespace {
std::atomic<VkDeviceSize> gArenaLive{0};
std::atomic<VkDeviceSize> gArenaPeak{0};
}  // namespace

void arena_note_alloc(VkDeviceSize bytes) noexcept {
    const VkDeviceSize live = gArenaLive.fetch_add(bytes) + bytes;
    VkDeviceSize peak = gArenaPeak.load();
    while (live > peak && !gArenaPeak.compare_exchange_weak(peak, live)) {}
}
void arena_note_free(VkDeviceSize bytes) noexcept { gArenaLive.fetch_sub(bytes); }
void arena_reset_peak() noexcept { gArenaPeak.store(gArenaLive.load()); }
VkDeviceSize arena_peak_bytes() noexcept { return gArenaPeak.load(); }

const char* shader_asset_name(Shader s, bool halfLevels, bool subgroups, bool fullPrecision) {
    if (fullPrecision) {
        if (s == Shader::Wiener) return subgroups ? "hp_wiener_s_f" : "hp_wiener_f";
        if (s == Shader::Inverse) return "hp_inverse_f";
        if (s == Shader::AlignQuick) return "hp_align_quick_f";
        if (s == Shader::AlignFinest) return "hp_align_finest_f";
    }
    if (subgroups && s == Shader::Wiener) return "hp_wiener_s";
    if (halfLevels && s == Shader::Level0) return "hp_level0_h";
    if (halfLevels && s == Shader::Down) return "hp_down_h";
    if (halfLevels && s == Shader::Level0Raw) return "hp_level0_raw_h";
    return kAssetNames[static_cast<std::uint32_t>(s)];
}

const ProgramLayout& shader_layout(Shader s) { return kLayouts[static_cast<std::uint32_t>(s)]; }

GpuImage* RunArena::image(VkFormat format, std::uint32_t w, std::uint32_t h, std::string& err, std::uint32_t layers) {
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = std::max(layers, 1u);
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    GpuImage img;
    img.format = format;
    img.width = w;
    img.height = h;
    if (vkCreateImage(device_, &ci, nullptr, &img.image) != VK_SUCCESS) {
        err = "hdrplus: vkCreateImage failed";
        return nullptr;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, img.image, &req);
    std::uint32_t type = 0;
    if (!find_memory_type(physical_, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type)) {
        err = "hdrplus: no device-local memory type for image";
        vkDestroyImage(device_, img.image, nullptr);
        return nullptr;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (vkAllocateMemory(device_, &ai, nullptr, &img.memory) != VK_SUCCESS) {
        err = "hdrplus: image memory allocation failed (OOM?)";
        vkDestroyImage(device_, img.image, nullptr);
        return nullptr;
    }
    vkBindImageMemory(device_, img.image, img.memory, 0);
    img.allocBytes = req.size;
    arena_note_alloc(req.size);
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = layers ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
    if (vkCreateImageView(device_, &vi, nullptr, &img.view) != VK_SUCCESS) {
        err = "hdrplus: vkCreateImageView failed";
        vkFreeMemory(device_, img.memory, nullptr);
        vkDestroyImage(device_, img.image, nullptr);
        return nullptr;
    }
    images_.push_back(img);
    return &images_.back();
}

GpuBuffer* RunArena::buffer(VkDeviceSize bytes, std::string& err) {
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = bytes ? bytes : 1;
    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    GpuBuffer buf;
    buf.bytes = ci.size;
    if (vkCreateBuffer(device_, &ci, nullptr, &buf.buffer) != VK_SUCCESS) {
        err = "hdrplus: vkCreateBuffer failed";
        return nullptr;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buf.buffer, &req);
    std::uint32_t type = 0;
    if (!find_memory_type(physical_, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type)) {
        err = "hdrplus: no device-local memory type for buffer";
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        return nullptr;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (vkAllocateMemory(device_, &ai, nullptr, &buf.memory) != VK_SUCCESS) {
        err = "hdrplus: buffer memory allocation failed (OOM?)";
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        return nullptr;
    }
    vkBindBufferMemory(device_, buf.buffer, buf.memory, 0);
    buf.allocBytes = req.size;
    arena_note_alloc(req.size);
    buffers_.push_back(buf);
    return &buffers_.back();
}

GpuBuffer* RunArena::staging(VkDeviceSize bytes, std::string& err) {
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = bytes ? bytes : 1;
    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    GpuBuffer buf;
    buf.bytes = ci.size;
    if (vkCreateBuffer(device_, &ci, nullptr, &buf.buffer) != VK_SUCCESS) {
        err = "hdrplus: vkCreateBuffer (staging) failed";
        return nullptr;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buf.buffer, &req);
    std::uint32_t type = 0;
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // Cached first: reading the merged output from uncached memory is an order of magnitude slower on phones.
    if (!find_memory_type(physical_, req.memoryTypeBits, want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &type) &&
        !find_memory_type(physical_, req.memoryTypeBits, want, &type)) {
        err = "hdrplus: no host-visible memory type for staging";
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        return nullptr;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (vkAllocateMemory(device_, &ai, nullptr, &buf.memory) != VK_SUCCESS) {
        err = "hdrplus: staging allocation failed (OOM?)";
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        return nullptr;
    }
    vkBindBufferMemory(device_, buf.buffer, buf.memory, 0);
    if (vkMapMemory(device_, buf.memory, 0, req.size, 0, &buf.mapped) != VK_SUCCESS) {
        err = "hdrplus: staging map failed";
        vkFreeMemory(device_, buf.memory, nullptr);
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        return nullptr;
    }
    buf.allocBytes = req.size;
    arena_note_alloc(req.size);
    buffers_.push_back(buf);
    return &buffers_.back();
}

void RunArena::transition_all_to_general(VkCommandBuffer cmd) {
    if (images_.empty()) return;
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(images_.size());
    for (const auto& img : images_) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
        barriers.push_back(b);
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                         nullptr, 0, nullptr, static_cast<std::uint32_t>(barriers.size()),
                         barriers.data());
}

void RunArena::reset() noexcept {
    if (device_ == VK_NULL_HANDLE) return;
    for (auto& img : images_) {
        if (img.view) vkDestroyImageView(device_, img.view, nullptr);
        if (img.image) vkDestroyImage(device_, img.image, nullptr);
        if (img.memory) vkFreeMemory(device_, img.memory, nullptr);
        arena_note_free(img.allocBytes);
    }
    images_.clear();
    for (auto& buf : buffers_) {
        if (buf.mapped) vkUnmapMemory(device_, buf.memory);
        if (buf.buffer) vkDestroyBuffer(device_, buf.buffer, nullptr);
        if (buf.memory) vkFreeMemory(device_, buf.memory, nullptr);
        arena_note_free(buf.allocBytes);
    }
    buffers_.clear();
}

bool RunDescriptors::init(std::string& err) {
    // One set per dispatch: HQ records ~20 per companion and pass, 64 frames at most.
    VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8192},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32768},
                                     {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384}};
    VkDescriptorPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    ci.maxSets = 8192;
    ci.poolSizeCount = 3;
    ci.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(device_, &ci, nullptr, &pool_) != VK_SUCCESS) {
        err = "hdrplus: descriptor pool creation failed";
        return false;
    }
    return true;
}

VkDescriptorSet RunDescriptors::snapshot(const Program& program, const ImageBinding* images,
                                         std::uint32_t image_count, const BufferBinding* buffers,
                                         std::uint32_t buffer_count, std::string& err) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &program.dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(device_, &ai, &set) != VK_SUCCESS) {
        err = "hdrplus: descriptor set allocation failed";
        return VK_NULL_HANDLE;
    }
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorImageInfo> image_infos(image_count);
    std::vector<VkDescriptorBufferInfo> buffer_infos(buffer_count);
    writes.reserve(image_count + buffer_count);
    for (std::uint32_t i = 0; i < image_count; ++i) {
        image_infos[i] = {VK_NULL_HANDLE, images[i].view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = images[i].binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (program.bindings != nullptr) {
            for (std::uint32_t b = 0; b < program.bindings->binding_count; ++b) {
                if (program.bindings->bindings[b].binding == images[i].binding)
                    w.descriptorType = program.bindings->bindings[b].type;
            }
        }
        w.pImageInfo = &image_infos[i];
        writes.push_back(w);
    }
    for (std::uint32_t i = 0; i < buffer_count; ++i) {
        buffer_infos[i] = {buffers[i].buffer, buffers[i].offset, buffers[i].range};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = buffers[i].binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &buffer_infos[i];
        writes.push_back(w);
    }
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0,
                           nullptr);
    return set;
}

void RunDescriptors::reset() noexcept {
    if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
    }
}

bool record(HdrPlusContext* ctx, RunDescriptors& desc, VkCommandBuffer cmd, Shader shader,
            const ImageBinding* images, std::uint32_t image_count, const BufferBinding* buffers,
            std::uint32_t buffer_count, const void* push, std::uint32_t push_bytes, std::uint32_t gx,
            std::uint32_t gy, std::string& err) {
    const Program& program = ctx->programs[static_cast<std::uint32_t>(shader)];
    if (program.pipeline == VK_NULL_HANDLE) {
        err = "hdrplus: pipeline not loaded";
        return false;
    }
    VkDescriptorSet set = desc.snapshot(program, images, image_count, buffers, buffer_count, err);
    if (set == VK_NULL_HANDLE) return false;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program.layout, 0, 1, &set, 0,
                            nullptr);
    if (push != nullptr && push_bytes > 0) {
        vkCmdPushConstants(cmd, program.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    }
    vkCmdDispatch(cmd, gx, gy, 1);
    if (ctx->prof_pool != VK_NULL_HANDLE && ctx->prof_shaders.size() + 1 < ctx->prof_cap) {
        ctx->prof_shaders.push_back(static_cast<std::uint32_t>(shader));
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->prof_pool,
                            static_cast<std::uint32_t>(ctx->prof_shaders.size()));
    }
    return true;
}

void compute_write_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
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

VkPipelineCache hdrplus_pipeline_cache(HdrPlusContext* ctx) {
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    if (ctx->pipeline_cache != VK_NULL_HANDLE) return ctx->pipeline_cache;
    const char* path = ctx->pipeline_cache_path.empty() ? nullptr : ctx->pipeline_cache_path.c_str();
    size_t warmed = 0;
    ctx->pipeline_cache = rawlens::vpc::load(ctx->device, path, &warmed);
    if (ctx->pipeline_cache == VK_NULL_HANDLE) {
        HP_LOGE("hdrplus: pipeline cache unavailable; compiling without it");
    } else if (path != nullptr) {
        HP_LOGI("hdrplus: pipeline cache ready (%zu warmed bytes)", warmed);
    }
    return ctx->pipeline_cache;
}

void hdrplus_save_pipeline_cache(HdrPlusContext* ctx) {
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE || ctx->pipeline_cache == VK_NULL_HANDLE ||
        ctx->pipeline_cache_path.empty()) {
        return;
    }
    if (rawlens::vpc::save(ctx->device, ctx->pipeline_cache, ctx->pipeline_cache_path.c_str())) {
        HP_LOGI("hdrplus: pipeline cache saved");
    } else {
        HP_LOGE("hdrplus: pipeline cache save failed");
    }
}

extern "C" {

int hdrplus_shader_count(void) { return static_cast<int>(rawlens::hdrplus::kShaderCount); }

const char* hdrplus_shader_name(int i) {
    if (i < 0 || i >= hdrplus_shader_count()) return nullptr;
    return rawlens::hdrplus::shader_asset_name(static_cast<rawlens::hdrplus::Shader>(i));
}

HdrPlusContext* hdrplus_create(char* errmsg, size_t errmsg_len) {
    std::string err;
    auto fail = [&](const std::string& m) -> HdrPlusContext* {
        set_err(errmsg, errmsg_len, m);
        return nullptr;
    };
    auto* ctx = new (std::nothrow) HdrPlusContext();
    if (ctx == nullptr) return fail("hdrplus: out of memory");
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "RawLens HDR+";
    // Vulkan 1.1, not 1.2: the port uses 1.0-core entry points only
    // (instance/device/compute/memory/fence — no 1.1 KHR, no 1.2
    // anything) with fp32 shaders on host-staged buffers, so 1.1-only
    // Android 11/12 drivers run it bit-identically. Requesting 1.2 would
    // needlessly exclude those drivers without changing any dispatch.
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &ctx->instance) != VK_SUCCESS) {
        delete ctx;
        return fail("hdrplus: vkCreateInstance failed");
    }
    std::uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &device_count, nullptr);
    if (device_count == 0) {
        vkDestroyInstance(ctx->instance, nullptr);
        delete ctx;
        return fail("hdrplus: no Vulkan physical devices");
    }
    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(ctx->instance, &device_count, devices.data());
    // Prefer a discrete GPU, else the first device with a compute queue.
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    for (int pass = 0; pass < 2 && chosen == VK_NULL_HANDLE; ++pass) {
        for (auto dev : devices) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(dev, &props);
            if (pass == 0 && props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
            std::uint32_t family_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &family_count, nullptr);
            std::vector<VkQueueFamilyProperties> families(family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &family_count, families.data());
            for (std::uint32_t i = 0; i < family_count; ++i) {
                if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    chosen = dev;
                    queue_family = i;
                    break;
                }
            }
            if (chosen != VK_NULL_HANDLE) break;
        }
    }
    if (chosen == VK_NULL_HANDLE) {
        vkDestroyInstance(ctx->instance, nullptr);
        delete ctx;
        return fail("hdrplus: no compute queue found");
    }
    ctx->physical = chosen;
    ctx->queue_family = queue_family;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(chosen, &props);
    ctx->timestamp_period_ns = static_cast<double>(props.limits.timestampPeriod);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    // R16F storage images need the extended-format feature; without it the pyramid levels are R32F.
    VkPhysicalDeviceFeatures have{}, want{};
    vkGetPhysicalDeviceFeatures(chosen, &have);
    ctx->half_levels = have.shaderStorageImageExtendedFormats == VK_TRUE;
    VkPhysicalDeviceSubgroupProperties sub{};
    sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 more{};
    more.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    more.pNext = &sub;
    if (props.apiVersion >= VK_API_VERSION_1_1) vkGetPhysicalDeviceProperties2(chosen, &more);
    ctx->subgroups = (sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                     (sub.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u && sub.subgroupSize >= 16u;
    // Qualcomm drivers of the 600 and 700 series got 16-bit arithmetic wrong in another merge (MFSRv2), so not there.
    ctx->full_precision = props.vendorID == 0x5143u;
    want.shaderStorageImageExtendedFormats = have.shaderStorageImageExtendedFormats;
    dci.pEnabledFeatures = &want;
    ctx->storage_range = props.limits.maxStorageBufferRange;
    if (vkCreateDevice(chosen, &dci, nullptr, &ctx->device) != VK_SUCCESS) {
        vkDestroyInstance(ctx->instance, nullptr);
        delete ctx;
        return fail("hdrplus: vkCreateDevice failed");
    }
    vkGetDeviceQueue(ctx->device, queue_family, 0, &ctx->queue);
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = queue_family;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(ctx->device, &pci, nullptr, &ctx->pool) != VK_SUCCESS) {
        vkDestroyDevice(ctx->device, nullptr);
        vkDestroyInstance(ctx->instance, nullptr);
        delete ctx;
        return fail("hdrplus: command pool creation failed");
    }
    VkPhysicalDeviceProperties chosen_props{};
    vkGetPhysicalDeviceProperties(chosen, &chosen_props);
    HP_LOGI("hdrplus device: %s", chosen_props.deviceName);
    return ctx;
}

int hdrplus_load_shaders(HdrPlusContext* ctx, void* assetMgr, char* errmsg, size_t errmsg_len) {
    if (ctx == nullptr) {
        set_err(errmsg, errmsg_len, "hdrplus: null context");
        return -1;
    }
#ifdef HDRPLUS_ASSET_MANAGER
    AAssetManager* mgr = static_cast<AAssetManager*>(assetMgr);
    if (mgr == nullptr) {
        set_err(errmsg, errmsg_len, "hdrplus: null asset manager");
        return -1;
    }
#else
    const char* baseDir = static_cast<const char*>(assetMgr);
    if (baseDir == nullptr) {
        set_err(errmsg, errmsg_len, "hdrplus: null desktop asset base dir");
        return -1;
    }
#endif
    if (ctx->sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 0.0f;
        if (vkCreateSampler(ctx->device, &sci, nullptr, &ctx->sampler) != VK_SUCCESS ||
            (sci.magFilter = sci.minFilter = VK_FILTER_LINEAR,
             vkCreateSampler(ctx->device, &sci, nullptr, &ctx->linear_sampler) != VK_SUCCESS)) {
            set_err(errmsg, errmsg_len, "hdrplus: sampler creation failed");
            return -1;
        }
    }
    for (std::uint32_t i = 0; i < rawlens::hdrplus::kShaderCount; ++i) {
        const char* name = rawlens::hdrplus::shader_asset_name(static_cast<rawlens::hdrplus::Shader>(i), ctx->half_levels, ctx->subgroups, ctx->full_precision);
        std::string path = std::string("spirv/hdrplus/") + name + ".spv";
#ifdef HDRPLUS_ASSET_MANAGER
        AAsset* asset = AAssetManager_open(mgr, path.c_str(), AASSET_MODE_BUFFER);
        if (asset == nullptr) {
            set_err(errmsg, errmsg_len, "hdrplus: missing asset " + path);
            return -1;
        }
        const auto* bytes = static_cast<const std::uint32_t*>(AAsset_getBuffer(asset));
        const size_t size = AAsset_getLength(asset);
#else
        const std::string full = std::string(baseDir) + "/" + path;
        FILE* f = std::fopen(full.c_str(), "rb");
        if (f == nullptr) {
            set_err(errmsg, errmsg_len, "hdrplus: missing file " + full);
            return -1;
        }
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<std::uint32_t> words(size > 0 ? (static_cast<size_t>(size) + 3) / 4 : 0);
        const size_t got = size > 0 ? std::fread(words.data(), 1, static_cast<size_t>(size), f) : 0;
        std::fclose(f);
        const auto* bytes = words.data();
#endif
        bool ok = bytes != nullptr && size >= 4 && size % 4 == 0;
#ifdef HDRPLUS_ASSET_MANAGER
        (void)0;
#else
        ok = ok && got == static_cast<size_t>(size);
#endif
        VkShaderModule module = VK_NULL_HANDLE;
        if (ok) {
            VkShaderModuleCreateInfo mci{};
            mci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            mci.codeSize = static_cast<size_t>(size);
            mci.pCode = bytes;
            ok = vkCreateShaderModule(ctx->device, &mci, nullptr, &module) == VK_SUCCESS;
        }
#ifdef HDRPLUS_ASSET_MANAGER
        AAsset_close(asset);
#endif
        if (!ok) {
            set_err(errmsg, errmsg_len, "hdrplus: bad SPIR-V " + path);
            return -1;
        }
        const rawlens::hdrplus::ProgramLayout& layout_info =
            rawlens::hdrplus::shader_layout(static_cast<rawlens::hdrplus::Shader>(i));
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (std::uint32_t b = 0; b < layout_info.binding_count; ++b) {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = layout_info.bindings[b].binding;
            binding.descriptorType = layout_info.bindings[b].type;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            if (binding.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                binding.pImmutableSamplers = layout_info.bindings[b].linear ? &ctx->linear_sampler : &ctx->sampler;
            bindings.push_back(binding);
        }
        rawlens::hdrplus::Program program;
        program.bindings = &layout_info;
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.bindingCount = static_cast<std::uint32_t>(bindings.size());
        dci.pBindings = bindings.data();
        ok = vkCreateDescriptorSetLayout(ctx->device, &dci, nullptr, &program.dsl) == VK_SUCCESS;
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};  // same range as upstream
        if (ok) {
            VkPipelineLayoutCreateInfo lci{};
            lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            lci.setLayoutCount = 1;
            lci.pSetLayouts = &program.dsl;
            lci.pushConstantRangeCount = 1;
            lci.pPushConstantRanges = &pr;
            ok = vkCreatePipelineLayout(ctx->device, &lci, nullptr, &program.layout) == VK_SUCCESS;
        }
        if (ok) {
            VkPipelineShaderStageCreateInfo st{};
            st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            st.module = module;
            st.pName = "main";
            VkComputePipelineCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pci.stage = st;
            pci.layout = program.layout;
            ok = vkCreateComputePipelines(ctx->device, hdrplus_pipeline_cache(ctx), 1, &pci,
                                          nullptr, &program.pipeline) == VK_SUCCESS;
        }
        vkDestroyShaderModule(ctx->device, module, nullptr);
        if (!ok) {
            if (program.layout) vkDestroyPipelineLayout(ctx->device, program.layout, nullptr);
            if (program.dsl) vkDestroyDescriptorSetLayout(ctx->device, program.dsl, nullptr);
            set_err(errmsg, errmsg_len, std::string("hdrplus: pipeline creation failed for ") + name);
            return -1;
        }
        ctx->programs[i] = program;
        ctx->loaded_shaders++;
    }
    HP_LOGI("hdrplus: %u shader modules loaded", ctx->loaded_shaders);
    // Persist the warmed cache now: the process may die before destroy.
    hdrplus_save_pipeline_cache(ctx);
    return static_cast<int>(ctx->loaded_shaders);
}

int hdrplus_loaded_shader_count(const HdrPlusContext* ctx) {
    return ctx == nullptr ? 0 : static_cast<int>(ctx->loaded_shaders);
}

void hdrplus_set_pipeline_cache_path(HdrPlusContext* ctx, const char* path) {
    if (ctx == nullptr) return;
    ctx->pipeline_cache_path = (path != nullptr) ? path : "";
}

void hdrplus_destroy(HdrPlusContext* ctx) {
    if (ctx == nullptr) return;
    if (ctx->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->device);
        hdrplus_save_pipeline_cache(ctx);
        if (ctx->pipeline_cache != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(ctx->device, ctx->pipeline_cache, nullptr);
            ctx->pipeline_cache = VK_NULL_HANDLE;
        }
        for (auto& program : ctx->programs) {
            if (program.pipeline) vkDestroyPipeline(ctx->device, program.pipeline, nullptr);
            if (program.layout) vkDestroyPipelineLayout(ctx->device, program.layout, nullptr);
            if (program.dsl) vkDestroyDescriptorSetLayout(ctx->device, program.dsl, nullptr);
        }
        if (ctx->sampler) vkDestroySampler(ctx->device, ctx->sampler, nullptr);
        if (ctx->linear_sampler) vkDestroySampler(ctx->device, ctx->linear_sampler, nullptr);
        if (ctx->pool) vkDestroyCommandPool(ctx->device, ctx->pool, nullptr);
        vkDestroyDevice(ctx->device, nullptr);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, nullptr);
    delete ctx;
}

double hdrplus_last_gpu_ms(const HdrPlusContext* ctx) {
    return ctx == nullptr ? 0.0 : ctx->last_gpu_ms;
}

}  // extern "C"
