// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Tiled Vulkan runner of the HGF-U block-CFA network. One tile = head, 8 blocks, tail, pick (shaders/).
#include "hgfu.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "hgfu_spv.h"
#include "views.h"

namespace hgfu {
namespace {

constexpr int kCore = 1024;   // source pixels per tile side
constexpr int kHalo = 24;     // receptive field: 10 cells = 20 px; a multiple of 8 keeps the 4x4 phase
constexpr int kWin = kCore + 2 * kHalo;
constexpr int kCells = kWin / 2 + 1;
constexpr int kGroups = 8;    // width 32
constexpr int kBlocks = 8;
constexpr int kPasses = kBlocks + 3;
constexpr int kColours[4][4] = {{0, 1, 1, 2}, {1, 0, 2, 1}, {1, 2, 0, 1}, {2, 1, 1, 0}};

void ck(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " " + std::to_string(int(r)));
}

struct NetPush { int32_t w, h; float black, scale; int32_t blk, off; float na, nb; float g[4]; };
struct PickPush { int32_t w, h, hx, hy; float black, range, outBlack, outRange; int32_t off, bayer, rgbOn; float rgbScale; float g[4]; };
static_assert(sizeof(NetPush) == 48 && sizeof(PickPush) == 64, "std430 push constants");

struct Image { VkImage i = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkImageView v = VK_NULL_HANDLE; };
struct Buffer { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; void* p = nullptr; };

const HgfuSpv& shader(const std::string& name) {
    for (const auto& s : kHgfuSpv) if (name == s.name) return s;
    throw std::runtime_error("shader " + name);
}

/** Device and pipelines stay for the next photo; images and buffers live for one call. */
struct Engine {
    VkInstance inst = VK_NULL_HANDLE; VkPhysicalDevice pd = VK_NULL_HANDLE; VkDevice dev = VK_NULL_HANDLE; VkQueue queue = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE; VkCommandPool pool = VK_NULL_HANDLE;
    struct Pass { VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout layout = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE; int sampled = 0, storage = 0; bool buffer = false; };
    using Set = std::array<Pass, kPasses>;
    Set sets[3]{};  // 0 Quad, 1 4x4, 2 4x4 -> half size
    bool ready[3] = {};

    ~Engine() {
        if (dev) {
            vkDeviceWaitIdle(dev);
            for (auto& s : sets) for (auto& p : s) {
                if (p.pipe) vkDestroyPipeline(dev, p.pipe, nullptr);
                if (p.layout) vkDestroyPipelineLayout(dev, p.layout, nullptr);
                if (p.dsl) vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
            }
            if (pool) vkDestroyCommandPool(dev, pool, nullptr);
            if (sampler) vkDestroySampler(dev, sampler, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst) vkDestroyInstance(inst, nullptr);
    }

    void open() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ii.pApplicationInfo = &ai;
#ifdef __APPLE__
        const char* portable[] = {"VK_KHR_portability_enumeration"};
        ii.flags = 1; ii.enabledExtensionCount = 1; ii.ppEnabledExtensionNames = portable;
#endif
        ck(vkCreateInstance(&ii, nullptr, &inst), "vkCreateInstance");
        uint32_t n = 1;
        vkEnumeratePhysicalDevices(inst, &n, &pd);
        if (!n || !pd) throw std::runtime_error("no Vulkan device");
        VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) throw std::runtime_error("Vulkan 1.1 missing");
        if (props.limits.maxPerStageDescriptorStorageImages < kGroups + 1) throw std::runtime_error("too few storage images");
        VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &f16;
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        if (!f16.shaderFloat16) throw std::runtime_error("shaderFloat16 missing");
        f16.shaderInt8 = VK_FALSE;
        uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
        uint32_t family = 0;
        while (family < qn && !(qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        if (family == qn) throw std::runtime_error("no compute queue");
        const float one = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueFamilyIndex = family; qi.queueCount = 1; qi.pQueuePriorities = &one;
        const char* ext[] = {"VK_KHR_shader_float16_int8"};
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.pNext = &f16; di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = 1; di.ppEnabledExtensionNames = ext;
        ck(vkCreateDevice(pd, &di, nullptr, &dev), "vkCreateDevice");
        vkGetDeviceQueue(dev, family, 0, &queue);
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        ck(vkCreateSampler(dev, &si, nullptr, &sampler), "vkCreateSampler");
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cp.queueFamilyIndex = family;
        ck(vkCreateCommandPool(dev, &cp, nullptr, &pool), "vkCreateCommandPool");
    }

    void build(int which) {
        if (ready[which]) return;
        const int32_t block = which ? 4 : 2, half = which == 2;
        const std::string kind = which ? "hexa_" : "quad_";
        for (int k = 0; k < kPasses; ++k) {
            Pass& p = sets[which][k];
            if (p.pipe) continue;
            const bool pick = k == kPasses - 1;
            const HgfuSpv& code = shader(k == 0 ? kind + "head" : pick ? "pick" : k == kPasses - 2 ? kind + "tail" : kind + "block" + std::to_string(k - 1));
            p.sampled = k == 0 ? 1 : pick ? 2 : k == kPasses - 2 ? kGroups + 1 : kGroups;
            p.storage = k == 0 ? kGroups + 1 : pick ? 0 : k == kPasses - 2 ? 1 : kGroups;
            p.buffer = pick;
            std::vector<VkDescriptorSetLayoutBinding> b;
            for (int i = 0; i < p.sampled + p.storage + (pick ? 2 : 0); ++i)
                b.push_back({uint32_t(i), i < p.sampled ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : pick ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; li.bindingCount = uint32_t(b.size()); li.pBindings = b.data();
            if (!p.dsl) ck(vkCreateDescriptorSetLayout(dev, &li, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");
            VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(pick ? sizeof(PickPush) : sizeof(NetPush))};
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount = 1; pl.pSetLayouts = &p.dsl; pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pr;
            if (!p.layout) ck(vkCreatePipelineLayout(dev, &pl, nullptr, &p.layout), "vkCreatePipelineLayout");
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; mi.codeSize = code.bytes; mi.pCode = code.code;
            VkShaderModule mod; ck(vkCreateShaderModule(dev, &mi, nullptr, &mod), "vkCreateShaderModule");
            const int32_t spec[2] = {block, half};
            const VkSpecializationMapEntry me[2] = {{0, 0, 4}, {1, 4, 4}};
            const VkSpecializationInfo sp{2, me, sizeof(spec), spec};
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", pick ? &sp : nullptr};
            ci.layout = p.layout;
            const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe);
            vkDestroyShaderModule(dev, mod, nullptr);
            ck(r, "vkCreateComputePipelines");
        }
        ready[which] = true;
    }

    uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback) const {
        VkPhysicalDeviceMemoryProperties m; vkGetPhysicalDeviceMemoryProperties(pd, &m);
        for (const auto f : {want, fallback})
            for (uint32_t i = 0; i < m.memoryTypeCount; ++i)
                if ((bits >> i & 1) && (m.memoryTypes[i].propertyFlags & f) == f) return i;
        throw std::runtime_error("no memory type");
    }
};

/** Everything of one call; freed on every exit. */
struct Frame {
    Engine& e;
    Image raw, cell, rgb, a[kGroups], b[kGroups];
    Buffer in, out, colour;
    VkDescriptorPool dp = VK_NULL_HANDLE; VkCommandBuffer cb = VK_NULL_HANDLE; VkFence fence = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kPasses> ds{};

    explicit Frame(Engine& engine) : e(engine) {}
    ~Frame() {
        vkDeviceWaitIdle(e.dev);
        auto drop = [&](Image& x) {
            if (x.v) vkDestroyImageView(e.dev, x.v, nullptr);
            if (x.i) vkDestroyImage(e.dev, x.i, nullptr);
            if (x.m) vkFreeMemory(e.dev, x.m, nullptr);
        };
        drop(raw); drop(cell); drop(rgb);
        for (auto& x : a) drop(x);
        for (auto& x : b) drop(x);
        for (auto* x : {&in, &out, &colour}) { if (x->b) vkDestroyBuffer(e.dev, x->b, nullptr); if (x->m) vkFreeMemory(e.dev, x->m, nullptr); }
        if (dp) vkDestroyDescriptorPool(e.dev, dp, nullptr);
        if (cb) vkFreeCommandBuffers(e.dev, e.pool, 1, &cb);
        if (fence) vkDestroyFence(e.dev, fence, nullptr);
    }

    void image(Image& x, int w, int h, VkFormat f, VkImageUsageFlags usage) {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; ci.imageType = VK_IMAGE_TYPE_2D; ci.format = f; ci.extent = {uint32_t(w), uint32_t(h), 1};
        ci.mipLevels = ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.usage = usage;
        ck(vkCreateImage(e.dev, &ci, nullptr, &x.i), "vkCreateImage");
        VkMemoryRequirements q; vkGetImageMemoryRequirements(e.dev, x.i, &q);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = q.size; ai.memoryTypeIndex = e.memoryType(q.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        ck(vkAllocateMemory(e.dev, &ai, nullptr, &x.m), "vkAllocateMemory");
        ck(vkBindImageMemory(e.dev, x.i, x.m, 0), "vkBindImageMemory");
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; vi.image = x.i; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = f; vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ck(vkCreateImageView(e.dev, &vi, nullptr, &x.v), "vkCreateImageView");
    }

    void buffer(Buffer& x, size_t bytes, VkBufferUsageFlags usage) {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; ci.size = bytes; ci.usage = usage;
        ck(vkCreateBuffer(e.dev, &ci, nullptr, &x.b), "vkCreateBuffer");
        VkMemoryRequirements q; vkGetBufferMemoryRequirements(e.dev, x.b, &q);
        constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = q.size; ai.memoryTypeIndex = e.memoryType(q.memoryTypeBits, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, host);
        ck(vkAllocateMemory(e.dev, &ai, nullptr, &x.m), "vkAllocateMemory");
        ck(vkBindBufferMemory(e.dev, x.b, x.m, 0), "vkBindBufferMemory");
        ck(vkMapMemory(e.dev, x.m, 0, VK_WHOLE_SIZE, 0, &x.p), "vkMapMemory");
    }

    void create(const Engine::Set& set, bool withRgb) {
        constexpr VkFormat half4 = VK_FORMAT_R16G16B16A16_SFLOAT;
        constexpr VkImageUsageFlags both = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        image(raw, kWin, kWin, VK_FORMAT_R16_UINT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        image(cell, kCells, kCells, half4, both);
        image(rgb, kWin, kWin, half4, both);
        for (auto& x : a) image(x, kCells, kCells, half4, both);
        for (auto& x : b) image(x, kCells, kCells, half4, both);
        buffer(in, size_t(kWin) * kWin * 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        buffer(out, size_t(kCore) * kCore * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        buffer(colour, withRgb ? size_t(kCore) * kCore * 4 : 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 96}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 96}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; pi.maxSets = kPasses; pi.poolSizeCount = 3; pi.pPoolSizes = ps;
        ck(vkCreateDescriptorPool(e.dev, &pi, nullptr, &dp), "vkCreateDescriptorPool");
        for (int k = 0; k < kPasses; ++k) {
            const auto& p = set[k];
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &p.dsl;
            ck(vkAllocateDescriptorSets(e.dev, &ai, &ds[k]), "vkAllocateDescriptorSets");
            std::vector<VkImageView> views;
            const Image* src = k & 1 ? a : b; const Image* dst = k & 1 ? b : a;  // head writes a, block 0 a -> b, ...
            if (k == 0) views.push_back(raw.v);
            else if (k == kPasses - 1) { views.push_back(raw.v); views.push_back(rgb.v); }
            else { for (int i = 0; i < kGroups; ++i) views.push_back(src[i].v); if (k == kPasses - 2) views.push_back(cell.v); }
            if (k == 0 || k < kPasses - 2) for (int i = 0; i < kGroups; ++i) views.push_back(dst[i].v);
            if (k == 0) views.push_back(cell.v);
            if (k == kPasses - 2) views.push_back(rgb.v);
            for (size_t i = 0; i < views.size(); ++i) {
                VkDescriptorImageInfo ii{e.sampler, views[i], VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = ds[k]; w.dstBinding = uint32_t(i); w.descriptorCount = 1;
                w.descriptorType = int(i) < p.sampled ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w.pImageInfo = &ii;
                vkUpdateDescriptorSets(e.dev, 1, &w, 0, nullptr);
            }
            for (uint32_t i = 0; p.buffer && i < 2; ++i) {
                VkDescriptorBufferInfo bi{i ? colour.b : out.b, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = ds[k]; w.dstBinding = uint32_t(views.size()) + i; w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &bi;
                vkUpdateDescriptorSets(e.dev, 1, &w, 0, nullptr);
            }
        }
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = e.pool; ca.commandBufferCount = 1;
        ck(vkAllocateCommandBuffers(e.dev, &ca, &cb), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; ck(vkCreateFence(e.dev, &fi, nullptr, &fence), "vkCreateFence");
    }

    void run(const Engine::Set& set, const NetPush& net, const PickPush& pick, bool first) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ck(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
        if (first) {
            std::vector<VkImageMemoryBarrier> ib;
            auto add = [&](const Image& x) {
                VkImageMemoryBarrier m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; m.newLayout = VK_IMAGE_LAYOUT_GENERAL; m.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; m.image = x.i; m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ib.push_back(m);
            };
            add(raw); add(cell); add(rgb);
            for (auto& x : a) add(x);
            for (auto& x : b) add(x);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, uint32_t(ib.size()), ib.data());
        }
        auto barrier = [&](VkPipelineStageFlags from, VkAccessFlags wrote, VkPipelineStageFlags to, VkAccessFlags reads) {
            VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, wrote, reads};
            vkCmdPipelineBarrier(cb, from, to, 0, 1, &m, 0, nullptr, 0, nullptr);
        };
        VkBufferImageCopy copy{}; copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; copy.imageExtent = {uint32_t(kWin), uint32_t(kWin), 1};
        vkCmdCopyBufferToImage(cb, in.b, raw.i, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        for (int k = 0; k < kPasses; ++k) {
            const bool last = k == kPasses - 1;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, set[k].pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, set[k].layout, 0, 1, &ds[k], 0, nullptr);
            if (last) {
                vkCmdPushConstants(cb, set[k].layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pick), &pick);
                vkCmdDispatch(cb, uint32_t((pick.w + 1) / 2 + 7) / 8, uint32_t(pick.h + 7) / 8, 1);
                barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            } else {
                vkCmdPushConstants(cb, set[k].layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(net), &net);
                vkCmdDispatch(cb, (kCells + 7) / 8, (kCells + 7) / 8, 1);
                barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
        }
        ck(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        ck(vkQueueSubmit(e.queue, 1, &si, fence), "vkQueueSubmit");
        ck(vkWaitForFences(e.dev, 1, &fence, VK_TRUE, 20'000'000'000ull), "vkWaitForFences");
        ck(vkResetFences(e.dev, 1, &fence), "vkResetFences");
    }
};

int wrap(int i, int n, int period) {  // into [0, n) by whole colour periods
    if (i < 0) i += period * ((-i + period - 1) / period);
    if (i >= n) i -= period * ((i - n + period) / period);
    return i;
}

/** Inverse gains of source row y at the columns col[0..kWin): the map's tables, interpolated between cell centres. */
struct GainRow {
    const Job& j;
    const std::vector<int>& col;
    std::vector<int> left, right;  // table entries of each column
    std::vector<float> mix, line, out;
    GainRow(const Job& job, const std::vector<int>& columns) : j(job), col(columns), left(columns.size()), right(columns.size()), mix(columns.size()), out(columns.size()) {}
    void columns() {
        const int P = 2 * j.block;
        for (size_t i = 0; i < col.size(); ++i) {
            const int x = col[i];
            const float fx = std::clamp((x + .5f) * j.gainCols / j.width - .5f, 0.f, float(j.gainCols - 1));
            const int x0 = std::min(int(fx), std::max(0, j.gainCols - 2)), x1 = std::min(x0 + 1, j.gainCols - 1);
            left[i] = x0 * P + x % P; right[i] = x1 * P + x % P; mix[i] = fx - x0;
        }
    }
    const float* row(int y) {
        const int P = 2 * j.block, PP = P * P;
        const float fy = std::clamp((y + .5f) * j.gainRows / j.height - .5f, 0.f, float(j.gainRows - 1));
        const int y0 = std::min(int(fy), std::max(0, j.gainRows - 2)), y1 = std::min(y0 + 1, j.gainRows - 1);
        const float ty = fy - y0;
        line.resize(size_t(j.gainCols) * P);
        for (int c = 0; c < j.gainCols; ++c) for (int k = 0; k < P; ++k) {
            const float a = j.gain[(size_t(y0) * j.gainCols + c) * PP + (y % P) * P + k], b = j.gain[(size_t(y1) * j.gainCols + c) * PP + (y % P) * P + k];
            line[size_t(c) * P + k] = a + (b - a) * ty;
        }
        for (size_t i = 0; i < col.size(); ++i) out[i] = 1 / (line[left[i]] + (line[right[i]] - line[left[i]]) * mix[i]);
        return out.data();
    }
};

/** Rows of the frame as linear, balanced samples with the sub-pixel gain divided out; clipped ones become kClipped. */
struct BalancedRows {
    const Job& j;
    const std::vector<int>& col;
    GainRow gains;
    float g[2][2];  // balance of each block of the 2x2 period
    BalancedRows(const Job& job, const std::vector<int>& columns, const Report& r) : j(job), col(columns), gains(job, columns) {
        if (j.gain) gains.columns();
        for (int c = 0; c < 4; ++c) { const int colour = kColours[j.order & 3][c]; g[c >> 1][c & 1] = colour == 0 ? r.gainR : colour == 2 ? r.gainB : 1; }
    }
    void operator()(int y, float* out) {
        const uint16_t* s = j.src + size_t(y) * j.stride;
        const float* gain = j.gain ? gains.row(y) : nullptr;
        const float scale = 1 / (j.white - j.black), *balance = g[y / j.block & 1];
        for (size_t i = 0; i < col.size(); ++i) {
            const int x = col[i]; const uint16_t c = s[x];
            out[i] = c >= j.white - 1 ? kClipped : (c - j.black) * scale * balance[x / j.block & 1] * (gain ? gain[i] : 1);
        }
    }
};

/** Balance and noise from the frame itself. The noise comes from the diagonal detail of four same-colour neighbours. */
void analyse(const Job& j, Report& r) {
    const int n = j.block, P = 2 * n, T = 32 * n;
    const float range = j.white - j.black;
    struct Tile { float level, var; };
    std::vector<Tile> tiles;
    double sum[3] = {}, count[3] = {};
    const int nx = j.width / T, ny = j.height / T, step = std::max(1, int(std::sqrt(double(nx) * ny / 1500.0)));
    const int o = n == 4 ? 1 : 0;  // the middle four of a 4x4 block
    std::vector<float> d;
    for (int ty = 0; ty < ny; ty += step) for (int tx = 0; tx < nx; tx += step) for (int c = 0; c < 4; ++c) {
        d.clear();
        double level = 0; bool ok = true;
        for (int y = ty * T + (c >> 1) * n; ok && y < (ty + 1) * T; y += P) for (int x = tx * T + (c & 1) * n; x < (tx + 1) * T; x += P) {
            float v[4];
            for (int i = 0; i < 4; ++i) {
                const int yy = y + o + (i >> 1), xx = x + o + (i & 1);
                const uint16_t s = j.src[size_t(yy) * j.stride + xx];
                if (s >= j.white - 1) { ok = false; break; }
                v[i] = (s - j.black) / range;
                if (j.gain) {
                    const int gy = std::min(yy * j.gainRows / j.height, j.gainRows - 1), gx = std::min(xx * j.gainCols / j.width, j.gainCols - 1);
                    v[i] /= j.gain[(size_t(gy) * j.gainCols + gx) * P * P + (yy % P) * P + xx % P];
                }
            }
            if (!ok) break;
            level += .25 * (v[0] + v[1] + v[2] + v[3]);
            d.push_back(.5f * (v[0] - v[1] - v[2] + v[3]));
        }
        if (!ok || d.size() < 64) continue;
        const float mean = float(level / d.size());
        const int col = kColours[j.order & 3][c];
        sum[col] += mean; count[col] += 1;
        auto median = [&] { std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end()); return d[d.size() / 2]; };
        const float m = median();
        for (auto& x : d) x = std::fabs(x - m);
        const float s = 1.4826f * median();
        tiles.push_back({std::max(mean, 0.0f), s * s});
    }
    if (count[0] && count[1] && count[2] && sum[0] > 0 && sum[2] > 0) {
        const double g = sum[1] / count[1];
        r.gainR = float(std::clamp(g / (sum[0] / count[0]), .5, 4.));
        r.gainB = float(std::clamp(g / (sum[2] / count[2]), .5, 4.));
    }
    if (tiles.size() < 32) return;
    std::sort(tiles.begin(), tiles.end(), [](const Tile& x, const Tile& y) { return x.level < y.level; });
    // Texture only adds variance: in each of 16 level bins the 30th percentile is flat ground
    // (1.07 = its sampling bias for these tile sizes). Relative weights, a and b never negative.
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    const size_t bins = 16;
    for (size_t k = 0; k < bins; ++k) {
        const size_t lo = k * tiles.size() / bins, hi = (k + 1) * tiles.size() / bins;
        std::vector<float> v; double x = 0;
        for (size_t i = lo; i < hi; ++i) { v.push_back(tiles[i].var); x += tiles[i].level; }
        x /= double(hi - lo);
        std::nth_element(v.begin(), v.begin() + v.size() * 3 / 10, v.end());
        const double y = 1.07 * v[v.size() * 3 / 10], w = 1 / std::max(y * y, 1e-16);
        sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
    }
    const double det = sw * sxx - sx * sx;
    double a = det > 1e-12 * sw * sxx ? (sw * sxy - sx * sy) / det : 0, b = (sy - a * sx) / sw;
    if (a < 0) { a = 0; b = sy / sw; }
    if (b < 0) { b = 0; a = sxx > 0 ? std::max(0., sxy / sxx) : 0; }
    r.noiseA = float(a); r.noiseB = float(std::max(b, 0.));
}

std::mutex gLock;
Engine* gEngine = nullptr;

}  // namespace

bool remosaic(const Job& j, Report& r) {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        const int P = 2 * j.block;
        if (!j.src || !j.dst || (j.block != 2 && j.block != 4) || j.width < 64 || j.height < 64 || j.width % P || j.height % P ||
            j.stride < size_t(j.width) || !(j.black >= 0) || !(j.white > j.black + 16) || !(j.outWhite > j.outBlack) || !(j.noiseScale > 0) || (j.half && j.block != 4) || (j.gain && (j.gainCols < 1 || j.gainRows < 1)))
            throw std::runtime_error("invalid job");
        analyse(j, r);
        std::lock_guard<std::mutex> guard(gLock);
        const int which = j.half ? 2 : j.block == 4 ? 1 : 0, scale = j.half ? 2 : 1;
        const int outW = j.width / scale, outH = j.height / scale;
        std::vector<uint16_t> own;  // the source must survive until every tile has read its surroundings
        const bool inPlace = j.dst == j.src;
        if (inPlace) own.resize(size_t(outW) * outH);
        uint16_t* dst = inPlace ? own.data() : j.dst;
        try {
            if (!gEngine) { auto* e = new Engine; gEngine = e; e->open(); }
            Engine& e = *gEngine;
            e.build(which);
            Frame f(e);
            f.create(e.sets[which], j.rgb != nullptr);
            const float rgbScale = j.rgbWhite > j.black ? (j.white - j.black) / (j.rgbWhite - j.black) : 1.0f;
            const int sy = j.order >> 1 & 1, sx = j.order & 1;  // GRBG: one block right, GBRG: one block down
            // Gain-corrected samples fall between the sensor's codes: finer codes for the network.
            const int fine = std::max(1, int(65535 / j.white));
            const float black = j.black * fine, white = j.white * fine;
            NetPush net{kCells, kCells, black, 1 / (white - black), j.block, (sy * j.block) * 16 + sx * j.block, r.noiseA * j.noiseScale, r.noiseB * j.noiseScale, {r.gainR, 1, r.gainB, 1}};
            PickPush pick{0, 0, kHalo, kHalo, black, white - black, j.outBlack, j.outWhite - j.outBlack, net.off, sy * 2 + sx, j.rgb ? 1 : 0, rgbScale, {r.gainR, 1, r.gainB, 1}};
            ViewMap views;
            if (j.block == 2 && j.views) {
                std::vector<int> all(static_cast<size_t>(j.width));
                for (int x = 0; x < j.width; ++x) all[x] = x;
                views = measureViews(j.width, j.height, j.order == 1 || j.order == 2, r.noiseA, r.noiseB, [&] { return BalancedRows(j, all, r); });
                r.reversed = float(std::count_if(views.score.begin(), views.score.end(), [](float s) { return s < -kViewLimit; })) / views.score.size();
            }
            std::vector<int> col(kWin);
            std::vector<float> window(size_t(kWin) * kWin);
            auto* staging = static_cast<uint16_t*>(f.in.p);
            const auto* result = static_cast<const uint16_t*>(f.out.p);
            const auto* colour = static_cast<const uint32_t*>(f.colour.p);
            bool first = true;
            for (int y0 = 0; y0 < j.height; y0 += kCore) for (int x0 = 0; x0 < j.width; x0 += kCore) {
                for (int x = 0; x < kWin; ++x) col[x] = wrap(x0 - kHalo + x, j.width, P);
                constexpr int kRows = 16;
                parallelRows(kWin / kRows, [&](int part) {
                    BalancedRows read(j, col, r);
                    for (int y = part * kRows; y < (part + 1) * kRows; ++y) read(wrap(y0 - kHalo + y, j.height, P), window.data() + size_t(y) * kWin);
                });
                if (views.cols) turnBlocks(views, window.data(), kWin, (x0 - kHalo) / 2, (y0 - kHalo) / 2);
                const BalancedRows balance(j, col, r);
                parallelRows(kWin / 16, [&](int part) {  // the upload buffer may be uncached: only written, never read
                    for (int y = part * 16; y < (part + 1) * 16; ++y) {
                        const float* s = window.data() + size_t(y) * kWin; uint16_t* t = staging + size_t(y) * kWin;
                        const float* g = balance.g[(y0 + y) / j.block & 1];  // kHalo is a multiple of the period
                        const float scale[2] = {(white - black) / g[0], (white - black) / g[1]};
                        for (int x = 0; x < kWin; ++x) t[x] = s[x] >= kClipped ? uint16_t(white) : uint16_t(std::clamp(black + s[x] * scale[(x0 + x) / j.block & 1], 0.0f, white - 1) + .5f);
                    }
                });
                pick.w = std::min(kCore, j.width - x0) / scale; pick.h = std::min(kCore, j.height - y0) / scale;
                f.run(e.sets[which], net, pick, first);
                first = false;
                for (int y = 0; j.rgb && y < pick.h; ++y)
                    std::memcpy(j.rgb + size_t(y0 / scale + y) * outW + x0 / scale, colour + size_t(y) * ((pick.w + 1) / 2 * 2), size_t(pick.w) * 4);
                for (int y = 0; y < pick.h; ++y)
                    std::memcpy(dst + size_t(y0 / scale + y) * outW + x0 / scale, result + size_t(y) * ((pick.w + 1) / 2 * 2), size_t(pick.w) * 2);
            }
        } catch (...) {
            delete gEngine; gEngine = nullptr;  // lost device or half-built engine: start clean next time
            throw;
        }
        if (inPlace) std::memcpy(j.dst, own.data(), own.size() * 2);
    } catch (const std::exception& error) {
        std::snprintf(r.error, sizeof(r.error), "%s", error.what());
        return false;
    }
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace hgfu
