// SPDX-License-Identifier: Apache-2.0
#include "compute.hpp"
#include "memguard.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "fatal.hpp"
#include <fstream>

namespace mfsrv2 {

std::vector<uint32_t> readSpv(const std::string& path) {
    if (const SpvEntry* e = embeddedSpv()) {
        const size_t a = path.find_last_of('/') + 1;           // npos + 1 = 0
        const std::string n = path.substr(a, path.rfind('.') - a);
        for (; e->name; ++e) if (n == e->name) return {e->words, e->words + e->count};
        fatal(134, "no built-in shader %s", n.c_str());
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fatal(134, "cannot open %s", path.c_str());
    size_t n = (size_t)in.tellg();
    std::vector<uint32_t> words((n + 3) / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(words.data()), (std::streamsize)n);
    return words;
}

// ---------------------------------------------------------------- Buffer
Buffer::Buffer(Context& ctx, size_t bytes, const char* name, bool cpuReads) : ctx_(ctx), bytes_(bytes), name_(name) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes ? bytes : 4;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    MFSRV2_VK(vkCreateBuffer(ctx.device(), &bi, nullptr, &buf_));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx.device(), buf_, &mr);
    // Prefer device-local + host-visible (unified memory), then host-visible coherent, then
    // device-local with staging.
    // cpuReads: CPU-cached memory. Mali offers it only without coherence, so upload / download / Pixels sync the ranges they touch.
    uint32_t t = cpuReads ? ctx.findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : UINT32_MAX;
    if (t == UINT32_MAX) t = ctx.findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (t == UINT32_MAX)
        t = ctx.findMemoryType(mr.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    bool hostVisible = t != UINT32_MAX;
    if (!hostVisible) t = ctx.findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    // a type the CPU can write is mapped for good, also where a texture shares the chunk
    block_ = ctx.memory().take(mr, t, ctx.hostVisible(t), name);
    MFSRV2_VK(vkBindBufferMemory(ctx.device(), buf_, block_.chunk->mem, block_.offset));
    if (hostVisible) mapped_ = block_.host(), coherent_ = ctx.hostCoherent(t);
}

Buffer::~Buffer() {
    if (ctx_.dead) return;
    vkDestroyBuffer(ctx_.device(), buf_, nullptr);
    ctx_.memory().give(block_);
}

// Ranges are whole pages: the pool places every block on a page of its own, and no device asks for more than that.
void Buffer::sync(size_t offset, size_t bytes, bool read) const {
    if (!mapped_ || coherent_ || !bytes) return;
    constexpr uint64_t kPage = 4096;
    VkMappedMemoryRange m{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    m.memory = block_.chunk->mem;
    const uint64_t a = (block_.offset + offset) / kPage * kPage, e = std::min((block_.offset + offset + bytes + kPage - 1) / kPage * kPage, block_.chunk->size);
    m.offset = a, m.size = e == block_.chunk->size ? VK_WHOLE_SIZE : e - a;
    if (read) MFSRV2_VK(vkInvalidateMappedMemoryRanges(ctx_.device(), 1, &m));
    else MFSRV2_VK(vkFlushMappedMemoryRanges(ctx_.device(), 1, &m));
}

void Buffer::upload(const void* src, size_t bytes, size_t offset) {
    if (mapped_) { std::memcpy(static_cast<char*>(mapped_) + offset, src, bytes), wrote(offset, bytes); return; }
    staged(const_cast<void*>(src), bytes, offset, true);
}

void Buffer::download(void* dst, size_t bytes, size_t offset) {
    if (mapped_) { willRead(offset, bytes), std::memcpy(dst, static_cast<char*>(mapped_) + offset, bytes); return; }
    staged(dst, bytes, offset, false);
}

void Buffer::fillZero() {
    if (mapped_) { std::memset(mapped_, 0, bytes_), wrote(0, bytes_); return; }
    std::vector<char> z(bytes_, 0);
    staged(z.data(), bytes_, 0, true);
}

void Buffer::staged(void* host, size_t bytes, size_t offset, bool up) {
    Buffer stage(ctx_, bytes, "staging");
    if (!stage.mapped_) fatal(134, "no host-visible memory for staging");
    if (up) std::memcpy(stage.mapped_, host, bytes);
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = ctx_.commandPool();
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    MFSRV2_VK(vkAllocateCommandBuffers(ctx_.device(), &ai, &cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy c{up ? 0 : offset, up ? offset : 0, bytes};
    if (up) vkCmdCopyBuffer(cmd, stage.buf_, buf_, 1, &c);
    else vkCmdCopyBuffer(cmd, buf_, stage.buf_, 1, &c);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    MFSRV2_VK(vkQueueSubmit(ctx_.queue(), 1, &si, VK_NULL_HANDLE));
    vkQueueWaitIdle(ctx_.queue());
    vkFreeCommandBuffers(ctx_.device(), ctx_.commandPool(), 1, &cmd);
    if (!up) std::memcpy(host, stage.mapped_, bytes);
}

// ---------------------------------------------------------------- Image
// The layout changes of the images made since the last submission, submitted ahead of it. The command buffer goes with the context's pool.
static void prepareImages(Context& ctx) {
    if (ctx.newImages.empty()) return;
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = ctx.commandPool();
    ca.commandBufferCount = 1;
    VkCommandBuffer cmd;
    MFSRV2_VK(vkAllocateCommandBuffers(ctx.device(), &ca, &cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, (uint32_t)ctx.newImages.size(), ctx.newImages.data());
    vkEndCommandBuffer(cmd);
    ctx.newImages.clear();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    MFSRV2_VK(vkQueueSubmit(ctx.queue(), 1, &si, VK_NULL_HANDLE));
}

Image::Image(Context& ctx, uint32_t w, uint32_t h, VkFormat format, const char* name, uint32_t layers) : ctx_(ctx), w_(w), h_(h) {
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = layers;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    // Adreno keeps images compressed; on the 660 (device ids 0x06......: the 600 series) a pass then reads stale texels in spite of the barrier: wrong motion, NaN pictures (D146).
    // An image whose format may be reinterpreted is not compressed. No slower on the 650 and 660; the 740 seemed slower and does not need it.
    if (ctx.caps().vendorId == 0x5143 && ctx.caps().deviceId >> 24 == 6) ii.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    if ((format == VK_FORMAT_R16_UNORM && ctx.caps().blockMatchR16) || (format == VK_FORMAT_R8_UNORM && ctx.caps().blockMatch8))
        ii.usage |= VK_IMAGE_USAGE_SAMPLE_BLOCK_MATCH_BIT_QCOM;   // fa_match_qcom reads these in the texture unit
    MFSRV2_VK(vkCreateImage(ctx.device(), &ii, nullptr, &img_));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(ctx.device(), img_, &mr);
    const uint32_t t = ctx.findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    block_ = ctx.memory().take(mr, t, ctx.hostVisible(t), name);
    MFSRV2_VK(vkBindImageMemory(ctx.device(), img_, block_.chunk->mem, block_.offset));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img_;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    for (uint32_t l = 0; l < layers && layers > 1; ++l) {
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, l, 1};
        layerViews_.emplace_back();
        MFSRV2_VK(vkCreateImageView(ctx.device(), &vi, nullptr, &layerViews_.back()));
    }
    if (layers > 1) vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    MFSRV2_VK(vkCreateImageView(ctx.device(), &vi, nullptr, &view_));
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;            // of whatever used this memory before
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img_;
    b.subresourceRange = vi.subresourceRange;
    ctx.newImages.push_back(b);                              // goes to the GPU with the next submission; one of its own took 1-3 ms, more next to a busy GPU
}

Image::~Image() {
    if (ctx_.dead) return;
    auto& fresh = ctx_.newImages;
    fresh.erase(std::remove_if(fresh.begin(), fresh.end(), [&](const VkImageMemoryBarrier& b) { return b.image == img_; }), fresh.end());
    vkDestroyImageView(ctx_.device(), view_, nullptr);
    for (auto v : layerViews_) vkDestroyImageView(ctx_.device(), v, nullptr);
    vkDestroyImage(ctx_.device(), img_, nullptr);
    ctx_.memory().give(block_);
}

// ---------------------------------------------------------------- Pipeline
Pipeline::Pipeline(Context& ctx, const std::string& spvPath, uint32_t bindings, uint32_t pushBytes,
                   const std::map<uint32_t, int32_t>& spec, const std::vector<VkDescriptorType>& types)
    : ctx_(ctx), bindings_(bindings), push_(pushBytes) {
    auto slash = spvPath.find_last_of('/');
    name_ = slash == std::string::npos ? spvPath : spvPath.substr(slash + 1);
    auto words = readSpv(spvPath);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = words.size() * 4;
    mi.pCode = words.data();
    MFSRV2_VK(vkCreateShaderModule(ctx.device(), &mi, nullptr, &mod_));

    std::vector<VkDescriptorSetLayoutBinding> b(bindings);
    for (uint32_t i = 0; i < bindings; ++i) {
        b[i] = {};
        b[i].binding = i;
        b[i].descriptorType = types.empty() ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : types[i];
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = bindings;
    dl.pBindings = b.data();
    MFSRV2_VK(vkCreateDescriptorSetLayout(ctx.device(), &dl, nullptr, &dsl_));

    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &dsl_;
    pl.pushConstantRangeCount = pushBytes ? 1 : 0;
    pl.pPushConstantRanges = pushBytes ? &pr : nullptr;
    MFSRV2_VK(vkCreatePipelineLayout(ctx.device(), &pl, nullptr, &layout_));

    std::vector<VkSpecializationMapEntry> me;
    std::vector<int32_t> vals;
    for (auto& [id, v] : spec) {
        me.push_back({id, (uint32_t)(vals.size() * 4), 4});
        vals.push_back(v);
    }
    VkSpecializationInfo si{(uint32_t)me.size(), me.data(), vals.size() * 4, vals.data()};
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod_;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = me.empty() ? nullptr : &si;
    ci.layout = layout_;
    ci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;  // bands, see Sequence::dispatch
    MFSRV2_VK(vkCreateComputePipelines(ctx.device(), ctx.pipelineCache(), 1, &ci, nullptr, &pipe_));
}

Pipeline::~Pipeline() {
    if (ctx_.dead) return;
    vkDestroyPipeline(ctx_.device(), pipe_, nullptr);
    vkDestroyPipelineLayout(ctx_.device(), layout_, nullptr);
    vkDestroyDescriptorSetLayout(ctx_.device(), dsl_, nullptr);
    vkDestroyShaderModule(ctx_.device(), mod_, nullptr);
}

// ---------------------------------------------------------------- Sequence
Sequence::Sequence(Context& ctx, uint32_t maxDispatches, uint32_t maxScopes)
    : ctx_(ctx), maxScopes_(maxScopes) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = ctx.commandPool();
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    cmds_.emplace_back();
    MFSRV2_VK(vkAllocateCommandBuffers(ctx.device(), &ai, &cmds_[0]));
    VkDescriptorPoolSize ps[5] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, maxDispatches * 8}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxDispatches * 4},
                                  {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, maxDispatches * 8}, {VK_DESCRIPTOR_TYPE_SAMPLER, 64},
                                  {VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM, 128}};
    const uint32_t poolTypes = ctx.caps().blockMatchR16 || ctx.caps().blockMatch8 ? 5 : 3;
    for (int i = 0; i < 3; ++i) {
        VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sc.magFilter = sc.minFilter = i == 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sc.addressModeU = sc.addressModeV = sc.addressModeW = i == 2 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sc.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        MFSRV2_VK(vkCreateSampler(ctx.device(), &sc, nullptr, &samplers_[i]));
    }
    if (ctx.caps().blockMatchR16 || ctx.caps().blockMatch8) {   // QCOM block match: unnormalised texel coordinates, clamp to edge
        VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sc.flags = VK_SAMPLER_CREATE_IMAGE_PROCESSING_BIT_QCOM;
        sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
        sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sc.unnormalizedCoordinates = VK_TRUE;
        MFSRV2_VK(vkCreateSampler(ctx.device(), &sc, nullptr, &samplers_[3]));
    }
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = maxDispatches;
    pi.poolSizeCount = poolTypes;
    pi.pPoolSizes = ps;
    MFSRV2_VK(vkCreateDescriptorPool(ctx.device(), &pi, nullptr, &pool_));
    if (ctx.caps().timestampsCompute) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = maxScopes * 2;
        MFSRV2_VK(vkCreateQueryPool(ctx.device(), &qi, nullptr, &qpool_));
    }
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    MFSRV2_VK(vkCreateFence(ctx.device(), &fi, nullptr, &fence_));
}

Sequence::~Sequence() {
    if (ctx_.dead) return;
    vkDestroyFence(ctx_.device(), fence_, nullptr);
    for (auto s : samplers_) if (s) vkDestroySampler(ctx_.device(), s, nullptr);
    if (qpool_) vkDestroyQueryPool(ctx_.device(), qpool_, nullptr);
    vkDestroyDescriptorPool(ctx_.device(), pool_, nullptr);
    vkFreeCommandBuffers(ctx_.device(), ctx_.commandPool(), (uint32_t)cmds_.size(), cmds_.data());
}

void Sequence::begin() {
    MFSRV2_VK(vkResetDescriptorPool(ctx_.device(), pool_, 0));
    used_ = 0;
    open();
    costs_.clear();
    if (qpool_) vkCmdResetQueryPool(cmd_, qpool_, 0, maxScopes_ * 2);
    scopeNames_.clear();
    dispatches_ = 0;
}

void Sequence::open() {
    if (used_ == cmds_.size()) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = ctx_.commandPool();
        ai.commandBufferCount = 1;
        cmds_.emplace_back();
        MFSRV2_VK(vkAllocateCommandBuffers(ctx_.device(), &ai, &cmds_.back()));
    }
    cmd_ = cmds_[used_++];
    vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    MFSRV2_VK(vkBeginCommandBuffer(cmd_, &bi));
    pendingMs_ = 0;
}

// Barriers recorded later still cover this part: both are on one queue, and barriers work in submission order.
void Sequence::flush() {
    MFSRV2_VK(vkEndCommandBuffer(cmd_));
    prepareImages(ctx_);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    MFSRV2_VK(vkQueueSubmit(ctx_.queue(), 1, &si, VK_NULL_HANDLE));
    open();
}

void Sequence::dispatch(Pipeline& p, const std::vector<Res>& bufs, const void* push, uint32_t gx,
                        uint32_t gy, uint32_t gz) {
    if (bufs.size() != p.bindings()) fatal(134, "%s: %zu buffers for %u bindings", p.name().c_str(), bufs.size(), p.bindings());
    VkDescriptorSetLayout dsl = p.setLayout();
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet set;
    MFSRV2_VK(vkAllocateDescriptorSets(ctx_.device(), &ai, &set));
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkDescriptorImageInfo> images(bufs.size());
    std::vector<VkWriteDescriptorSet> w(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = set;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = bufs[i].type();
        if (bufs[i].img) {
            const auto k = bufs[i].kind;
            images[i] = {k == Res::kNearest ? samplers_[0] : k == Res::kLinear ? samplers_[1] : k == Res::kZeroBorder ? samplers_[2]
                         : k == Res::kBlockMatch || k == Res::kBmSampler ? samplers_[3] : VK_NULL_HANDLE,
                         k == Res::kBmSampler ? VK_NULL_HANDLE : bufs[i].img->view(bufs[i].layer), VK_IMAGE_LAYOUT_GENERAL};
            w[i].pImageInfo = &images[i];
            continue;
        }
        Buffer* b = bufs[i].buf;
        if (b->bytes() > ctx_.caps().maxStorageBufferRange) {  // some Adreno drivers: 128 MiB; past it reads are silently 0
            fatal(4, "%s: buffer \'%s\' of %zu MiB exceeds maxStorageBufferRange (%u MiB)", p.name().c_str(),
                         b->name().c_str(), b->bytes() >> 20, ctx_.caps().maxStorageBufferRange >> 20);
        }
        infos[i] = {b->handle(), 0, VK_WHOLE_SIZE};
        w[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(ctx_.device(), (uint32_t)w.size(), w.data(), 0, nullptr);
    auto bind = [&] {
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(), 0, 1, &set, 0, nullptr);
        if (p.pushBytes() && push) vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, p.pushBytes(), push);
    };
    if (openScope_ >= 0 && (size_t)openScope_ < costs_.size()) costs_[(size_t)openScope_] = {&p, (double)gx * gy * gz, costs_[(size_t)openScope_].dispatches + 1};
    const double slice = ctx_.sliceMs();
    if (slice <= 0) {
        bind();
        vkCmdDispatch(cmd_, gx, gy, gz);
    } else {
        // unknown cost: 2 us per workgroup, on the safe side for every shader here on a mid-range phone
        const double rowMs = (p.nsPerGroup > 0 ? p.nsPerGroup : 2000.0) * gx * gz * 1e-6;
        bool bound = false;
        for (uint32_t y = 0; y < gy;) {
            if (pendingMs_ > 0 && pendingMs_ + rowMs > slice) flush(), bound = false;
            const uint32_t n = std::min<uint32_t>(gy - y, (uint32_t)std::max(1.0, (slice - pendingMs_) / std::max(rowMs, 1e-9)));
            if (!bound) bind(), bound = true;
            vkCmdDispatchBase(cmd_, 0, y, 0, gx, n, gz);
            y += n, pendingMs_ += rowMs * n;
        }
    }
    ++dispatches_;
}

void Sequence::barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &mb, 0, nullptr, 0, nullptr);
}

void Sequence::beginScope(const std::string& name) {
    if (!qpool_ || scopeNames_.size() >= maxScopes_) return;
    openScope_ = (int)scopeNames_.size();
    scopeNames_.push_back(name);
    costs_.push_back({nullptr, 0, 0});
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, 2 * openScope_);
}

void Sequence::endScope() {
    if (!qpool_ || openScope_ < 0) return;
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, 2 * openScope_ + 1);
    openScope_ = -1;
}

void Sequence::end() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    MFSRV2_VK(vkEndCommandBuffer(cmd_));
}

double Sequence::submitAndWait() { return submit(), wait(); }

void Sequence::submit() {
    submitted_ = std::chrono::steady_clock::now();
    prepareImages(ctx_);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    MFSRV2_VK(vkResetFences(ctx_.device(), 1, &fence_));
    MFSRV2_VK(vkQueueSubmit(ctx_.queue(), 1, &si, fence_));
}

bool Sequence::finished() const {
    const VkResult r = vkGetFenceStatus(ctx_.device(), fence_);
    if (r == VK_NOT_READY && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submitted_).count() > Context::kStuckMs) stuck(VK_TIMEOUT);
    if (r != VK_SUCCESS && r != VK_NOT_READY) stuck(r);
    return r == VK_SUCCESS;
}

void Sequence::stuck(VkResult r) const {
    ctx_.dead = true;
    std::string at;
    if (qpool_ && !scopeNames_.empty()) {
        std::vector<uint64_t> t(scopeNames_.size() * 4);     // value, available
        vkGetQueryPoolResults(ctx_.device(), qpool_, 0, (uint32_t)scopeNames_.size() * 2, t.size() * 8, t.data(), 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        for (size_t i = 0; i < scopeNames_.size() && at.empty(); ++i)
            if (!t[4 * i + 3]) at = scopeNames_[i] + (t[4 * i + 1] ? " (started)" : " (not started)");
        if (at.empty()) at = "after " + scopeNames_.back();
    }
    fatal(4, "GPU %s after %.1f s: %u passes, %s", r == VK_ERROR_DEVICE_LOST ? "lost" : r == VK_TIMEOUT ? "stuck" : "error",
          std::chrono::duration<double>(std::chrono::steady_clock::now() - submitted_).count(), dispatches_, at.empty() ? "place unknown" : at.c_str());
}

double Sequence::wait() {
    const auto t0 = submitted_;
    if (const VkResult r = vkWaitForFences(ctx_.device(), 1, &fence_, VK_TRUE, (uint64_t)(Context::kStuckMs * 1e6)); r != VK_SUCCESS) stuck(r);
    if (ctx_.sliceMs() > 0) {  // learn the cost of every pipeline that had a scope of its own; the lowest recent value, since a
        auto t = scopeTimes(); // scope also contains whatever else ran on the GPU in between
        for (size_t i = 0; i < t.size() && i < costs_.size(); ++i)
            if (const Cost& c = costs_[i]; c.p && c.dispatches == 1 && c.groups >= 64 && t[i].second > 0) {
                const double ns = t[i].second * 1e6 / c.groups;
                c.p->nsPerGroup = c.p->nsPerGroup > 0 ? std::min(c.p->nsPerGroup * 1.05, ns) : ns;
            }
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<std::pair<std::string, double>> Sequence::scopeTimes() const {
    std::vector<std::pair<std::string, double>> out;
    if (!qpool_ || scopeNames_.empty()) return out;
    std::vector<uint64_t> ts(scopeNames_.size() * 2);
    if (vkGetQueryPoolResults(ctx_.device(), qpool_, 0, (uint32_t)ts.size(), ts.size() * 8, ts.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
        return out;
    for (size_t i = 0; i < scopeNames_.size(); ++i)
        out.push_back({scopeNames_[i], (double)(ts[2 * i + 1] - ts[2 * i]) * ctx_.caps().timestampPeriodNs * 1e-6});
    return out;
}

}  // namespace mfsrv2
