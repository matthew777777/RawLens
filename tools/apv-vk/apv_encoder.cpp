// SPDX-License-Identifier: Apache-2.0
// APV 422-10 Vulkan compute encoder library. Passes per frame:
//   dct_quant (per plane) -> entropy_count (per tile/comp job) -> layout ->
//   entropy_zero (targeted clears) -> entropy_write (per block + tile headers).
// The output buffer is frame() after frame_header(); the host prepends the
// AU/PBU/frame headers (RFC 9924 Appendix A raw bitstream unit).
#define APV_NO_MAIN
#include "apv_ref.cpp"
#include "apv_encoder.h"

#include <vulkan/vulkan.h>
#include <chrono>

namespace apv {
namespace {

#define VKCHECK(x)                                                                \
    do {                                                                          \
        VkResult r_ = (x);                                                        \
        if (r_ != VK_SUCCESS) { if (err) *err = std::string(#x) + " -> " + std::to_string(r_); return false; } \
    } while (0)

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; void* p = nullptr; VkDeviceSize size = 0; };

class VkEncoder final : public Encoder {
public:
    ~VkEncoder() override { destroy(); }

    bool init(const EncoderConfig& cfg, std::string* err) {
        cfg_ = cfg;
        if (cfg.width <= 0 || cfg.height <= 0 || (cfg.width & 1)) { *err = "bad size"; return false; }
        if (cfg.p010 && (cfg.width % 16) != 0) { *err = "P010 input needs width % 16 == 0"; return false; }
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_1;
        app.pApplicationName = "apv-vk";
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
#ifdef __APPLE__
        const char* iext[] = {VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME};
        ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = iext;
#endif
        VKCHECK(vkCreateInstance(&ici, nullptr, &inst_));
        uint32_t n = 1;
        VkResult er = vkEnumeratePhysicalDevices(inst_, &n, &pd_);
        if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || n == 0) { *err = "no Vulkan device"; return false; }
        vkGetPhysicalDeviceProperties(pd_, &props_);
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd_, &nq, qfp.data());
        qf_ = ~0u;
        for (uint32_t i = 0; i < nq && qf_ == ~0u; ++i)
            if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) qf_ = i;
        if (qf_ == ~0u) { *err = "no compute queue"; return false; }
        timestamps_ = qfp[qf_].timestampValidBits > 0;
        float prio = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qf_; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
#ifdef __APPLE__
        const char* dext[] = {"VK_KHR_portability_subset"};
        dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = dext;
#endif
        VKCHECK(vkCreateDevice(pd_, &dci, nullptr, &dev_));
        vkGetDeviceQueue(dev_, qf_, 0, &queue_);

        g_ = makeGrid(cfg.width, cfg.height);
        pw_ = g_.wMbs * 16; ph_ = g_.hMbs * 16;
        numTiles_ = g_.cols * g_.rows; numJobs_ = numTiles_ * 3;
        jobBase_.assign(numJobs_ + 1, 0);
        totalBlocks_ = 0;
        for (int t = 0; t < numTiles_; ++t) {
            int mbw = std::min(g_.tw, g_.wMbs - (t % g_.cols) * g_.tw);
            int mbh = std::min(g_.th, g_.hMbs - (t / g_.cols) * g_.th);
            for (int c = 0; c < 3; ++c) { jobBase_[t * 3 + c] = totalBlocks_; totalBlocks_ += mbw * mbh * (c == 0 ? 4 : 2); }
        }
        jobBase_[numJobs_] = totalBlocks_;
        // Planar input: padded Y + 2 half-width chroma planes. P010: tight frame.
        strideY_ = pw_ / 2; strideC_ = pw_ / 4;  // uint words
        offCb_ = strideY_ * ph_; offCr_ = offCb_ + strideC_ * ph_;
        const uint64_t planarWords = uint64_t(offCr_) + uint64_t(strideC_) * ph_;
        const uint64_t p010Bytes = uint64_t(cfg.width) * 2 * cfg.height +
            uint64_t(cfg.width) * 2 * (cfg.chroma422 ? cfg.height : (cfg.height + 1) / 2);
        const uint64_t srcBytes = cfg.p010 ? (p010Bytes + 15) / 16 * 16 : planarWords * 4;
        capWords_ = uint32_t(planarWords + 1024);  // >= 16-bit raw 4:2:2 size; overflow detected
        // Intermediates stay GPU-only: on Adreno, host-cached memory is
        // IO-coherent (snooped) and slower for the GPU.
        if (!makeBuf(srcBytes, &src_, err, MEM_UPLOAD) || !makeBuf(uint64_t(totalBlocks_) * 128, &lvl_, err, MEM_GPU) ||
            !makeBuf(uint64_t(capWords_) * 4, &out_, err, MEM_READBACK) ||
            !makeBuf(jobBase_.size() * 4ull, &jobBaseBuf_, err, MEM_UPLOAD) ||
            !makeBuf(uint64_t(totalBlocks_) * 16, &meta_, err, MEM_GPU) ||
            !makeBuf(uint64_t(numJobs_) * 8, &jobs_, err, MEM_GPU) ||
            !makeBuf(4 * (1 + 512), &info_, err, MEM_READBACK) ||
            !makeBuf(uint64_t(totalBlocks_) * 8, &mask_, err, MEM_GPU))
            return false;
        memcpy(jobBaseBuf_.p, jobBase_.data(), jobBase_.size() * 4);
        return buildPipelines(err) && recordCommands(err);
    }

    void uploadPlanar(const uint16_t* y, const uint16_t* cb, const uint16_t* cr) override {
        uint16_t* d = static_cast<uint16_t*>(src_.p);
        memcpy(d, y, size_t(pw_) * ph_ * 2);
        memcpy(d + size_t(offCb_) * 2, cb, size_t(pw_ / 2) * ph_ * 2);
        memcpy(d + size_t(offCr_) * 2, cr, size_t(pw_ / 2) * ph_ * 2);
    }

    void uploadP010(const uint8_t* y, size_t yStride, const uint8_t* uv, size_t uvStride) override {
        uint8_t* d = static_cast<uint8_t*>(src_.p);
        const size_t row = size_t(cfg_.width) * 2;
        if (yStride == row) memcpy(d, y, row * cfg_.height);
        else for (int r = 0; r < cfg_.height; ++r) memcpy(d + r * row, y + r * yStride, row);
        d += row * cfg_.height;
        const int ch = cfg_.chroma422 ? cfg_.height : (cfg_.height + 1) / 2;
        if (uvStride == row) memcpy(d, uv, row * ch);
        else for (int r = 0; r < ch; ++r) memcpy(d + r * row, uv + r * uvStride, row);
    }

    bool encode(int qp, std::vector<uint8_t>& out, EncodeTimes* t, std::string* err) override {
        if (qp < 0 || qp > 63) { if (err) *err = "qp out of range"; return false; }
        if (qp != recordedQp_ && !recordCommands(err, qp)) return false;
        auto t0 = std::chrono::steady_clock::now();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb_;
        VKCHECK(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE));
        VKCHECK(vkQueueWaitIdle(queue_));
        if (t) {
            t->wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            t->gpuMs = 0;
            uint64_t ts[2];
            if (timestamps_ && vkGetQueryPoolResults(dev_, qpool_, 0, 2, sizeof ts, ts, 8,
                                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
                t->gpuMs = (ts[1] - ts[0]) * props_.limits.timestampPeriod * 1e-6;
        }
        const uint32_t bytes = static_cast<const uint32_t*>(info_.p)[0];
        if (bytes > capWords_ * 4u) { if (err) *err = "output overflow"; return false; }
        Frame422 dims;
        dims.w = cfg_.width; dims.h = cfg_.height; dims.pw = pw_; dims.ph = ph_;
        std::vector<uint8_t> frame = frameHeader(dims, g_);
        const uint8_t* o = static_cast<const uint8_t*>(out_.p);
        frame.insert(frame.end(), o, o + bytes);
        std::vector<uint8_t> au = wrapAu(frame);
        out.insert(out.end(), au.begin(), au.end());
        return true;
    }

    const char* deviceName() const override { return props_.deviceName; }

private:
    enum MemUse { MEM_READBACK, MEM_UPLOAD, MEM_GPU };
    bool makeBuf(VkDeviceSize size, Buf* r, std::string* err, MemUse use) {
        r->size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VKCHECK(vkCreateBuffer(dev_, &bi, nullptr, &r->b));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev_, r->b, &mr);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd_, &mp);
        const uint32_t HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       CA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT, DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        // {want, avoid}: readback = cached (fast CPU reads of the bitstream);
        // upload = write-combined uncached; GPU = device-local, not host-visible.
        struct Pref { uint32_t want, avoid; };
        const Pref rb[] = {{HV | HC | CA, 0}, {HV | HC, 0}};
        const Pref up[] = {{HV | HC | DL, CA}, {HV | HC, CA}, {HV | HC, 0}};
        const Pref gp[] = {{DL, HV}, {DL, 0}, {HV | HC, 0}};
        const Pref* prefs = use == MEM_READBACK ? rb : use == MEM_UPLOAD ? up : gp;
        const int np = use == MEM_READBACK ? 2 : 3;
        uint32_t idx = ~0u;
        for (int k = 0; k < np && idx == ~0u; ++k)
            for (uint32_t i = 0; i < mp.memoryTypeCount && idx == ~0u; ++i) {
                const uint32_t f = mp.memoryTypes[i].propertyFlags;
                if ((mr.memoryTypeBits & (1u << i)) && (f & prefs[k].want) == prefs[k].want && !(f & prefs[k].avoid)) idx = i;
            }
        if (idx == ~0u) { if (err) *err = "no suitable memory type"; return false; }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size; ai.memoryTypeIndex = idx;
        VKCHECK(vkAllocateMemory(dev_, &ai, nullptr, &r->m));
        VKCHECK(vkBindBufferMemory(dev_, r->b, r->m, 0));
        if (mp.memoryTypes[idx].propertyFlags & HV) VKCHECK(vkMapMemory(dev_, r->m, 0, size, 0, &r->p));
        else if (use != MEM_GPU) { if (err) *err = "buffer not host-visible"; return false; }
        return true;
    }

    bool buildPipelines(std::string* err) {
        const int NB = 8;
        VkDescriptorSetLayoutBinding binds[NB];
        for (int i = 0; i < NB; ++i)
            binds[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = NB; dl.pBindings = binds;
        VKCHECK(vkCreateDescriptorSetLayout(dev_, &dl, nullptr, &dsl_));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1; pl.pSetLayouts = &dsl_; pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pcr;
        VKCHECK(vkCreatePipelineLayout(dev_, &pl, nullptr, &layout_));
        for (int i = 0; i < kShaderCount; ++i) {
            if (!cfg_.spv[i] || cfg_.spvBytes[i] == 0 || cfg_.spvBytes[i] % 4) { if (err) *err = "missing SPIR-V"; return false; }
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = cfg_.spvBytes[i]; smi.pCode = cfg_.spv[i];
            VkShaderModule m;
            VKCHECK(vkCreateShaderModule(dev_, &smi, nullptr, &m));
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = m; ci.stage.pName = "main";
            ci.layout = layout_;
            VkResult r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &pipes_[i]);
            vkDestroyShaderModule(dev_, m, nullptr);
            VKCHECK(r);
        }
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NB};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VKCHECK(vkCreateDescriptorPool(dev_, &dpi, nullptr, &pool_));
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = pool_; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl_;
        VKCHECK(vkAllocateDescriptorSets(dev_, &dai, &set_));
        Buf* bufs[NB] = {&src_, &lvl_, &out_, &jobBaseBuf_, &meta_, &jobs_, &info_, &mask_};
        VkDescriptorBufferInfo dbi[NB];
        VkWriteDescriptorSet wr[NB];
        for (int i = 0; i < NB; ++i) {
            dbi[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE};
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstSet = set_; wr[i].dstBinding = i; wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(dev_, NB, wr, 0, nullptr);
        if (timestamps_) {
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2;
            VKCHECK(vkCreateQueryPool(dev_, &qpi, nullptr, &qpool_));
        }
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = qf_; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VKCHECK(vkCreateCommandPool(dev_, &cpi, nullptr, &cpool_));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = cpool_; cai.commandBufferCount = 1;
        VKCHECK(vkAllocateCommandBuffers(dev_, &cai, &cb_));
        return true;
    }

    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    bool recordCommands(std::string* err, int qp = 30) {
        VKCHECK(vkResetCommandBuffer(cb_, 0));
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkBeginCommandBuffer(cb_, &cbi));
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT; hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb,
                             0, nullptr, 0, nullptr);
        if (timestamps_) {
            vkCmdResetQueryPool(cb_, qpool_, 0, 2);
            vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool_, 0);
        }
        vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[kDct]);
        const uint32_t row4 = uint32_t(cfg_.width) * 2 / 16;  // P010 row in uvec4
        for (int c = 0; c < 3; ++c) {
            uint32_t bxs = c == 0 ? pw_ / 8 : pw_ / 16, nb = bxs * (ph_ / 8);
            uint32_t pc[15] = {(c == 0 ? strideY_ : strideC_) / 4, (c == 0 ? 0u : c == 1 ? offCb_ : offCr_) / 4,
                               bxs, nb, uint32_t(kQuantScale[qp % 6]), uint32_t(16 + qp / 6), uint32_t(c),
                               uint32_t(g_.tw), uint32_t(g_.th), uint32_t(g_.wMbs), uint32_t(g_.cols),
                               row4, row4, row4 * uint32_t(cfg_.height), uint32_t(cfg_.height)};
            vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
            vkCmdDispatch(cb_, (nb + 15) / 16, 1, 1);
        }
        barrier();
        uint32_t pe[6] = {uint32_t(numJobs_), totalBlocks_, capWords_, uint32_t(qp), uint32_t(qp), uint32_t(qp)};
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[kCount]);
        vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pe, pe);
        vkCmdDispatch(cb_, numJobs_, 1, 1);
        barrier();
        uint32_t pl1 = uint32_t(numTiles_);
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[kLayout]);
        vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pl1);
        vkCmdDispatch(cb_, 1, 1, 1);
        barrier();
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[kZero]);
        vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pe, pe);
        vkCmdDispatch(cb_, (totalBlocks_ + 63) / 64, 1, 1);
        barrier();
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[kWrite]);
        vkCmdPushConstants(cb_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pe, pe);
        vkCmdDispatch(cb_, (totalBlocks_ + 63) / 64, 1, 1);
        VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb,
                             0, nullptr, 0, nullptr);
        if (timestamps_) vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, 1);
        VKCHECK(vkEndCommandBuffer(cb_));
        recordedQp_ = qp;
        return true;
    }

    void destroy() {
        if (dev_) {
            vkDeviceWaitIdle(dev_);
            Buf* bufs[] = {&src_, &lvl_, &out_, &jobBaseBuf_, &meta_, &jobs_, &info_, &mask_};
            for (Buf* b : bufs) {
                if (b->b) vkDestroyBuffer(dev_, b->b, nullptr);
                if (b->m) vkFreeMemory(dev_, b->m, nullptr);
            }
            for (VkPipeline p : pipes_) if (p) vkDestroyPipeline(dev_, p, nullptr);
            if (qpool_) vkDestroyQueryPool(dev_, qpool_, nullptr);
            if (cpool_) vkDestroyCommandPool(dev_, cpool_, nullptr);
            if (pool_) vkDestroyDescriptorPool(dev_, pool_, nullptr);
            if (layout_) vkDestroyPipelineLayout(dev_, layout_, nullptr);
            if (dsl_) vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
            vkDestroyDevice(dev_, nullptr);
        }
        if (inst_) vkDestroyInstance(inst_, nullptr);
        dev_ = VK_NULL_HANDLE; inst_ = VK_NULL_HANDLE;
    }

    EncoderConfig cfg_;
    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice pd_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qf_ = 0;
    bool timestamps_ = false;
    TileGrid g_{};
    int pw_ = 0, ph_ = 0, numTiles_ = 0, numJobs_ = 0;
    uint32_t totalBlocks_ = 0, strideY_ = 0, strideC_ = 0, offCb_ = 0, offCr_ = 0, capWords_ = 0;
    std::vector<uint32_t> jobBase_;
    Buf src_, lvl_, out_, jobBaseBuf_, meta_, jobs_, info_, mask_;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipes_[kShaderCount] = {};
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    VkCommandPool cpool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    int recordedQp_ = -1;
};

}  // namespace

Encoder* Encoder::create(const EncoderConfig& cfg, std::string* err) {
    auto* e = new VkEncoder();
    std::string local;
    if (!e->init(cfg, err ? err : &local)) { delete e; return nullptr; }
    return e;
}

std::string selfCheckP010(const uint16_t* p010, int w, int h, int qp, const std::vector<uint8_t>& gpuAu, bool chroma422,
                          bool* match) {
    Frame422 f = loadP010(p010, w, h, chroma422);
    const int q[3] = {qp, qp, qp};
    TileGrid g = makeGrid(w, h);
    std::vector<uint8_t> cpu = wrapAu(encodeFrame(f, g, q, nullptr));
    auto stat = [](const std::vector<uint16_t>& v, double* mean, int* mn, int* mx) {
        double s = 0; *mn = 1 << 30; *mx = -1;
        for (uint16_t x : v) { s += x; if (x < *mn) *mn = x; if (x > *mx) *mx = x; }
        *mean = v.empty() ? 0 : s / double(v.size());
    };
    double my, mcb, mcr; int y0, y1, b0, b1, r0, r1;
    stat(f.y, &my, &y0, &y1); stat(f.cb, &mcb, &b0, &b1); stat(f.cr, &mcr, &r0, &r1);
    size_t zeros = 0;
    for (uint8_t b : gpuAu) zeros += b == 0;
    size_t diff = 0, n = std::min(cpu.size(), gpuAu.size());
    while (diff < n && cpu[diff] == gpuAu[diff]) ++diff;
    const bool ok = cpu.size() == gpuAu.size() && diff == n;
    if (match) *match = ok;
    char buf[512];
    int len = snprintf(buf, sizeof buf,
                       "%s gpu=%zuB cpu=%zuB zeroBytes=%.1f%% | input Y mean %.0f [%d..%d] Cb %.0f [%d..%d] Cr %.0f [%d..%d] (10-bit, 512 = grey)",
                       ok ? "MATCH" : "MISMATCH", gpuAu.size(), cpu.size(),
                       gpuAu.empty() ? 0.0 : 100.0 * zeros / gpuAu.size(), my, y0, y1, mcb, b0, b1, mcr, r0, r1);
    if (!ok && len > 0 && size_t(len) < sizeof buf) {
        // AU header 16 B + frame header; report the byte and neighbours
        snprintf(buf + len, sizeof buf - len, " | first diff at byte %zu: gpu %02x %02x %02x %02x cpu %02x %02x %02x %02x",
                 diff, diff < gpuAu.size() ? gpuAu[diff] : 0, diff + 1 < gpuAu.size() ? gpuAu[diff + 1] : 0,
                 diff + 2 < gpuAu.size() ? gpuAu[diff + 2] : 0, diff + 3 < gpuAu.size() ? gpuAu[diff + 3] : 0,
                 diff < cpu.size() ? cpu[diff] : 0, diff + 1 < cpu.size() ? cpu[diff + 1] : 0,
                 diff + 2 < cpu.size() ? cpu[diff + 2] : 0, diff + 3 < cpu.size() ? cpu[diff + 3] : 0);
    }
    return buf;
}

std::vector<uint8_t> apvDecoderConfig(int width, int height) {
    std::vector<uint8_t> c = {1, 1, 1, 1,  // version, entries, pbu_type 1, frame_info count
                              1,           // color_description_present 0, capture_time_distance_ignored 1
                              33, 180, 0};  // profile 422-10, level_idc 180, band 0
    for (int s = 24; s >= 0; s -= 8) c.push_back(uint8_t(uint32_t(width) >> s));
    for (int s = 24; s >= 0; s -= 8) c.push_back(uint8_t(uint32_t(height) >> s));
    c.push_back(0x22);  // chroma_format_idc 2, bit_depth_minus8 2
    c.push_back(0);     // capture_time_distance
    return c;
}

}  // namespace apv
