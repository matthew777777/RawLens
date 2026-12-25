// SPDX-License-Identifier: Apache-2.0
// CineForm (CFHD) Vulkan compute encoder. Passes per frame:
//   wavelet x 9 (3 levels x 3 channels; barrier per level)
//   -> count (bits per 4096-coefficient chunk; codes the chunk in place of its
//      coefficients when it fits in 16 bits per coefficient)
//   -> scan (one workgroup: chunk offsets, band body sizes, sample size)
//   -> zero + lowpass (clear the chunk words; big-endian lowpass bands)
//   -> write (coded chunks shifted to their offsets; the rest coded here)
// Two submissions per frame: part A = wavelet level 1 (the only pass that
// reads the input), part B = the rest, queued back to back. The caller learns
// when A is done (onInputConsumed) and can recycle the input buffer while B
// still runs.
// The GPU writes the lowpass data and band bodies at their final positions
// in the sample; the host copies the sample out and writes the tag words
// around them (cfhd::writeHeaders, the same code the CPU reference uses).
#include "cfhd_encoder.h"

#ifdef __ANDROID__
#define VK_USE_PLATFORM_ANDROID_KHR 1
#include <android/hardware_buffer.h>
#endif
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstring>

#include "cfhd_ref.h"
#include "cfhd_tables.h"

namespace cfhd {
namespace {

#define VKCHECK(x)                                                                                        \
    do {                                                                                                  \
        VkResult r_ = (x);                                                                                \
        if (r_ != VK_SUCCESS) { if (err) *err = std::string(#x) + " -> " + std::to_string(r_); return false; } \
    } while (0)

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; void* p = nullptr; VkDeviceSize size = 0; };

enum { B_SRC, B_COEF, B_LL, B_TABLES, B_CHUNKS, B_BANDS, B_CHUNKBITS, B_CHUNKOFF, B_INFO, B_OUT, B_THREAD, NB };

class VkEncoder final : public Encoder {
public:
    ~VkEncoder() override { destroy(); }

    bool init(const EncoderConfig& cfg, std::string* err) {
        cfg_ = cfg;
        if (cfg.width < 48 || cfg.height < 48 || cfg.width % 16 || cfg.height % 8 || cfg.width > 65535 ||
            cfg.height > 65535) {
            *err = "size must be >= 48, width % 16 == 0, height % 8 == 0";
            return false;
        }
        if (!initDevice(err)) return false;
        planLayout();
        if (hardCapBytes_ > (1ull << 29)) { *err = "frame too large for 32-bit bit offsets"; return false; }
        if (!makeBuf(uint64_t(cfg.width) * cfg.height * 4, &bufs_[B_SRC], err, MEM_UPLOAD) ||
            !makeBuf(uint64_t(totalCoefs_) * 2 + 16, &bufs_[B_COEF], err, MEM_GPU) ||
            !makeBuf(uint64_t(llValues_) * 2, &bufs_[B_LL], err, MEM_GPU) ||
            !makeBuf((2048 + 2 * CFHD_RUN_LEN + kChunk + 1) * 4, &bufs_[B_TABLES], err, MEM_UPLOAD) ||
            !makeBuf(chunks_.size() * 4ull, &bufs_[B_CHUNKS], err, MEM_UPLOAD) ||
            !makeBuf(bands_.size() * 4ull, &bufs_[B_BANDS], err, MEM_UPLOAD) ||
            !makeBuf(uint64_t(numChunks_) * 4, &bufs_[B_CHUNKBITS], err, MEM_GPU) ||
            !makeBuf(uint64_t(numChunks_) * 4, &bufs_[B_CHUNKOFF], err, MEM_GPU) ||
            !makeBuf(32 * 4, &bufs_[B_INFO], err, MEM_READBACK) ||
            !makeBuf(capBytes_, &bufs_[B_OUT], err, MEM_READBACK) ||
            !makeBuf(uint64_t(numChunks_) * 256 * 4, &bufs_[B_THREAD], err, MEM_GPU))
            return false;
        uint32_t* tab = static_cast<uint32_t*>(bufs_[B_TABLES].p);
        memcpy(tab, kCfhdValue, sizeof kCfhdValue);
        for (int i = 0; i < CFHD_RUN_LEN; ++i) {
            tab[2048 + 2 * i] = uint32_t(kCfhdRun[i].size) | uint32_t(kCfhdRun[i].count) << 16;
            tab[2048 + 2 * i + 1] = kCfhdRun[i].bits;
        }
        // Bits of a zero run of n (cfhd_ref putRun's greedy split; entropy.comp RUN_BITS_AT).
        for (int n = 0; n <= kChunk; ++n) {
            uint32_t bits = 0;
            for (int r = n; r > 0;) {
                const int i = std::min(r, CFHD_RUN_LEN - 1);
                bits += kCfhdRun[i].size;
                r -= kCfhdRun[i].count;
            }
            tab[2048 + 2 * CFHD_RUN_LEN + n] = bits;
        }
        memcpy(bufs_[B_CHUNKS].p, chunks_.data(), chunks_.size() * 4);
        memcpy(bufs_[B_BANDS].p, bands_.data(), bands_.size() * 4);
        return buildPipelines(err) && recordAll(kQualityDefault, err);
    }

    void uploadPlanar(const uint16_t* y, const uint16_t* cb, const uint16_t* cr) override {
        active_ = -1;
        uint16_t* d = static_cast<uint16_t*>(bufs_[B_SRC].p);
        const size_t ny = size_t(cfg_.width) * cfg_.height, nc = ny / 2;
        memcpy(d, y, ny * 2);
        memcpy(d + ny, cb, nc * 2);
        memcpy(d + ny + nc, cr, nc * 2);
    }

    void uploadP210(const uint8_t* y, size_t yStride, const uint8_t* uv, size_t uvStride) override {
        active_ = -1;
        uint8_t* d = static_cast<uint8_t*>(bufs_[B_SRC].p);
        const size_t row = size_t(cfg_.width) * 2;
        for (int k = 0; k < 2; ++k) {
            const uint8_t* s = k ? uv : y;
            const size_t st = k ? uvStride : yStride;
            const int rows = k && cfg_.chroma420 ? cfg_.height / 2 : cfg_.height;
            if (st == row) memcpy(d, s, row * rows);
            else for (int r = 0; r < rows; ++r) memcpy(d + r * row, s + r * st, row);
            d += row * cfg_.height;
        }
    }

    int grows() const override { return grows_; }

    bool encode(int quality, std::vector<uint8_t>& out, EncodeTimes* t, std::string* err) override {
        size_t total = 0;
        if (!run(quality, t, &total, err)) return false;
        const size_t base = out.size();
        out.resize(base + total);
        if (!copyOut(quality, out.data() + base, total, err)) { out.resize(base); return false; }
        return true;
    }

    size_t maxSampleBytes() const override { return capBytes_; }

    bool encodeInto(int quality, uint8_t* dst, size_t cap, size_t* written, EncodeTimes* t, std::string* err) override {
        size_t total = 0;
        if (!run(quality, t, &total, err)) return false;
        if (total > cap) { if (err) *err = "output buffer too small"; return false; }
        if (!copyOut(quality, dst, total, err)) return false;
        *written = total;
        return true;
    }

#ifdef __ANDROID__
    bool useInputAhb(AHardwareBuffer* ahb, std::string* err) override {
        if (!ahbImport_ || !ahb) return false;
        for (int i = 0; i < int(imports_.size()); ++i)
            if (imports_[i].ahb == ahb) { active_ = i; return true; }
        if (imports_.size() >= kMaxImports) return false;
        Import im;
        if (!importAhb(ahb, &im, err)) { freeImport(im); if (imports_.empty()) ahbImport_ = false; return false; }
        if (!recordInto(im.cb, im.cbB, im.set, im.buf.b, recordedQuality_, err)) { freeImport(im); return false; }
        AHardwareBuffer_acquire(ahb);
        im.ahb = ahb;
        imports_.push_back(im);
        active_ = int(imports_.size()) - 1;
        return true;
    }
#endif

    double pipelineMs() const override { return pipelineMs_; }
    const char* deviceName() const override { return props_.deviceName; }

private:
    static constexpr uint32_t kMaxTs = 8;

    // GPU passes for the uploaded frame; *total = sample bytes. A sample larger
    // than the output buffer grows it to the hard bound (code <= 31 bits per
    // coefficient) and the frame is encoded again.
    bool run(int quality, EncodeTimes* t, size_t* total, std::string* err) {
        if (broken_) { if (err) *err = "encoder lost its GPU"; return false; }
        if (quality < 1 || quality > 6) { if (err) *err = "quality out of range"; return false; }
        if (quality != recordedQuality_ && !recordAll(quality, err)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        if (!submitWait(true, err)) return false;
        const uint32_t* info = static_cast<const uint32_t*>(bufs_[B_INFO].p);
        if (info[31] && capBytes_ < hardCapBytes_) {
            vkDestroyBuffer(dev_, bufs_[B_OUT].b, nullptr);
            vkFreeMemory(dev_, bufs_[B_OUT].m, nullptr);
            bufs_[B_OUT] = Buf{};
            capBytes_ = hardCapBytes_;
            if (!makeBuf(capBytes_, &bufs_[B_OUT], err, MEM_READBACK)) return false;
            writeDescriptors(set_, nullptr);
            for (Import& im : imports_) writeDescriptors(im.set, &im.buf);
            grows_++;
            // scan..write only: never the input (the caller may have recycled
            // it) nor count (its coded chunks replaced the coefficients)
            if (!recordAll(quality, err) || !submitTail(err)) return false;
        }
        if (t) {
            t->wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            t->gpuMs = 0; t->passes = 0;
            const uint32_t nTs = cfg_.passTimes ? kMaxTs : 2;
            uint64_t ts[kMaxTs];
            if (timestamps_ && vkGetQueryPoolResults(dev_, qpool_, 0, nTs, sizeof(uint64_t) * nTs, ts, 8,
                                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const double k = props_.limits.timestampPeriod * 1e-6;
                bool sane = ts[0] != 0;  // KosmicKrisp (Mac) returns zeros for most stamps: no GPU times
                for (uint32_t i = 1; i < nTs; ++i) sane = sane && ts[i] >= ts[i - 1];
                if (sane) t->gpuMs = (ts[nTs - 1] - ts[0]) * k;
                if (sane && cfg_.passTimes) {
                    t->passes = int(nTs) - 1;
                    for (uint32_t i = 1; i < nTs; ++i) t->passMs[i - 1] = (ts[i] - ts[i - 1]) * k;
                }
            }
        }
        if (info[31]) { if (err) *err = "output overflow"; return false; }
        *total = info[30];
        return true;
    }

    // Sample bytes from the readback buffer, then every tag word around them.
    bool copyOut(int quality, uint8_t* dst, size_t total, std::string* err) {
        const uint32_t* info = static_cast<const uint32_t*>(bufs_[B_INFO].p);
        memcpy(dst, bufs_[B_OUT].p, total);
        Params p;
        p.width = cfg_.width; p.height = cfg_.height; p.quality = quality; p.chunk = kChunk;
        const Layout L = writeHeaders(p, info, dst);
        if (L.total != total || L.lowpassOff[0] != info[27] || L.lowpassOff[1] != info[28] ||
            L.lowpassOff[2] != info[29]) {
            if (err) *err = "GPU sample layout != host layout";
            return false;
        }
        return true;
    }

    // A hung or lost GPU ends the encoder instead of blocking the take for ever.
    bool waitFence(VkFence f, std::string* err) {
        const VkResult r = vkWaitForFences(dev_, 1, &f, VK_TRUE, 10'000'000'000ull);
        if (r == VK_SUCCESS) return true;
        broken_ = true;
        timedOut_ = r == VK_TIMEOUT;
        if (err) *err = "encode did not finish -> " + std::to_string(r);
        return false;
    }

    // withInput: part A (reads the input) then part B, both queued at once;
    // onInputConsumed runs when A is done. Else part B alone.
    bool submitWait(bool withInput, std::string* err) {
        VkCommandBuffer a = active_ >= 0 ? imports_[size_t(active_)].cb : cb_;
        VkCommandBuffer b = active_ >= 0 ? imports_[size_t(active_)].cbB : cbB_;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        VkFence fences[2] = {fenceA_, fence_};
        VKCHECK(vkResetFences(dev_, withInput ? 2 : 1, withInput ? fences : &fence_));
        if (withInput) {
            si.pCommandBuffers = &a;
            VKCHECK(vkQueueSubmit(queue_, 1, &si, fenceA_));
        }
        si.pCommandBuffers = &b;
        VKCHECK(vkQueueSubmit(queue_, 1, &si, fence_));
        if (withInput) {
            if (!waitFence(fenceA_, err)) return false;
            if (onInputConsumed) onInputConsumed();
        }
        if (!waitFence(fence_, err)) return false;
        return true;
    }

    // Binding i = bufs_[i]; binding 0 (input) = src when given (imported AHB).
    void writeDescriptors(VkDescriptorSet set, const Buf* src) {
        VkDescriptorBufferInfo dbi[NB];
        VkWriteDescriptorSet wr[NB];
        for (int i = 0; i < NB; ++i) {
            dbi[i] = {i == B_SRC && src ? src->b : bufs_[i].b, 0, VK_WHOLE_SIZE};
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstSet = set; wr[i].dstBinding = uint32_t(i); wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(dev_, NB, wr, 0, nullptr);
    }

    bool initDevice(std::string* err) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_1;
        app.pApplicationName = "cfhd-vk";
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
        std::vector<const char*> dext;
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ep(ne);
        vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, ep.data());
        auto has = [&](const char* n) {
            for (auto& e : ep) if (!strcmp(e.extensionName, n)) return true;
            return false;
        };
        // Must be enabled when a driver lists it (MoltenVK); KosmicKrisp does not.
        if (has("VK_KHR_portability_subset")) dext.push_back("VK_KHR_portability_subset");
#ifdef __ANDROID__
        // Zero-copy input needs the AHB import extension; queue_family_foreign
        // is optional (EXTERNAL acquire is core 1.1).
        if (has(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME)) {
            dext.push_back(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
            if (has(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME)) dext.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
            ahbImport_ = true;
        }
#endif
        dci.enabledExtensionCount = uint32_t(dext.size()); dci.ppEnabledExtensionNames = dext.data();
        VKCHECK(vkCreateDevice(pd_, &dci, nullptr, &dev_));
#ifdef __ANDROID__
        if (ahbImport_) {
            getAhbProps_ = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
                vkGetDeviceProcAddr(dev_, "vkGetAndroidHardwareBufferPropertiesANDROID"));
            ahbImport_ = getAhbProps_ != nullptr;
        }
#endif
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHECK(vkCreateFence(dev_, &fci, nullptr, &fence_));
        VKCHECK(vkCreateFence(dev_, &fci, nullptr, &fenceA_));
        vkGetDeviceQueue(dev_, qf_, 0, &queue_);
        return true;
    }

    // Band / chunk tables and buffer sizes. Bands in stream order (c * 9 + sb - 1)
    // back to back in coef, LL1, LL2, LL3 per channel in ll; all int16. Band
    // rows are padded to an even width, planes to 8 values; LL rows to 8 values.
    static uint32_t pad8(uint32_t n) { return (n + 7) & ~7u; }
    static uint32_t planeValues(int w, int h) { return pad8(uint32_t((w + 1) & ~1) * uint32_t(h)); }  // band: rows even
    static uint32_t llValues(int w, int h) { return pad8(uint32_t(w)) * uint32_t(h); }  // LL: rows padded to 8 (uvec4 loads)

    void planLayout() {
        Params p;
        p.width = cfg_.width; p.height = cfg_.height; p.chunk = kChunk;
        uint32_t zero[27] = {};
        const Layout L0 = writeHeaders(p, zero, nullptr);
        bands_.assign(4 * 28, 0);
        chunks_.clear();
        totalCoefs_ = 0; llValues_ = 0; numChunks_ = 0;
        uint64_t cap = L0.total;
        for (int c = 0; c < 3; ++c) {
            bandDims(p, c, dims_[c]);
            for (int lv = 0; lv < 3; ++lv) {  // LL of level lv + 1 = size of its bands
                const int sb = 7 - 3 * lv;
                llOff_[c][lv] = llValues_;
                llValues_ += llValues(dims_[c][sb][0], dims_[c][sb][1]);
            }
            for (int sb = 1; sb <= 9; ++sb) {
                const int b = c * 9 + sb - 1;
                const uint32_t count = uint32_t(dims_[c][sb][0]) * dims_[c][sb][1];
                const uint32_t nc = (count + kChunk - 1) / kChunk;
                coefOff_[b] = totalCoefs_;
                bands_[4 * b] = numChunks_;
                bands_[4 * b + 1] = nc;
                bands_[4 * b + 2] = uint32_t(L0.bodyOff[b]);
                bands_[4 * b + 3] = uint32_t(dims_[c][sb][0]);
                for (uint32_t k = 0; k < nc; ++k) {
                    const uint32_t start = k * kChunk;
                    chunks_.insert(chunks_.end(), {uint32_t(b) | (k + 1 == nc ? 256u : 0u), totalCoefs_, start,
                                                   std::min<uint32_t>(kChunk, count - start)});
                }
                numChunks_ += nc;
                totalCoefs_ += planeValues(dims_[c][sb][0], dims_[c][sb][1]);
                cap += (uint64_t(count) * 32 + CFHD_BAND_END_SIZE + 31) / 32 * 4;  // code <= 31 bits/coefficient
            }
        }
        for (int c = 0; c < 3; ++c) bands_[4 * 27 + c] = uint32_t(L0.lowpassOff[c]);
        bands_[4 * 27 + 3] = uint32_t(L0.total);
        hardCapBytes_ = (cap + 15) & ~uint64_t(15);
        const uint64_t start = cfg_.initialCapBytes ? cfg_.initialCapBytes
                                                    : L0.total + uint64_t(cfg_.width) * cfg_.height * 3;
        capBytes_ = std::min<uint64_t>(hardCapBytes_, (start + 15) & ~uint64_t(15));
    }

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
        VkDescriptorSetLayoutBinding binds[NB];
        for (int i = 0; i < NB; ++i)
            binds[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = NB; dl.pBindings = binds;
        VKCHECK(vkCreateDescriptorSetLayout(dev_, &dl, nullptr, &dsl_));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1; pl.pSetLayouts = &dsl_; pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pcr;
        VKCHECK(vkCreatePipelineLayout(dev_, &pl, nullptr, &layout_));
        const auto tp = std::chrono::steady_clock::now();
        if (cfg_.loadCache) cache_ = cfg_.loadCache(pd_, dev_);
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
            VkResult r = vkCreateComputePipelines(dev_, cache_, 1, &ci, nullptr, &pipes_[i]);
            vkDestroyShaderModule(dev_, m, nullptr);
            VKCHECK(r);
        }
        pipelineMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
        if (cache_ && cfg_.saveCache) cfg_.saveCache(dev_, cache_);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(NB * (1 + kMaxImports))};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpi.maxSets = uint32_t(1 + kMaxImports); dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VKCHECK(vkCreateDescriptorPool(dev_, &dpi, nullptr, &pool_));
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = pool_; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl_;
        VKCHECK(vkAllocateDescriptorSets(dev_, &dai, &set_));
        writeDescriptors(set_, nullptr);
        if (timestamps_) {
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = kMaxTs;
            VKCHECK(vkCreateQueryPool(dev_, &qpi, nullptr, &qpool_));
        }
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = qf_; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VKCHECK(vkCreateCommandPool(dev_, &cpi, nullptr, &cpool_));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = cpool_; cai.commandBufferCount = 1;
        VKCHECK(vkAllocateCommandBuffers(dev_, &cai, &cb_));
        VKCHECK(vkAllocateCommandBuffers(dev_, &cai, &cbB_));
        VKCHECK(vkAllocateCommandBuffers(dev_, &cai, &cbC_));
        return true;
    }

    static void barrier(VkCommandBuffer cb) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
    }

    // The upload command buffer and one per imported input buffer.
    bool recordAll(int quality, std::string* err) {
        if (!recordInto(cb_, cbB_, set_, VK_NULL_HANDLE, quality, err)) return false;
        for (Import& im : imports_)
            if (!recordInto(im.cb, im.cbB, im.set, im.buf.b, quality, err)) return false;
        recordedQuality_ = quality;
        return true;
    }

    // ext: imported AHardwareBuffer written by the record pipeline (another
    // queue / API): acquired from the external queue family first.
    // Part A into cbA (host / external acquire, timestamps reset, wavelet level
    // 1), part B into cbB (levels 2-3, entropy). B's first barrier orders it
    // after A (same queue, later submission).
    bool recordInto(VkCommandBuffer cbA, VkCommandBuffer cbB, VkDescriptorSet set, VkBuffer ext, int quality,
                    std::string* err) {
        VkCommandBuffer cb = cbA;
        VKCHECK(vkResetCommandBuffer(cbA, 0));
        VKCHECK(vkResetCommandBuffer(cbB, 0));
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkBeginCommandBuffer(cb, &cbi));
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT; hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0,
                             nullptr, 0, nullptr);
        if (ext) {
            VkBufferMemoryBarrier acq{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            acq.srcAccessMask = 0; acq.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL; acq.dstQueueFamilyIndex = qf_;
            acq.buffer = ext; acq.offset = 0; acq.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 1, &acq, 0, nullptr);
        }
        const bool stamps = timestamps_ && cfg_.passTimes;
        uint32_t ts = 0;
        auto stamp = [&](VkPipelineStageFlagBits st) { vkCmdWriteTimestamp(cb, st, qpool_, ts++); };
        const uint32_t tsA = stamps ? 2u : 1u;  // queries written by part A; B resets its own (grow re-runs B)
        if (timestamps_) {
            vkCmdResetQueryPool(cb, qpool_, 0, tsA);
            stamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);

        // Wavelet, one dispatch per level for all channels (channel 1 = Cr,
        // 2 = Cb): level 1 reads the input frame, levels 2-3 the previous LL.
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[kWavelet]);
        const uint32_t ny = uint32_t(cfg_.width) * cfg_.height;
        for (int level = 1; level <= 3; ++level) {
            if (level == 2) {  // part A ends after level 1
                VKCHECK(vkEndCommandBuffer(cbA));
                cb = cbB;
                VKCHECK(vkBeginCommandBuffer(cb, &cbi));
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[kWavelet]);
                if (timestamps_) vkCmdResetQueryPool(cb, qpool_, tsA, kMaxTs - tsA);
                barrier(cb);
            }
            const int first = 10 - 3 * level;
            const uint32_t inW = uint32_t(cfg_.width >> (level - 1)), inH = uint32_t(cfg_.height >> (level - 1));
            const uint32_t gy = (inH / 2 + 15) / 16, gxY = (inW / 2 + 31) / 32, gxC = (inW / 4 + 31) / 32;
            const uint32_t flags = (level == 1 ? 1u | (cfg_.chroma420 ? 4u : 0u) : 0u) | (level == 2 ? 2u : 0u);
            uint32_t pc[26] = {inW, inH, flags, gxY, gxC, gxY * gy, gxC * gy,
                               uint32_t(cfg_.width)};
            for (int c = 0; c < 3; ++c) {
                uint32_t* ch = pc + 8 + 6 * c;
                ch[0] = level == 1 ? (c == 0 ? 0 : c == 1 ? ny + ny / 2 : ny) : llOff_[c][level - 2];
                ch[1] = llOff_[c][level - 1];
                ch[2] = coefOff_[c * 9 + first - 1];
                for (int k = 0; k < 3; ++k) {  // wavelet.comp quantize(): multiplier + rounding, no GPU division
                    const uint32_t q = uint32_t(quantFor(quality, c, first + k));
                    ch[3 + k] = q <= 1 ? 65536u : (65536u / q) | (q / 2 - 1) << 17;  // q <= 1: identity
                }
            }
            vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
            vkCmdDispatch(cb, gxY * gy + 2 * gxC * gy, 1, 1);
            barrier(cb);
            if (stamps) stamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        entropyPass(cb, kCount, numChunks_, 1);
        barrier(cb);
        if (stamps) stamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        recordTail(cb, [&]() { if (stamps) stamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT); });
        if (timestamps_) stamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        VKCHECK(vkEndCommandBuffer(cb));
        return true;
    }

    void entropyPass(VkCommandBuffer cb, int shader, uint32_t gx, uint32_t gy) {
        uint32_t pe[11] = {numChunks_, uint32_t(capBytes_), llOff_[0][2], llOff_[1][2], llOff_[2][2]};
        for (int c = 0; c < 3; ++c) {
            pe[5 + c] = uint32_t(dims_[c][0][0]) * dims_[c][0][1];
            pe[8 + c] = uint32_t(dims_[c][0][0]);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[shader]);
        vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pe, pe);
        vkCmdDispatch(cb, gx, gy, 1);
    }

    // After count: scan -> zero + lowpass -> write, then the host-read barrier.
    // Also the whole grow re-run: count already left coded chunks (or raw
    // coefficients + threadInfo) and chunkBits, which do not depend on the
    // output buffer size.
    template <class F>
    void recordTail(VkCommandBuffer cb, F stageDone) {
        uint32_t lpMax = 0;
        for (int c = 0; c < 3; ++c) lpMax = std::max(lpMax, (uint32_t(dims_[c][0][0]) * dims_[c][0][1] + 1) / 2);
        entropyPass(cb, kScan, 1, 1);
        barrier(cb);
        stageDone();
        entropyPass(cb, kZero, numChunks_, 1);
        entropyPass(cb, kLowpass, (lpMax + 255) / 256, 3);  // disjoint words, no barrier needed
        barrier(cb);
        stageDone();
        entropyPass(cb, kWrite, numChunks_, 1);
        VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb, 0,
                             nullptr, 0, nullptr);
    }

    // Grow re-run: scan..write only, on the active input's descriptor set.
    bool submitTail(std::string* err) {
        VkCommandBuffer cb = cbC_;
        VKCHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkBeginCommandBuffer(cb, &cbi));
        VkDescriptorSet set = active_ >= 0 ? imports_[size_t(active_)].set : set_;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
        barrier(cb);
        recordTail(cb, []() {});
        VKCHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKCHECK(vkResetFences(dev_, 1, &fence_));
        VKCHECK(vkQueueSubmit(queue_, 1, &si, fence_));
        if (!waitFence(fence_, err)) return false;
        return true;
    }

    struct Import {
        AHardwareBuffer* ahb = nullptr;
        Buf buf;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE, cbB = VK_NULL_HANDLE;
    };
    static constexpr size_t kMaxImports = 6;  // the recorder cycles 3 staging slots
    std::vector<Import> imports_;
    int active_ = -1;  // import read by the next encode; -1 = the upload buffer
    bool ahbImport_ = false;
#ifdef __ANDROID__
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID getAhbProps_ = nullptr;

    bool importAhb(AHardwareBuffer* ahb, Import* im, std::string* err) {
        VkAndroidHardwareBufferPropertiesANDROID props{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
        VKCHECK(getAhbProps_(dev_, ahb, &props));
        const VkDeviceSize need = VkDeviceSize(cfg_.width) * 2 * (cfg_.height + (cfg_.chroma420 ? cfg_.height / 2 : cfg_.height));
        if (props.allocationSize < need) { if (err) *err = "AHB smaller than frame"; return false; }
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &ext; bi.size = need; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VKCHECK(vkCreateBuffer(dev_, &bi, nullptr, &im->buf.b));
        im->buf.size = need;
        uint32_t idx = ~0u;
        for (uint32_t i = 0; i < 32 && idx == ~0u; ++i) if (props.memoryTypeBits & (1u << i)) idx = i;
        if (idx == ~0u) { if (err) *err = "AHB: no memory type"; return false; }
        VkImportAndroidHardwareBufferInfoANDROID imp{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID};
        imp.buffer = ahb;
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        ded.pNext = &imp; ded.buffer = im->buf.b;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &ded; ai.allocationSize = props.allocationSize; ai.memoryTypeIndex = idx;
        VKCHECK(vkAllocateMemory(dev_, &ai, nullptr, &im->buf.m));
        VKCHECK(vkBindBufferMemory(dev_, im->buf.b, im->buf.m, 0));
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = pool_; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl_;
        VKCHECK(vkAllocateDescriptorSets(dev_, &dai, &im->set));
        writeDescriptors(im->set, &im->buf);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = cpool_; cai.commandBufferCount = 1;
        VKCHECK(vkAllocateCommandBuffers(dev_, &cai, &im->cb));
        VKCHECK(vkAllocateCommandBuffers(dev_, &cai, &im->cbB));
        return true;
    }
#endif
    void freeImport(Import& im) {
        if (im.cb) vkFreeCommandBuffers(dev_, cpool_, 1, &im.cb);
        if (im.cbB) vkFreeCommandBuffers(dev_, cpool_, 1, &im.cbB);
        if (im.set) vkFreeDescriptorSets(dev_, pool_, 1, &im.set);
        if (im.buf.b) vkDestroyBuffer(dev_, im.buf.b, nullptr);
        if (im.buf.m) vkFreeMemory(dev_, im.buf.m, nullptr);
#ifdef __ANDROID__
        if (im.ahb) AHardwareBuffer_release(im.ahb);
#endif
        im = Import{};
    }

    void destroy() {
        // The GPU may still use everything here, and waiting for it could block for ever: leak it.
        if (timedOut_) return;
        if (dev_) {
            vkDeviceWaitIdle(dev_);
            for (Import& im : imports_) freeImport(im);
            imports_.clear();
            if (cache_) vkDestroyPipelineCache(dev_, cache_, nullptr);
            if (fence_) vkDestroyFence(dev_, fence_, nullptr);
            if (fenceA_) vkDestroyFence(dev_, fenceA_, nullptr);
            for (Buf& b : bufs_) {
                if (b.b) vkDestroyBuffer(dev_, b.b, nullptr);
                if (b.m) vkFreeMemory(dev_, b.m, nullptr);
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
    VkFence fence_ = VK_NULL_HANDLE, fenceA_ = VK_NULL_HANDLE;  // part B (frame), part A (input read)
    Buf bufs_[NB];
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipes_[kShaderCount] = {};
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    VkCommandPool cpool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE, cbB_ = VK_NULL_HANDLE, cbC_ = VK_NULL_HANDLE;  // C: grow re-run
    int recordedQuality_ = -1;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    double pipelineMs_ = 0;
    bool broken_ = false, timedOut_ = false;

    int dims_[3][10][2] = {};
    uint32_t llOff_[3][3] = {}, coefOff_[27] = {};
    uint32_t totalCoefs_ = 0, llValues_ = 0, numChunks_ = 0;  // int16 values
    uint64_t capBytes_ = 0, hardCapBytes_ = 0;
    int grows_ = 0;
    std::vector<uint32_t> chunks_, bands_;
};

}  // namespace

Encoder* Encoder::create(const EncoderConfig& cfg, std::string* err) {
    auto* e = new VkEncoder();
    if (!e->init(cfg, err)) { delete e; return nullptr; }
    return e;
}

}  // namespace cfhd
