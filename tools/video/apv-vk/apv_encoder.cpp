// SPDX-License-Identifier: Apache-2.0
// APV 422-10 Vulkan compute encoder library. One dispatch per frame
// (encode.comp): every (tile, component) job transforms, codes and writes its
// blocks into its own slot of the output buffer. The host writes the
// AU/PBU/frame and tile headers and gathers the slots in stream order
// (RFC 9924 Appendix A raw bitstream unit). A job larger than its slot makes
// the slots grow (doubled, kept) and the frame repeats at the same QP.
#define APV_NO_MAIN
#include "apv_ref.cpp"
#include "apv_encoder.h"

#ifdef __ANDROID__
#define VK_USE_PLATFORM_ANDROID_KHR 1
#include <android/hardware_buffer.h>
#include <unistd.h>
#endif
#include <vulkan/vulkan.h>
#include <cstring>
#include <chrono>

namespace apv {
namespace {

#define VKCHECK(x)                                                                \
    do {                                                                          \
        VkResult r_ = (x);                                                        \
        if (r_ != VK_SUCCESS) { if (err) *err = std::string(#x) + " -> " + std::to_string(r_); return false; } \
    } while (0)

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; void* p = nullptr; VkDeviceSize size = 0; };

// One source buffer: its descriptor set and the commands recorded for it.
struct Input { VkDescriptorSet set = VK_NULL_HANDLE; VkCommandBuffer cb = VK_NULL_HANDLE; int qp = -1; };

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
        constexpr uint32_t kVendorArm = 0x13B5;
        twoPass_ = cfg.dctSpv && cfg.codeSpv &&
                   (cfg.passes == EncoderConfig::Passes::Two ||
                    (cfg.passes == EncoderConfig::Passes::Auto && props_.vendorID == kVendorArm));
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
        // MoltenVK requires it when present; KosmicKrisp does not have it.
        const char* dext[] = {"VK_KHR_portability_subset"};
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ep(ne);
        vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, ep.data());
        for (auto& e : ep) if (!strcmp(e.extensionName, dext[0])) { dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = dext; }
#endif
#ifdef __ANDROID__
        // Zero-copy input needs the AHB import extension (+ its 1.1-core deps);
        // queue_family_foreign is optional (EXTERNAL acquire is core).
        std::vector<const char*> dext;
        {
            uint32_t ne = 0;
            vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, nullptr);
            std::vector<VkExtensionProperties> ep(ne);
            vkEnumerateDeviceExtensionProperties(pd_, nullptr, &ne, ep.data());
            auto has = [&](const char* n) {
                for (auto& e : ep) if (!strcmp(e.extensionName, n)) return true;
                return false;
            };
            if (has(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME)) {
                dext.push_back(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
                if (has(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME)) dext.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
                ahbImport_ = true;
            }
            if (has(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
                VkPhysicalDeviceExternalSemaphoreInfo si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
                si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                VkExternalSemaphoreProperties sp{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
                vkGetPhysicalDeviceExternalSemaphoreProperties(pd_, &si, &sp);
                if (sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) {
                    dext.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
                    waitFd_ = true;
                }
            }
            if (cfg.priority == EncoderConfig::Priority::High) {
                const char* pe = has("VK_KHR_global_priority") ? "VK_KHR_global_priority"
                               : has("VK_EXT_global_priority") ? "VK_EXT_global_priority" : nullptr;
                if (pe) {
                    VkDeviceQueueGlobalPriorityCreateInfoEXT gp{VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_EXT};
                    gp.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_EXT;
                    std::vector<const char*> withPrio = dext;
                    withPrio.push_back(pe);
                    qci.pNext = &gp;
                    dci.enabledExtensionCount = uint32_t(withPrio.size()); dci.ppEnabledExtensionNames = withPrio.data();
                    highPriority_ = vkCreateDevice(pd_, &dci, nullptr, &dev_) == VK_SUCCESS;
                    if (!highPriority_) dev_ = VK_NULL_HANDLE;
                    qci.pNext = nullptr;
                }
            }
        }
        dci.enabledExtensionCount = uint32_t(dext.size()); dci.ppEnabledExtensionNames = dext.data();
#endif
        if (!dev_) VKCHECK(vkCreateDevice(pd_, &dci, nullptr, &dev_));
#ifdef __ANDROID__
        if (waitFd_) {
            importSemFd_ = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(vkGetDeviceProcAddr(dev_, "vkImportSemaphoreFdKHR"));
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            waitFd_ = importSemFd_ && vkCreateSemaphore(dev_, &sci, nullptr, &waitSem_) == VK_SUCCESS;
        }
        if (ahbImport_) {
            getAhbProps_ = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
                vkGetDeviceProcAddr(dev_, "vkGetAndroidHardwareBufferPropertiesANDROID"));
            ahbImport_ = getAhbProps_ != nullptr;
        }
#endif
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHECK(vkCreateFence(dev_, &fci, nullptr, &fence_));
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
        slotWords_ = uint32_t(std::min(std::max(cfg.slotWords, 1), kMaxSlotWords));
        srcBytes_ = srcBytes;
        if (!makeBuf(slotBytes(), &out_, err, MEM_READBACK) ||
            !makeBuf((32 + jobBase_.size()) * 4ull, &jobBaseBuf_, err, MEM_UPLOAD) ||
            !makeBuf(uint64_t(numJobs_) * 8, &jobs_, err, MEM_READBACK) ||
            !makeBuf(uint64_t(numJobs_) * kSideWords * 4, &side_, err, MEM_GPU) ||
            // two passes only (else a stub: the binding must exist)
            !makeBuf(twoPass_ ? uint64_t(totalBlocks_) * 128 : 16, &lvl_, err, MEM_GPU) ||
            !makeBuf(twoPass_ ? uint64_t(totalBlocks_) * 8 : 16, &mask_, err, MEM_GPU))
            return false;
        uint32_t* jbuf = static_cast<uint32_t*>(jobBaseBuf_.p);  // encode.comp JobBase
        for (int i = 0; i < 16; ++i)
            jbuf[i] = uint32_t(kScan[i * 4]) | uint32_t(kScan[i * 4 + 1]) << 8 |
                      uint32_t(kScan[i * 4 + 2]) << 16 | uint32_t(kScan[i * 4 + 3]) << 24;
        uint8_t* colPos = reinterpret_cast<uint8_t*>(jbuf + 16);
        for (int i = 0; i < 64; ++i) {
            const int x = kScan[i] & 7, y = kScan[i] >> 3;
            colPos[(x >> 1) * 16 + y * 2 + (x & 1)] = uint8_t(i);
        }
        memcpy(jbuf + 32, jobBase_.data(), jobBase_.size() * 4);
        return buildPipeline(err);
    }

    void uploadPlanar(const uint16_t* y, const uint16_t* cb, const uint16_t* cr) override {
        if (!ensureUpload()) return;
        uint16_t* d = static_cast<uint16_t*>(src_.p);
        memcpy(d, y, size_t(pw_) * ph_ * 2);
        memcpy(d + size_t(offCb_) * 2, cb, size_t(pw_ / 2) * ph_ * 2);
        memcpy(d + size_t(offCr_) * 2, cr, size_t(pw_ / 2) * ph_ * 2);
    }

    void uploadP010(const uint8_t* y, size_t yStride, const uint8_t* uv, size_t uvStride) override {
        if (!ensureUpload()) return;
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
        size_t n = 0;
        if (!submit(qp, -1, err) || !complete(&n, t, err)) return false;
        const size_t base = out.size();
        out.resize(base + n);
        assemble(out.data() + base, n, qp_);
        return true;
    }

    bool encodeInto(int qp, uint8_t* dst, size_t cap, size_t* written, EncodeTimes* t, std::string* err) override {
        return submit(qp, -1, err) && finish(dst, cap, written, t, err);
    }

    bool canWaitFd() const override { return waitFd_; }
    bool highPriority() const override { return highPriority_; }
    double pipelineMs() const override { return pipelineMs_; }

    // Submits the current input at qp.
    bool submit(int qp, int waitFd, std::string* err) override {
        if (inFlight_) { if (err) *err = "a frame is already in flight"; return false; }
        if (broken_) { if (err) *err = "encoder lost its GPU"; return false; }
        if (qp < 0 || qp > 63) { if (err) *err = "qp out of range"; return false; }
        cur_ = active_;
        active_ = -1;
        if (cur_ < 0 && !src_.b) { if (err) *err = uploadErr_.empty() ? "no input" : uploadErr_; return false; }
        if (waitFd >= 0 && (!waitFd_ || cur_ < 0)) { if (err) *err = "cannot wait on a fence"; return false; }
        qp_ = qp;
        t0_ = std::chrono::steady_clock::now();
        if (!submitCurrent(waitFd, err)) return false;
        inFlight_ = true;
        return true;
    }

    // One copy only: AU/PBU/frame headers, tile headers and the job slots,
    // straight from the readback buffer into dst.
    bool finish(uint8_t* dst, size_t cap, size_t* written, EncodeTimes* t, std::string* err) override {
        if (!dst) { const bool was = inFlight_; inFlight_ = false; return !was || waitDone(err); }
        size_t n = 0;
        if (!complete(&n, t, err)) return false;
        if (n > cap) { if (err) *err = "output buffer too small"; return false; }
        assemble(dst, n, qp_);
        *written = n;
        return true;
    }

#ifdef __ANDROID__
    // Zero-copy input: the recorder's tight P010/P210 BLOB AHardwareBuffer is
    // imported as the src binding (cached per buffer: the recorder cycles a
    // few staging slots). False = caller uploads instead.
    bool useInputAhb(AHardwareBuffer* ahb, std::string* err) override {
        if (!ahbImport_ || !ahb) return false;
        for (int i = 0; i < int(imports_.size()); ++i)
            if (imports_[i].ahb == ahb) { active_ = i; return true; }
        if (imports_.size() >= kMaxImports) return false;
        Import im;
        if (!importAhb(ahb, &im, err)) { freeImport(im); ahbImport_ = imports_.empty() ? false : ahbImport_; return false; }
        AHardwareBuffer_acquire(ahb);
        im.ahb = ahb;
        imports_.push_back(im);
        active_ = int(imports_.size()) - 1;
        return true;
    }
#endif

    size_t gpuBytes() const override { return size_t(src_.size + side_.size + lvl_.size + mask_.size + out_.size + jobBaseBuf_.size + jobs_.size); }
    const char* deviceName() const override { return props_.deviceName; }
    int passes() const override { return twoPass_ ? 2 : 1; }

private:
    // 64 coefficients cannot need more: at most 45 bits each (13-bit run,
    // 31-bit level, sign) = 90 words, but only at QPs no preset uses; 64
    // words = twice the raw 16-bit size.
    static constexpr int kMaxSlotWords = 64;
    uint64_t slotBytes() const { return uint64_t(totalBlocks_) * slotWords_ * 4; }

    // The upload path is the fallback on Android (input is imported): its
    // frame-sized buffer is only made when used.
    bool ensureUpload() {
        if (src_.b) return true;
        std::string e;
        if (!makeBuf(srcBytes_, &src_, &e, MEM_UPLOAD)) { uploadErr_ = e; return false; }
        writeSet(main_.set, &src_);
        main_.qp = -1;
        return true;
    }

    bool submitCurrent(int waitFd, std::string* err) {
        const bool ext = cur_ >= 0;
        Input& in = ext ? imports_[cur_].in : main_;
        if (in.qp != qp_ && !record(in, ext ? imports_[cur_].buf.b : VK_NULL_HANDLE, qp_, err)) return false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &in.cb;
        VKCHECK(vkResetFences(dev_, 1, &fence_));
#ifdef __ANDROID__
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        if (waitFd >= 0) {
            const int fd = dup(waitFd);  // a successful import owns it
            if (fd < 0) { if (err) *err = "dup of the fence failed"; return false; }
            VkImportSemaphoreFdInfoKHR ii{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
            ii.semaphore = waitSem_; ii.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
            ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; ii.fd = fd;
            const VkResult r = importSemFd_(dev_, &ii);
            if (r != VK_SUCCESS) { close(fd); if (err) *err = "fence import -> " + std::to_string(r); return false; }
            si.waitSemaphoreCount = 1; si.pWaitSemaphores = &waitSem_; si.pWaitDstStageMask = &stage;
        }
#else
        (void)waitFd;
#endif
        VKCHECK(vkQueueSubmit(queue_, 1, &si, fence_));
        return true;
    }

    // Bounded: a GPU that never finishes must not hold the take's workers.
    bool waitDone(std::string* err) {
        const VkResult r = vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 10'000'000'000ull);
        if (r == VK_SUCCESS) return true;
        broken_ = true;
        if (err) *err = "encode did not finish -> " + std::to_string(r);
        return false;
    }

    // Waits for the submitted frame, returns the sample size.
    bool complete(size_t* bytes, EncodeTimes* t, std::string* err) {
        if (!inFlight_) { if (err) *err = "no frame in flight"; return false; }
        inFlight_ = false;
        int grows = 0;
        for (;; ++grows) {
            if (!waitDone(err)) return false;
            if (!slotOverflow()) break;
            // The input is complete by now: the repeat waits for nothing.
            if (!growSlots(err) || !submitCurrent(-1, err)) return false;
        }
        const uint32_t* jb = static_cast<const uint32_t*>(jobs_.p);  // {bits, unused} per job
        // The shortest block (DC, closing run) has 2 bits: less = the driver ran
        // the shader wrong. Fail instead of writing empty tiles.
        for (int j = 0; j < numJobs_; ++j)
            if (jb[j * 2] < 2 * (jobBase_[j + 1] - jobBase_[j])) {
                if (err) *err = "GPU returned an incomplete tile: job " + std::to_string(j) + " of " + std::to_string(numJobs_) + ", " +
                                std::to_string(jb[j * 2]) + " bits for " + std::to_string(jobBase_[j + 1] - jobBase_[j]) + " blocks";
                return false;
            }
        if (header_.empty()) {
            Frame422 dims;
            dims.w = cfg_.width; dims.h = cfg_.height; dims.pw = pw_; dims.ph = ph_;
            header_ = wrapAu(frameHeader(dims, g_));  // AU with an empty frame body
        }
        *bytes = header_.size() + size_t(numTiles_) * 24;
        for (int j = 0; j < numJobs_; ++j) *bytes += (jb[j * 2] + 7) >> 3;
        if (t) {
            t->wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
            t->gpuMs = 0;
            t->grows = grows;
            uint64_t ts[2];
            if (timestamps_ && vkGetQueryPoolResults(dev_, qpool_, 0, 2, sizeof ts, ts, 8,
                                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
                t->gpuMs = double(ts[1] - ts[0]) * props_.limits.timestampPeriod * 1e-6;
        }
        return true;
    }

    bool slotOverflow() const {
        const uint32_t* jb = static_cast<const uint32_t*>(jobs_.p);
        for (int j = 0; j < numJobs_; ++j)
            if (uint64_t(jb[j * 2]) > uint64_t(jobBase_[j + 1] - jobBase_[j]) * slotWords_ * 32u) return true;
        return false;
    }

    // Twice the words per block, kept from now on. Nothing is in flight here.
    bool growSlots(std::string* err) {
        if (slotWords_ >= uint32_t(kMaxSlotWords)) { if (err) *err = "output overflow"; return false; }
        freeBuf(out_);
        slotWords_ = std::min(slotWords_ * 2, uint32_t(kMaxSlotWords));
        if (!makeBuf(slotBytes(), &out_, err, MEM_READBACK)) return false;
        if (src_.b) writeSet(main_.set, &src_);
        main_.qp = -1;
        for (Import& im : imports_) { writeSet(im.in.set, &im.buf); im.in.qp = -1; }
        return true;
    }

    // AU header, then frame(): per tile tile_size, tile_header (RFC 9924 sec
    // 5.3.4, 5.3.13) and the bytes of its three job slots.
    void assemble(uint8_t* d, size_t total, int qp) const {
        auto be = [](uint8_t* p, uint32_t v) {
            p[0] = uint8_t(v >> 24); p[1] = uint8_t(v >> 16); p[2] = uint8_t(v >> 8); p[3] = uint8_t(v);
        };
        memcpy(d, header_.data(), header_.size());
        be(d, uint32_t(total - 4));        // au_size
        be(d + 8, uint32_t(total - 12));   // pbu_size (pbu header + frame)
        d += header_.size();
        const uint32_t* jb = static_cast<const uint32_t*>(jobs_.p);
        const uint8_t* slots = static_cast<const uint8_t*>(out_.p);
        for (int t = 0; t < numTiles_; ++t) {
            uint32_t sz[3];
            for (int c = 0; c < 3; ++c) sz[c] = (jb[(t * 3 + c) * 2] + 7) >> 3;
            be(d, 20 + sz[0] + sz[1] + sz[2]);
            d[4] = 0; d[5] = 20; d[6] = uint8_t(t >> 8); d[7] = uint8_t(t);
            be(d + 8, sz[0]); be(d + 12, sz[1]); be(d + 16, sz[2]);
            d[20] = d[21] = d[22] = uint8_t(qp); d[23] = 0;
            d += 24;
            for (int c = 0; c < 3; ++c) {
                memcpy(d, slots + size_t(jobBase_[t * 3 + c]) * slotWords_ * 4, sz[c]);
                d += sz[c];
            }
        }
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

    static constexpr int kNB = 7;
    static constexpr int kBinds[kNB] = {0, 1, 2, 3, 5, 4, 7};  // src, side, out, jobBase, jobs, levels, masks
    // encode.comp: block words that do not fit shared memory, (MAXW - SW) * CH per job
    static constexpr uint32_t kSideWords = 72 * 32;

    bool makePipe(const uint32_t* spv, size_t bytes, VkPipeline* p, std::string* err) {
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = bytes; smi.pCode = spv;
        VkShaderModule m;
        VKCHECK(vkCreateShaderModule(dev_, &smi, nullptr, &m));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = m; ci.stage.pName = "main";
        ci.layout = layout_;
        VkResult r = vkCreateComputePipelines(dev_, cache_, 1, &ci, nullptr, p);
        vkDestroyShaderModule(dev_, m, nullptr);
        VKCHECK(r);
        return true;
    }

    bool buildPipeline(std::string* err) {
        VkDescriptorSetLayoutBinding binds[kNB];
        for (int i = 0; i < kNB; ++i)
            binds[i] = {uint32_t(kBinds[i]), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = kNB; dl.pBindings = binds;
        VKCHECK(vkCreateDescriptorSetLayout(dev_, &dl, nullptr, &dsl_));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(std::max(sizeof(Push), sizeof(DctPush)))};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1; pl.pSetLayouts = &dsl_; pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pcr;
        VKCHECK(vkCreatePipelineLayout(dev_, &pl, nullptr, &layout_));
        if (!twoPass_ && (!cfg_.spv || cfg_.spvBytes == 0 || cfg_.spvBytes % 4)) { if (err) *err = "missing SPIR-V"; return false; }
        const auto tp = std::chrono::steady_clock::now();
        if (cfg_.loadCache) cache_ = cfg_.loadCache(pd_, dev_);
        if (!(twoPass_ ? makePipe(cfg_.codeSpv, cfg_.codeSpvBytes, &pipe_, err) : makePipe(cfg_.spv, cfg_.spvBytes, &pipe_, err))) return false;
        if (twoPass_ && !makePipe(cfg_.dctSpv, cfg_.dctSpvBytes, &dctPipe_, err)) return false;
        pipelineMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
        if (cache_ && cfg_.saveCache) cfg_.saveCache(dev_, cache_);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(kNB * (1 + kMaxImports))};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpi.maxSets = uint32_t(1 + kMaxImports); dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VKCHECK(vkCreateDescriptorPool(dev_, &dpi, nullptr, &pool_));
        if (timestamps_) {
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2;
            VKCHECK(vkCreateQueryPool(dev_, &qpi, nullptr, &qpool_));
        }
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = qf_; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VKCHECK(vkCreateCommandPool(dev_, &cpi, nullptr, &cpool_));
        return makeInput(&main_, err);
    }

    struct Push {
        float qs, qoff, qinv;
        uint32_t cols, tw, th, wMbs, yStride4, cStride4, cbOff4, crOff4, frameH, slotWords;
    };

    struct DctPush {  // dct_quant.comp
        uint32_t stride4, planeOff4, blocksX, numBlocks, qs, qbits, comp, tw, th, wMbs, cols, yStride4, uvStride4, uvOff4, frameH;
    };

    // Commands for one input buffer at one QP; re-recorded only when the QP
    // (or the output buffer) changed since this input was last used.
    // ext != null: the input is an imported AHardwareBuffer written by another
    // device (the record pipeline): acquire it from the external queue family.
    bool record(Input& in, VkBuffer ext, int qp, std::string* err) {
        VkCommandBuffer cb = in.cb;
        in.qp = -1;
        VKCHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkBeginCommandBuffer(cb, &cbi));
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT; hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb,
                             0, nullptr, 0, nullptr);
        if (ext) {
            VkBufferMemoryBarrier acq{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            acq.srcAccessMask = 0; acq.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL; acq.dstQueueFamilyIndex = qf_;
            acq.buffer = ext; acq.offset = 0; acq.size = VK_WHOLE_SIZE;
            // source stage = the fence wait's stages, so the acquire comes after it
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 0, nullptr, 1, &acq, 0, nullptr);
        }
        if (timestamps_) {
            vkCmdResetQueryPool(cb, qpool_, 0, 2);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool_, 0);
        }
        const int qbits = kQuantShift + qp / 6;
        Push pc;
        pc.qs = float(kQuantScale[qp % 6]);
        pc.qoff = float(171 << (qbits - 9));  // intra dead zone, as apv_ref.h
        pc.qinv = 1.0f / float(1 << qbits);
        pc.cols = uint32_t(g_.cols); pc.tw = uint32_t(g_.tw); pc.th = uint32_t(g_.th); pc.wMbs = uint32_t(g_.wMbs);
        const uint32_t row4 = uint32_t(cfg_.width) * 2 / 16;  // P010 row in uvec4
        pc.yStride4 = cfg_.p010 ? row4 : strideY_ / 4;
        pc.cStride4 = cfg_.p010 ? row4 : strideC_ / 4;
        pc.cbOff4 = cfg_.p010 ? row4 * uint32_t(cfg_.height) : offCb_ / 4;
        pc.crOff4 = cfg_.p010 ? pc.cbOff4 : offCr_ / 4;
        pc.frameH = uint32_t(cfg_.height);
        pc.slotWords = slotWords_;
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &in.set, 0, nullptr);
        if (dctPipe_) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dctPipe_);
            for (uint32_t c = 0; c < 3; ++c) {
                const uint32_t bx = uint32_t(pw_) / (c ? 16 : 8), blocks = bx * uint32_t(ph_) / 8;
                const DctPush d{(c ? strideC_ : strideY_) / 4, (c == 0 ? 0 : c == 1 ? offCb_ : offCr_) / 4, bx, blocks,
                                uint32_t(kQuantScale[qp % 6]), uint32_t(qbits), c, pc.tw, pc.th, pc.wMbs, pc.cols,
                                pc.yStride4, pc.cStride4, pc.cbOff4, pc.frameH};
                vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof d, &d);
                vkCmdDispatch(cb, (blocks + 15) / 16, 1, 1);
            }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                                 0, nullptr, 0, nullptr);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
        vkCmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, uint32_t(numJobs_), 1, 1);
        VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb,
                             0, nullptr, 0, nullptr);
        if (timestamps_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, 1);
        VKCHECK(vkEndCommandBuffer(cb));
        in.qp = qp;
        return true;
    }

    bool makeInput(Input* in, std::string* err) {
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = pool_; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl_;
        VKCHECK(vkAllocateDescriptorSets(dev_, &dai, &in->set));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = cpool_; cai.commandBufferCount = 1;
        VKCHECK(vkAllocateCommandBuffers(dev_, &cai, &in->cb));
        return true;
    }

    void freeBuf(Buf& b) {
        if (b.b) vkDestroyBuffer(dev_, b.b, nullptr);
        if (b.m) vkFreeMemory(dev_, b.m, nullptr);
        b = Buf{};
    }

    void destroy() {
        if (dev_) {
            vkDeviceWaitIdle(dev_);
            for (Import& im : imports_) freeImport(im);
            imports_.clear();
            if (cache_) vkDestroyPipelineCache(dev_, cache_, nullptr);
            if (waitSem_) vkDestroySemaphore(dev_, waitSem_, nullptr);
            if (fence_) vkDestroyFence(dev_, fence_, nullptr);
            for (Buf* b : {&src_, &side_, &out_, &jobBaseBuf_, &jobs_, &lvl_, &mask_}) freeBuf(*b);
            if (pipe_) vkDestroyPipeline(dev_, pipe_, nullptr);
            if (dctPipe_) vkDestroyPipeline(dev_, dctPipe_, nullptr);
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
    bool twoPass_ = false;
    TileGrid g_{};
    int pw_ = 0, ph_ = 0, numTiles_ = 0, numJobs_ = 0;
    uint32_t totalBlocks_ = 0, strideY_ = 0, strideC_ = 0, offCb_ = 0, offCr_ = 0, slotWords_ = 0;
    uint64_t srcBytes_ = 0;
    std::vector<uint32_t> jobBase_;
    Buf src_, side_, out_, jobBaseBuf_, jobs_, lvl_, mask_;
    std::string uploadErr_;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipe_ = VK_NULL_HANDLE, dctPipe_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    VkCommandPool cpool_ = VK_NULL_HANDLE;
    Input main_;  // the upload buffer
    VkFence fence_ = VK_NULL_HANDLE;
    VkSemaphore waitSem_ = VK_NULL_HANDLE;  // temporary imports of the input's fence
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    double pipelineMs_ = 0;
    bool waitFd_ = false, highPriority_ = false;
    // The frame between submit and finish.
    bool inFlight_ = false, broken_ = false;
    int cur_ = -1, qp_ = 0;  // index into imports_ (-1 = the upload buffer)
    std::chrono::steady_clock::time_point t0_{};
    std::vector<uint8_t> header_;
    struct Import {
        AHardwareBuffer* ahb = nullptr;
        Buf buf;
        Input in;
    };
    static constexpr size_t kMaxImports = 6;
    std::vector<Import> imports_;
    int active_ = -1;
    bool ahbImport_ = false;
#ifdef __ANDROID__
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID getAhbProps_ = nullptr;
    PFN_vkImportSemaphoreFdKHR importSemFd_ = nullptr;

    bool importAhb(AHardwareBuffer* ahb, Import* im, std::string* err) {
        VkAndroidHardwareBufferPropertiesANDROID props{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
        VKCHECK(getAhbProps_(dev_, ahb, &props));
        if (props.allocationSize < srcBytes_) { if (err) *err = "AHB smaller than frame"; return false; }
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &ext; bi.size = srcBytes_; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VKCHECK(vkCreateBuffer(dev_, &bi, nullptr, &im->buf.b));
        im->buf.size = srcBytes_;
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
        if (!makeInput(&im->in, err)) return false;
        writeSet(im->in.set, &im->buf);
        return true;
    }
#else
    bool importAhb(AHardwareBuffer*, Import*, std::string*) { return false; }
#endif
    void freeImport(Import& im) {
        if (im.in.cb) vkFreeCommandBuffers(dev_, cpool_, 1, &im.in.cb);
        if (im.in.set) vkFreeDescriptorSets(dev_, pool_, 1, &im.in.set);
        if (im.buf.b) vkDestroyBuffer(dev_, im.buf.b, nullptr);
        if (im.buf.m) vkFreeMemory(dev_, im.buf.m, nullptr);
#ifdef __ANDROID__
        if (im.ahb) AHardwareBuffer_release(im.ahb);
#endif
        im = Import{};
    }

    void writeSet(VkDescriptorSet set, Buf* src) {
        Buf* bufs[kNB] = {src, &side_, &out_, &jobBaseBuf_, &jobs_, &lvl_, &mask_};
        VkDescriptorBufferInfo dbi[kNB];
        VkWriteDescriptorSet wr[kNB];
        for (int i = 0; i < kNB; ++i) {
            dbi[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE};
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstSet = set; wr[i].dstBinding = uint32_t(kBinds[i]); wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(dev_, kNB, wr, 0, nullptr);
    }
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
