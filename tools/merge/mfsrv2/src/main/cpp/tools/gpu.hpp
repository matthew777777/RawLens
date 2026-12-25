// SPDX-License-Identifier: Apache-2.0
// Context, pipelines by shader name (workgroup size 8 x 8 where the shader leaves it open) and FP32 buffers.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstring>
#include "../framework/compute.hpp"
#include "../mfsrv2_params.hpp"

#include <functional>
#include <map>
#include <memory>
#include <string>

namespace mfsrv2 {

struct Gpu {
    Context ctx;
    std::string spv;
    std::map<std::string, std::unique_ptr<Pipeline>> pipes;
    Gpu(const Context::Options& o, std::string s) : ctx(o), spv(std::move(s)) {}
    // Set-up cost: a pipeline the cache does not hold is compiled (10 ms and more on phones)
    double pipeMs = 0;
    std::string slow;
    template <class... A> std::unique_ptr<Pipeline> make(const std::string& n, const A&... a) {
        const auto t0 = std::chrono::steady_clock::now();
        auto p = std::make_unique<Pipeline>(ctx, a...);
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        pipeMs += t;
        if (t > 8) slow += " " + n;
        return p;
    }
    void reportPipes() const { say("pipelines: %zu in %.0f ms, over 8 ms:%s\n", pipes.size(), pipeMs, slow.empty() ? " none" : slow.c_str()); }
    Pipeline& pipe(const std::string& n, uint32_t bindings, uint32_t pushBytes = sizeof(Push)) {
        auto& p = pipes[n];
        if (!p) p = make(n,  spv + "/" + n + ".spv", bindings, pushBytes, std::map<uint32_t, int32_t>{{0, 8}, {1, 8}});
        return *p;
    }
    Pipeline& pipe(const std::string& n, const std::vector<Res>& r, uint32_t pushBytes) {  // images too
        auto& p = pipes[n];
        if (!p) {
            std::vector<VkDescriptorType> t;
            for (auto& x : r) t.push_back(x.type());
            p = make(n,  spv + "/" + n + ".spv", (uint32_t)r.size(), pushBytes, std::map<uint32_t, int32_t>{{0, 8}, {1, 8}}, t);
        }
        return *p;
    }
    // Pipeline `key` from shader n with float specialisation constants: id 16 + k = vals[k] (D92 gate weights)
    Pipeline& pipeSpec(const std::string& key, const std::string& n, const std::vector<Res>& r, uint32_t pushBytes, const float* vals, int count) {
        auto& p = pipes[key];
        if (!p) {
            std::vector<VkDescriptorType> t;
            for (auto& x : r) t.push_back(x.type());
            std::map<uint32_t, int32_t> sp{{0, 8}, {1, 8}};
            for (int k = 0; k < count; ++k) {
                int32_t bits;
                std::memcpy(&bits, &vals[k], 4);
                sp[16 + k] = bits;
            }
            p = make(n,  spv + "/" + n + ".spv", (uint32_t)r.size(), pushBytes, sp, t);
        }
        return *p;
    }
    std::vector<float> read(Image& t) {  // checks: the whole texture, four values per texel
        const int32_t s[2] = {(int32_t)t.width(), (int32_t)t.height()};
        auto b = buf((size_t)s[0] * s[1] * 4, "read back");
        Sequence q(ctx);
        std::vector<Res> r{Res(&t, Res::kNearest), b.get()};
        q.begin(), q.dispatch(pipe("dbg_read", r, 8), r, s, (uint32_t)(s[0] + 7) / 8, (uint32_t)(s[1] + 7) / 8), q.end(), q.submitAndWait();
        std::vector<float> v((size_t)s[0] * s[1] * 4);
        b->download(v.data(), v.size() * 4);
        return v;
    }
    std::unique_ptr<Image> img(int w, int h, VkFormat f, const char* n, int layers = 1) { return std::make_unique<Image>(ctx, (uint32_t)w, (uint32_t)h, f, n, (uint32_t)layers); }
    // Memory for the stages to come, fetched beside the first one (MemoryPool::reserve).
    void ahead(uint64_t bytes) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D, ii.format = VK_FORMAT_R16_UNORM, ii.extent = {64, 64, 1}, ii.mipLevels = ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT, ii.tiling = VK_IMAGE_TILING_OPTIMAL, ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImage t;
        if (vkCreateImage(ctx.device(), &ii, nullptr, &t) != VK_SUCCESS) return;
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(ctx.device(), t, &mr), vkDestroyImage(ctx.device(), t, nullptr);
        const uint32_t type = ctx.findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);   // as Image asks
        const uint64_t chunk = 128ull << 20;
        ctx.memory().reserve(type, chunk, (int)(bytes / chunk), ctx.hostVisible(type));
    }
    std::unique_ptr<Buffer> buf(size_t floats, const char* n, bool cpuReads = false) { return std::make_unique<Buffer>(ctx, floats * 4, n, cpuReads); }
};

// Strips of a stage, two on the way: the CPU fills and empties the buffers of one (index 0 or 1) while the GPU works on the other. Images are
// shared, the GPU takes the strips in order. Declare it after the buffers: an error waits for the GPU before they go.
class StripPair {
public:
    explicit StripPair(Gpu& g) : g_(g), q_{Sequence(g.ctx), Sequence(g.ctx)} {}
    ~StripPair() { if ((busy_[0] || busy_[1]) && !g_.ctx.dead) vkDeviceWaitIdle(g_.ctx.device()); }
    double ms = 0;                                   // GPU busy, wall
    std::function<void(const std::string&, double)> pass;   // time of each pass
    int slot() const { return n_ & 1; }              // buffers of the strip being prepared
    Sequence& begin() { Sequence& q = q_[slot()]; q.begin(), q.barrier(); return q; }
    // Sends the strip prepared in slot(); `after` runs when it is done. Then the strip before it is finished, which frees the next slot.
    void submit(std::function<void()> after) {
        const int s = slot();
        q_[s].end(), q_[s].submit(), busy_[s] = true, sent_[s] = Clock::now(), after_[s] = std::move(after);
        ++n_, finish(n_ & 1);
    }
    void finish() { finish(n_ & 1), finish((n_ + 1) & 1); }
private:
    using Clock = std::chrono::steady_clock;
    void finish(int s) {
        if (!busy_[s]) return;
        q_[s].wait(), busy_[s] = false;
        const auto t = Clock::now();
        ms += std::chrono::duration<double, std::milli>(t - std::max(sent_[s], last_)).count(), last_ = t;
        if (pass) for (auto& [k, v] : q_[s].scopeTimes()) pass(k, v);
        after_[s]();
    }
    Gpu& g_;
    Sequence q_[2];
    std::function<void()> after_[2];
    Clock::time_point sent_[2], last_{};
    bool busy_[2] = {};
    int n_ = 0;
};

}  // namespace mfsrv2
