// SPDX-License-Identifier: Apache-2.0
// Context, pipelines by shader name (workgroup size 8 x 8 where the shader leaves it open) and FP32 buffers.
#pragma once
#include <chrono>
#include <cstring>
#include "../framework/compute.hpp"
#include "../mfsrv2_params.hpp"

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
    std::unique_ptr<Buffer> buf(size_t floats, const char* n, bool cpuReads = false) { return std::make_unique<Buffer>(ctx, floats * 4, n, cpuReads); }
};

}  // namespace mfsrv2
