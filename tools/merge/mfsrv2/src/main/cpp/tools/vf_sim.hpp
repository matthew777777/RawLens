// SPDX-License-Identifier: Apache-2.0
// A stand-in for the RAW viewfinder during a merge: its own Vulkan device and thread, one GPU pass of about 6 ms (calibrated)
// every 33.3 ms. A frame is on time if it is finished before the next one is due. Measures what the merge does to it.
#pragma once
#include "gpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace mfsrv2 {

class VfSim {
public:
    VfSim(const std::string& spv, int priority) {
        Context::Options o;
        o.priority = priority;
        g = std::make_unique<Gpu>(o, spv);
        b = g->buf((size_t)kW * kH, "vf"), b->fillZero();
        seq = std::make_unique<Sequence>(g->ctx);
        while (rounds < 4096) {                      // idle cost: at least 6 ms
            double best = 1e9;
            for (int i = 0; i < 6; ++i) best = std::min(best, frame());
            if (best >= 6) { idle = best; break; }
            rounds = best < 1.5 ? rounds * 2 : std::max(rounds + 1, (int)(rounds * 6.3 / best));
        }
        std::printf("viewfinder stand-in: %.1f ms per frame when idle, %s priority\n", idle, g->ctx.priority() > 0 ? "high" : "default");
    }
    void start() {
        stop = false;
        t = std::thread([this] {
            using C = std::chrono::steady_clock;
            auto due = C::now();
            while (!stop) {
                frame();
                const double late = std::chrono::duration<double, std::milli>(C::now() - due).count();
                ms.push_back(late);
                int skipped = 0;
                do due += std::chrono::microseconds(33333), ++skipped;
                while (C::now() > due);              // a late frame drops the ones it ran over, as a camera preview does
                dropped += skipped - 1;
                std::this_thread::sleep_until(due);
            }
        });
    }
    void finish(const char* label) {
        stop = true;
        t.join();
        if (ms.empty()) return;
        std::sort(ms.begin(), ms.end());
        auto q = [&](double p) { return ms[std::min(ms.size() - 1, (size_t)(p * (double)ms.size()))]; };
        const double total = (double)(ms.size() + (size_t)dropped);
        std::printf("viewfinder %s: %.1f fps, frame ready after %.1f ms (median), %.1f (95 %%), %.1f (worst), %d of %.0f frames dropped\n", label,
                    30.0 * (double)ms.size() / total, q(.5), q(.95), ms.back(), dropped, total);
        ms.clear(), dropped = 0;
    }

private:
    static constexpr int kW = 1280, kH = 960;
    double frame() {
        const int32_t pc[3] = {kW, kH, rounds};
        std::vector<Res> r{b.get()};
        seq->begin(), seq->dispatch(g->pipe("vf_load", r, 12), r, pc, kW / 8, kH / 8), seq->end();
        return seq->submitAndWait();
    }
    std::unique_ptr<Gpu> g;
    std::unique_ptr<Buffer> b;
    std::unique_ptr<Sequence> seq;
    int rounds = 1, dropped = 0;
    double idle = 0;
    std::atomic<bool> stop{false};
    std::thread t;
    std::vector<double> ms;
};

}  // namespace mfsrv2
