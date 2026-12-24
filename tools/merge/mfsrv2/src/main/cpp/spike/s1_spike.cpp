// SPDX-License-Identifier: Apache-2.0
// M0 spike S1: run the six-node stub graph (Normalize -> Align -> KernelMap -> Robustness ->
// Merge -> Divide) on fixture buffers through the minimal framework, dump every node output
// as .npy for comparison with the NumPy reference (python/spike/s1_fixtures.py check).
//
// Usage: mfsrv2_s1 --spv DIR --fixtures DIR [--out DIR] [--device N|--device-name S]
//                  [--runs N] [--cache DIR] [--no-fp16] [--list]
#include "../framework/compute.hpp"
#include "../framework/npy.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

using namespace mfsrv2;

namespace {

struct Params {
    int F = 0, W = 0, H = 0, T = 16;
    float black = 64.f, white = 1023.f, invSigma2 = 400.f;
};

Params readParams(const std::string& path) {
    // Tiny "key value" text file written by the fixture generator.
    Params p;
    std::ifstream in(path);
    std::string k;
    while (in >> k) {
        if (k == "F") in >> p.F;
        else if (k == "W") in >> p.W;
        else if (k == "H") in >> p.H;
        else if (k == "T") in >> p.T;
        else if (k == "black") in >> p.black;
        else if (k == "white") in >> p.white;
        else if (k == "invSigma2") in >> p.invSigma2;
        else { std::string skip; in >> skip; }
    }
    return p;
}

struct State {
    Params p;
    int TX = 0, TY = 0;
    std::unique_ptr<Buffer> raw, norm, tmean, kmap, wgt, num, den, out;
};

uint32_t groups(int n, int wg) { return (uint32_t)((n + wg - 1) / wg); }

struct NormalizeNode : Node<State> {
    Pipeline& pipe;
    explicit NormalizeNode(Pipeline& p) : pipe(p) {}
    const char* name() const override { return "normalize"; }
    void record(Sequence& s, State& st) override {
        struct { int W, H, frame; float black, white; } pc{st.p.W, st.p.H, 0, st.p.black, st.p.white};
        for (int f = 0; f < st.p.F; ++f) {  // frame loop inside the node
            pc.frame = f;
            s.dispatch(pipe, {st.raw.get(), st.norm.get()}, &pc, groups(st.p.W, 8), groups(st.p.H, 8));
        }
    }
};

struct AlignNode : Node<State> {
    Pipeline& pipe;
    explicit AlignNode(Pipeline& p) : pipe(p) {}
    const char* name() const override { return "align"; }
    void record(Sequence& s, State& st) override {
        struct { int W, H, T, TX, TY, frame; } pc{st.p.W, st.p.H, st.p.T, st.TX, st.TY, 0};
        for (int f = 0; f < st.p.F; ++f) {
            pc.frame = f;
            s.dispatch(pipe, {st.norm.get(), st.tmean.get()}, &pc, st.TX, st.TY);
        }
    }
};

struct KernelMapNode : Node<State> {
    Pipeline& pipe;
    explicit KernelMapNode(Pipeline& p) : pipe(p) {}
    const char* name() const override { return "kernelmap"; }
    void record(Sequence& s, State& st) override {
        struct { int W, H; } pc{st.p.W, st.p.H};
        s.dispatch(pipe, {st.norm.get(), st.kmap.get()}, &pc, groups(st.p.W, 8), groups(st.p.H, 8));
    }
};

struct RobustnessNode : Node<State> {
    Pipeline& pipe;
    explicit RobustnessNode(Pipeline& p) : pipe(p) {}
    const char* name() const override { return "robustness"; }
    void record(Sequence& s, State& st) override {
        struct { int W, H, T, TX, TY; float invSigma2; } pc{st.p.W, st.p.H, st.p.T, st.TX, st.TY, st.p.invSigma2};
        s.dispatch(pipe, {st.tmean.get(), st.wgt.get()}, &pc, groups(st.p.W, 8), groups(st.p.H, 8), st.p.F);
    }
};

struct MergeNode : Node<State> {
    Pipeline& pipe;
    explicit MergeNode(Pipeline& p) : pipe(p) {}
    const char* name() const override { return "merge"; }
    void record(Sequence& s, State& st) override {
        struct { int W, H, F; } pc{st.p.W, st.p.H, st.p.F};
        s.dispatch(pipe, {st.norm.get(), st.kmap.get(), st.wgt.get(), st.num.get(), st.den.get()}, &pc,
                   groups(st.p.W, 8), groups(st.p.H, 8));
    }
};

struct DivideNode : Node<State> {
    Pipeline& pipe;
    explicit DivideNode(Pipeline& p) : pipe(p) {}
    const char* name() const override { return "divide"; }
    void record(Sequence& s, State& st) override {
        struct { int W, H; } pc{st.p.W, st.p.H};
        s.dispatch(pipe, {st.num.get(), st.den.get(), st.out.get()}, &pc, groups(st.p.W, 8), groups(st.p.H, 8));
    }
};

void dump(Buffer& b, const std::string& path, const std::vector<size_t>& shape) {
    size_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    b.download(v.data(), n * 4);
    saveNpyF32(path, shape, v.data());
}

}  // namespace

int main(int argc, char** argv) {
    std::string spv, fix, out = ".", cache;
    Context::Options opt;
    int runs = 5;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--spv") spv = next();
        else if (a == "--fixtures") fix = next();
        else if (a == "--out") out = next();
        else if (a == "--device") opt.deviceIndex = std::atoi(next().c_str());
        else if (a == "--device-name") opt.deviceNameMatch = next();
        else if (a == "--runs") runs = std::atoi(next().c_str());
        else if (a == "--cache") cache = next();
        else if (a == "--no-fp16") opt.enable16Bit = false;
        else if (a == "--validation") opt.validation = true;
        else if (a == "--list") {
            auto d = Context::listDevices();
            for (size_t k = 0; k < d.size(); ++k) std::printf("%zu: %s\n", k, d[k].c_str());
            return 0;
        } else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (spv.empty() || fix.empty()) { std::fprintf(stderr, "need --spv and --fixtures\n"); return 2; }
    opt.pipelineCachePath = cache;

    auto tc0 = std::chrono::steady_clock::now();
    Context ctx(opt);
    std::printf("context: %s\n", ctx.describe().c_str());

    State st;
    st.p = readParams(fix + "/params.txt");
    auto raw = loadNpyF32(fix + "/raw.npy");
    if (raw.shape.size() != 3 || (int)raw.shape[0] != st.p.F || (int)raw.shape[1] != st.p.H ||
        (int)raw.shape[2] != st.p.W) {
        std::fprintf(stderr, "raw.npy shape mismatch\n");
        return 1;
    }
    const size_t F = st.p.F, W = st.p.W, H = st.p.H;
    st.TX = (int)((W + st.p.T - 1) / st.p.T);
    st.TY = (int)((H + st.p.T - 1) / st.p.T);
    st.raw = std::make_unique<Buffer>(ctx, F * H * W * 4, "raw");
    st.norm = std::make_unique<Buffer>(ctx, F * H * W * 4, "norm");
    st.tmean = std::make_unique<Buffer>(ctx, F * st.TY * st.TX * 4, "tmean");
    st.kmap = std::make_unique<Buffer>(ctx, H * W * 4, "kmap");
    st.wgt = std::make_unique<Buffer>(ctx, F * H * W * 4, "wgt");
    st.num = std::make_unique<Buffer>(ctx, H * W * 4, "num");
    st.den = std::make_unique<Buffer>(ctx, H * W * 4, "den");
    st.out = std::make_unique<Buffer>(ctx, H * W * 4, "out");
    st.raw->upload(raw.data.data(), raw.data.size() * 4);

    std::map<uint32_t, int32_t> wg{{0, 8}, {1, 8}};
    Pipeline pNorm(ctx, spv + "/s1_normalize.spv", 2, 20, wg);
    Pipeline pAlign(ctx, spv + "/s1_tilestat.spv", 2, 24, wg);
    Pipeline pKmap(ctx, spv + "/s1_gradmap.spv", 2, 8, wg);
    Pipeline pRob(ctx, spv + "/s1_weight.spv", 2, 24, wg);
    Pipeline pMerge(ctx, spv + "/s1_accum.spv", 5, 12, wg);
    Pipeline pDiv(ctx, spv + "/s1_divide.spv", 3, 8, wg);
    double setupMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

    NormalizeNode n1(pNorm);
    AlignNode n2(pAlign);
    KernelMapNode n3(pKmap);
    RobustnessNode n4(pRob);
    MergeNode n5(pMerge);
    DivideNode n6(pDiv);
    Graph<State> g;
    for (Node<State>* n : std::initializer_list<Node<State>*>{&n1, &n2, &n3, &n4, &n5, &n6}) g.add(n);

    Sequence seq(ctx);
    std::vector<double> walls;
    std::map<std::string, std::vector<double>> per;
    for (int r = 0; r < std::max(1, runs); ++r) {
        g.record(seq, st);
        walls.push_back(seq.submitAndWait());
        for (auto& [k, v] : seq.scopeTimes()) per[k].push_back(v);
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::printf("setup_ms=%.1f dispatches=%u runs=%zu wall_median_ms=%.3f wall_first_ms=%.3f\n", setupMs,
                seq.dispatchCount(), walls.size(), med(walls), walls[0]);
    for (auto& [k, v] : per) std::printf("  gpu %-11s median_ms=%.3f\n", k.c_str(), med(v));

    dump(*st.norm, out + "/norm.npy", {F, H, W});
    dump(*st.tmean, out + "/tmean.npy", {F, (size_t)st.TY, (size_t)st.TX});
    dump(*st.kmap, out + "/kmap.npy", {H, W});
    dump(*st.wgt, out + "/wgt.npy", {F, H, W});
    dump(*st.num, out + "/num.npy", {H, W});
    dump(*st.den, out + "/den.npy", {H, W});
    dump(*st.out, out + "/out.npy", {H, W});
    std::printf("dumped node outputs to %s\n", out.c_str());
    return 0;
}
