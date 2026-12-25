// SPDX-License-Identifier: Apache-2.0
// Runs one fixture (python/native/check_nodes.py export) through the nodes after alignment, with the fixture's flow,
// noise model and Monte-Carlo tables, and writes every node output as .npy.
//   mfsrv2_nodes --fixture DIR --out DIR --backend cpu64|cpu32|vk|align64|align32|alignvk [--spv DIR] [--validation] [--own-flow] [--native] [--no-dump [--rgb-only]] [--max-mb N] [--fast [--strip ROWS]] [--cache DIR]
//   [--slice MS] [--priority -1|0|1] [--nice N]: stay out of the way of the viewfinder; [--vf 0|1]: measure it with a stand-in
// --own-flow: align first and merge with that, RAW to RGB; --native: also own noise model, tables, SNR and parameters (implies --own-flow): RAW and black / white only
#include "../cpu/align.hpp"
#include "../cpu/fft.hpp"
#include "../cpu/noise.hpp"
#include "../cpu/noisefit.hpp"
#include "../cpu/nodes.hpp"
#include "align_vk.hpp"
#include "warm.hpp"
#include "strip_vk.hpp"
#include "scene_gate_vk.hpp"
#include "select_vk.hpp"
#include "pk_vk.hpp"
#include "pixels.hpp"
#include "chroma_vk.hpp"
#include "night_vk.hpp"
#include "luma_dct_vk.hpp"
#include "track_vk.hpp"
#include "texture_vk.hpp"
#include "vf_sim.hpp"
#include "../framework/memguard.hpp"
#include "npy_io.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <sys/resource.h>
#include <map>
#include <memory>
#include <string>

using namespace mfsrv2;

namespace {

int stripRows = 256;  // --strip N: strip height of the fast merge in RAW rows
int robOpening = 0;   // --rob-open N: robustness morphology in fm_rfinal (0 = 5x5 min; 1 = max3+min7; 2 = max5+min13, raw px)
bool fast = false;    // --fast: the speed work (ledger D50+), measured against the M2 freeze
bool rgbOnly = false;  // --rgb-only: with --no-dump, still write rgb.npy
bool noDump = false;  // --no-dump: timing runs write no intermediate arrays
std::function<void(const Pixels&, int, int, bool, int, int)> resultSink;   // the app library takes the image (true: the clean Bayer candidate as RGB) instead of rgb.npy, rows [first, end)
bool wantClean = false;        // CFA RAW: only the clean candidate, no selector, no colour steps
std::string noiseReport;  // of the last runNoiseFit: "fit" or "known" or "weak" (not worth keeping), a and b of R, G, B, log(flat patches / fit)
cpu::Learned learned;  // --learned-noise a,b[,samples[,spread_a,spread_b]]: learned per-device green prior at this ISO (D90)

struct Fixture {
    int F = 0, H = 0, W = 0, S = 1, crossCheck = 0;
    double white = 1023, black[4] = {64, 64, 64, 64}, a[3], b[3];
    RawFile raw;
    Npy flow, gain, tables;
    Push push;
    cpu::AlignOptions align;
    bool greyFft = false;  // pure mode: IPOL Alg.3
    bool perChannel = true;
    int mcL = 500, mcTrials = 4000;
    double floor = 0;
    std::shared_ptr<KernelNet> net;                     // D122: started beside the alignment
    std::shared_ptr<VkAligner> aligner;                 // made while the CPU finishes the noise fit
    std::vector<cpu::Img<float>> motion;                // f.flow for the fast merge
    std::future<double> meanRaw;                        // mean of the reference frame, for its SNR
    std::shared_ptr<TrackVk> track;                     // D110: brightness images made while the frames are on the GPU for the alignment
};

Fixture loadFixture(const std::string& dir) {
    Fixture f;
    std::map<std::string, double> kv;
    std::ifstream in(dir + "/params.txt");
    std::string k;
    double v;
    while (in >> k >> v) kv[k] = v;
    auto get = [&](const std::string& n) {
        auto it = kv.find(n);
        if (it == kv.end()) npyFail(dir + "/params.txt", ("missing " + n).c_str());
        return it->second;
    };
    f.raw = mapRaw(dir + "/raw.npy");
    const RawFile& raw = f.raw;
    f.F = (int)raw.shape[0], f.H = (int)raw.shape[1], f.W = (int)raw.shape[2];
    f.flow = loadNpy(dir + "/flow.npy"), f.gain = loadNpy(dir + "/gain.npy"), f.tables = loadNpy(dir + "/mc_guide.npy");
    f.S = (int)get("s"), f.crossCheck = (int)get("cross_check"), f.white = get("white");
    for (int i = 0; i < 4; ++i) f.black[i] = get("black" + std::to_string(i));
    for (int i = 0; i < 3; ++i) f.a[i] = get("a" + std::to_string(i)), f.b[i] = get("b" + std::to_string(i));
    Push& p = f.push;
    p.W = f.W, p.H = f.H, p.S = f.S, p.T = (int)get("T"), p.NY = (int)f.flow.shape[1], p.NX = (int)f.flow.shape[2];
    p.L = (int)f.tables.shape[2] - 1;
    p.kDetail = (float)get("k_detail"), p.kDenoise = (float)get("k_denoise"), p.dTh = (float)get("D_th"), p.dTr = (float)get("D_tr");
    p.kStretch = (float)get("k_stretch"), p.kShrink = (float)get("k_shrink"), p.tBias = (float)get("t");
    p.sMoving = (float)get("s_moving"), p.sStatic = (float)get("s_static"), p.mTh = (float)get("M_th"), p.rMax = (float)get("r_max");
    for (int i = 0; i < 3; ++i) p.a[i] = (float)f.a[i], p.b[i] = (float)f.b[i];
    cpu::AlignOptions& o = f.align;
    f.greyFft = get("grey_fft") != 0, f.perChannel = get("per_channel") != 0, f.floor = get("floor");
    f.mcL = (int)get("mc_L"), f.mcTrials = (int)get("mc_trials");
    o.T = (int)get("grey_T"), o.zeroEdge = get("zero_edge") != 0, o.dual = get("dual") != 0, o.exposure = get("exposure") != 0;
    o.noiseGate = get("noise_gate") != 0, o.cameraPrior = get("camera_prior") != 0, o.consensus = get("consensus") != 0;
    if (const char* q = std::getenv("MFSRV2_CONS_GATE")) o.consensusGate = std::atof(q);   // D102, 0 = off (A/B)
    if (std::getenv("MFSRV2_NO_GRAIN_PRIOR")) o.grainPrior = false;  // D101 off (A/B)
    if (const char* q = std::getenv("MFSRV2_GRAIN_ODDS")) o.grainOdds = std::atof(q);
    if (std::getenv("MFSRV2_NO_LOCAL_PRIOR")) o.localPrior = false;   // D98 off (A/B)
    o.greyGain = get("grey_gain"), o.a = get("mosaic_a"), o.b = get("mosaic_b"), o.floor = get("floor");
    for (int i = 0; i < cpu::kLevels; ++i) o.pyrGain[i] = get("pyr_gain" + std::to_string(i)), o.pyrCorr[i] = get("pyr_corr" + std::to_string(i));
    return f;
}

template <class R>
void save(const std::string& dir, const std::string& name, const cpu::Img<R>& m) {
    std::vector<size_t> s{(size_t)m.h, (size_t)m.w};
    if (m.c > 1) s.push_back((size_t)m.c);
    saveNpy(dir + "/" + name + ".npy", s, m.v);
}
VkAligner::Raw rawOf(const Fixture& f) {
    VkAligner::Raw r;
    double t[3];
    cpu::halfbandTaps(t);
    for (int i = 0; i < 3; ++i) r.taps[i] = (float)t[i];
    for (int i = 0; i < 4; ++i) r.black[i] = (float)f.black[i];
    r.white = (float)f.white;
    return r;
}
template <class R>
cpu::Img<R> flowOf(const Fixture& f, int n) {  // n = moving frame 1..F-1
    cpu::Img<R> o(f.push.NY, f.push.NX, 2);
    auto all = f.flow.as<R>();
    std::copy_n(all.begin() + (ptrdiff_t)o.v.size() * (n - 1), o.v.size(), o.v.begin());
    return o;
}

// ---------------------------------------------------------------- C++ twins
template <class R>
void runCpu(const Fixture& f, const std::string& out) {
    using I = cpu::Img<R>;
    const Push p0 = f.push;
    auto J = [&](int n) {
        std::vector<uint16_t> r(f.raw.begin() + (ptrdiff_t)n * f.H * f.W, f.raw.begin() + (ptrdiff_t)(n + 1) * f.H * f.W);
        return cpu::normalize<R>(r, f.H, f.W, f.black, f.white);
    };
    cpu::Tables<R> tab{p0.L, f.tables.as<R>()};
    I J1 = J(0), mu1, sg1, num(f.H * f.S, f.W * f.S, 3), den(f.H * f.S, f.W * f.S, 3), Rc(f.H, f.W);
    cpu::localStats(cpu::guide(J1, R(1)), mu1, sg1);
    save(out, "J_0", J1), save(out, "grey_0", cpu::greyFir(J1)), save(out, "mu_0", mu1), save(out, "sigma_0", sg1);
    auto gains = f.gain.as<double>();
    for (int n = 1; n < f.F; ++n) {
        Push p = p0;
        p.gain = (float)gains[n - 1];
        R g = R(gains[n - 1]);
        I Jn = J(n), fl = flowOf<R>(f, n), M = cpu::flowSpan(fl), gd = cpu::guide(Jn, g), mun, sgn;
        cpu::localStats(gd, mun, sgn);
        I R0 = cpu::robustness(mu1, sg1, mun, fl, M, tab, p, 0), r = cpu::erode5(R0);
        if (f.crossCheck)
            r = cpu::crossTile(r, cpu::erode5(cpu::robustness(mu1, sg1, mun, fl, M, tab, p, 1)),
                               cpu::erode5(cpu::robustness(mu1, sg1, mun, fl, M, tab, p, 2)), p);
        I Z = cpu::gatRggb(Jn, f.a, f.b), om = cpu::kernelMap(Z, p);
        cpu::Img<R> Jg = Jn;
        for (auto& x : Jg.v) x /= g;
        p.gain = 1;
        cpu::accumulate(num, den, Rc, Jg, om, fl, r, p);
        std::string s = "_" + std::to_string(n);
        save(out, "grey" + s, cpu::greyFir(Jn)), save(out, "gat" + s, Z), save(out, "omega" + s, om), save(out, "guide" + s, gd);
        save(out, "R" + s, R0), save(out, "r" + s + "_final", r), save(out, "span" + s, M);
    }
    save(out, "num_moving", num), save(out, "den_moving", den), save(out, "Rc", Rc);
    I om1 = cpu::kernelMap(cpu::gatRggb(J1, f.a, f.b), p0), few(num.h, num.w), rgb = num;
    cpu::accumulateReference(num, den, few, Rc, J1, om1, p0);
    for (size_t i = 0; i < rgb.v.size(); ++i) rgb.v[i] = num.v[i] / den.v[i];
    save(out, "omega_0", om1), save(out, "num", num), save(out, "den", den), save(out, "fallback", few), save(out, "rgb", rgb);
}

// ---------------------------------------------------------------- alignment alone (grey.npy, if given, replaces N6)
const char* kernelNetWeights(const Fixture& f) {   // null: no learned kernels for this burst
    const char* w = std::getenv("MFSRV2_KERNELNET");
    return w && *w && !std::getenv("MFSRV2_NO_KERNELNET") && (!noDump || rgbOnly) && f.perChannel && f.F > 2 && !std::getenv("MFSRV2_NO_DEMOSAIC") && !wantClean &&
           f.a[0] + f.a[1] + f.a[2] > 0 ? w : nullptr;                              // no rise of noise with brightness = the noise fit failed (nothing flat in the scene)
}

constexpr int kNetLate = 3;                        // strips of the kernel network kept for the end of the alignment
template <class R>
void runAlign(Fixture& f, const std::string& dir, const std::string& out, Gpu* gpu) {  // writes the flow and puts it into f
    using I = cpu::Img<R>;
    const size_t N = (size_t)f.H * f.W;
    std::vector<R> given;
    if (std::ifstream(dir + "/grey.npy").good()) given = loadNpy(dir + "/grey.npy").as<R>();
    auto greyOf = [&](int n) {
        if (!given.empty()) {
            I g(f.H, f.W);
            std::copy_n(given.begin() + (ptrdiff_t)(N * n), N, g.v.begin());
            return g;
        }
        std::vector<uint16_t> r(f.raw.begin() + (ptrdiff_t)(N * n), f.raw.begin() + (ptrdiff_t)(N * (n + 1)));
        I J = cpu::normalize<R>(r, f.H, f.W, f.black, f.white);
        return f.greyFft ? cpu::fftLowpass(J) : cpu::greyFir(J);
    };
    const bool direct = gpu && fast && !f.greyFft;  // RAW -> grey on the GPU
    std::vector<I> grey;
    for (int n = 0; n < f.F && !direct; ++n) grey.push_back(greyOf(n));
    if (!noDump && !direct) save(out, "align_grey_0", grey[0]), save(out, "align_grey_1", grey[1]);
    std::vector<cpu::FrameFlow> flows;
    auto t0 = std::chrono::steady_clock::now();
    std::shared_ptr<VkAligner> vk;
    if constexpr (std::is_same_v<R, float>)
        if (gpu) {
            if (const char* w = direct ? kernelNetWeights(f) : nullptr) {      // needs the reference and the noise alone: strips of it fill the gaps of the alignment
                f.net = std::make_shared<KernelNet>();
                if (f.net->load(w, f.S)) f.net->start(*gpu, StripMerger::pushOf(f.push, f.black, f.white), f.raw.data());
                else f.net.reset();
            }
            if (f.aligner && f.aligner->tile() == f.align.T) vk = std::move(f.aligner), vk->noiseModel(f.align.a, f.align.b);
            else f.aligner.reset(), vk = std::make_shared<VkAligner>(*gpu, f.align, f.H, f.W, fast);
            vk->deferConsensus = direct;
            if (direct && f.perChannel && f.F > 2 && !std::getenv("MFSRV2_NO_TRACK") && !std::getenv("MFSRV2_TRACK_CPU") && !std::getenv("MFSRV2_TRACK_LATE")) {
                f.track = std::make_shared<TrackVk>();
                vk->also = [&f, gpu, t = f.track.get()](Sequence& q, Buffer& raw, int n, float gain) {
                    t->grey(*gpu, q, raw, n, f.H, f.W, gain, (float)f.black[0], (float)f.white, (f.a[0] + 2 * f.a[1] + f.a[2]) / 4, (f.b[0] + 2 * f.b[1] + f.b[2]) / 4);
                };
            }
            std::vector<std::future<void>> smooth;      // D43 of a finished frame on the CPU while the GPU aligns the others
            if (direct) {
                flows.resize((size_t)f.F - 1), f.motion.clear(), f.motion.resize((size_t)f.F - 1);
                auto beside = [&f] { if (f.net && f.net->left() > kNetLate) f.net->step(); };   // the last strips run while the CPU smooths the last frames
                vk->reference(f.raw.data(), rawOf(f));
                beside();
                vk->frames([&](int n) { return f.raw.data() + (size_t)n * N; }, f.F - 1, rawOf(f), beside, [&](int n, cpu::FrameFlow&& a) {
                    flows[(size_t)n - 1] = std::move(a), smooth.push_back(std::async(std::launch::async, [&, i = (size_t)n - 1] {
                        vk->finish(flows[i]);
                        const auto& v = flows[i].flow;
                        cpu::Img<float> m(v.ny, v.nx, 2);
                        for (size_t k = 0; k < v.v.size(); ++k) m.v[2 * k] = (float)v.v[k].x, m.v[2 * k + 1] = (float)v.v[k].y;
                        f.motion[i] = std::move(m);
                    }));
                });
            } else {
                auto b = gpu->buf(N, "grey in");
                for (int n = 0; n < f.F; ++n) {
                    b->upload(grey[(size_t)n].v.data(), N * 4);
                    if (n) flows.push_back(vk->frame(*b));
                    else vk->reference(*b);
                }
            }
            for (auto& t : smooth) {
                while (f.net && t.wait_for(std::chrono::microseconds(500)) != std::future_status::ready) f.net->step();
                t.get();
            }
        }
    if (!gpu) {
        cpu::RefAlign<R> ref(grey[0], f.align);
        for (int n = 1; n < f.F; ++n) flows.push_back(cpu::alignFrame(ref, grey[(size_t)n], f.align));
    }
    say("align ms: %.1f for %d frames", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), f.F - 1);
    if (vk) {
        say(" (cpu part %.1f; gpu", vk->cpuMs);
        for (auto& [k, t] : vk->ms) say(" %s %.2f,", k.c_str(), t);
        say(")");
        if (std::getenv("MFSRV2_ALIGN_STATS")) { say(" [wall"); for (auto& [k, t] : vk->sect) say(" %s %.1f,", k.c_str(), t); say("]"); }
    }
    say("\n");
    std::vector<double> bm, ic, fl, gain;
    if (!f.motion.empty() && noDump) {                                              // the merge reads the motion from memory
        for (auto& a : flows) gain.push_back(a.gain);
        f.gain = {{gain.size()}, "f8", std::vector<char>((const char*)gain.data(), (const char*)(gain.data() + gain.size()))};
        return;
    }
    for (auto& a : flows) {
        for (size_t i = 0; i < a.flow.v.size(); ++i) {
            bm.insert(bm.end(), {(double)a.bm.v[i].x, (double)a.bm.v[i].y});
            ic.insert(ic.end(), {a.ica.v[i].x, a.ica.v[i].y}), fl.insert(fl.end(), {a.flow.v[i].x, a.flow.v[i].y});
        }
        gain.push_back(a.gain);
    }
    const std::vector<size_t> s{flows.size(), (size_t)flows[0].flow.ny, (size_t)flows[0].flow.nx, 2};
    saveNpy(out + "/bm_flow.npy", s, bm), saveNpy(out + "/ica_flow.npy", s, ic), saveNpy(out + "/flow.npy", s, fl);
    saveNpy(out + "/gain.npy", {flows.size()}, gain);
    f.flow = loadNpy(out + "/flow.npy"), f.gain = loadNpy(out + "/gain.npy");
}

// ---------------------------------------------------------------- N3: the burst's noise model (noise_area.npy if given: the wider
// area real crops are measured on, else the burst itself). With apply it replaces the fixture's model (pure mode: one mosaic model).
double meanOf(const Fixture& f) {
    double mean = 0;
    for (int y = 0; y < f.H; ++y) {
        const uint16_t* r = f.raw.data() + (size_t)y * f.W;
        const double *b = f.black + 2 * (y & 1), s0 = f.white - b[0], s1 = f.white - b[1];
        for (int x = 0; x < f.W; ++x) mean += x & 1 ? ((double)r[x] - b[1]) / s1 : ((double)r[x] - b[0]) / s0;
    }
    return mean / ((double)f.H * f.W);
}

// MFSRV2_KNOWN_NOISE = a_r,a_g,a_b,b_r,b_g,b_b,ratio,spread
cpu::Known knownNoise() {
    cpu::Known k;
    const char* e = std::getenv("MFSRV2_KNOWN_NOISE");
    double* const v[8] = {k.m.a, k.m.a + 1, k.m.a + 2, k.m.b, k.m.b + 1, k.m.b + 2, &k.ratio, &k.spread};
    for (int i = 0; e && i < 8; ++i) {
        char* end = nullptr;
        *v[i] = std::strtod(e, &end);
        if (end == e || !std::isfinite(*v[i]) || (i != 6 && !(*v[i] > 0)) || (i < 7 && *end != ',')) return {};
        e = end + 1, k.on = i == 7;
    }
    k.m.source = "known from earlier bursts";
    return k;
}

void runNoiseFit(Fixture& f, const std::string& dir, const std::string& out, bool apply, Gpu* gpu = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    noiseReport.clear();
    if (gpu && fast && apply) {
        gpu->ahead((uint64_t)f.H * f.W * (uint64_t)(40 + f.F));                    // what the alignment and the tracker hold; the strip merge needs a little more
        f.meanRaw = std::async(std::launch::async, [&f] { return meanOf(f); });
    }
    // The flat patches of the first two frames of each band, read in place: the check of a noise known from earlier bursts. Its reading is kept with every fit.
    const bool banded = fast && !std::ifstream(dir + "/noise_area.npy").good() && (size_t)f.H * f.W > (size_t)2048 * 2048 && !std::getenv("MFSRV2_NOISE_FULL");
    const int bandH = std::min((int)(2048 * 2048 / 4 / f.W) / 32 * 32, f.H / 4 / 32 * 32);
    auto bandRow = [&](int a) { return (int)((a + 0.5) * f.H / 4 - bandH / 2) & ~1; };
    auto look = [&] {
        const int bands = banded ? 4 : 1, bh = banded ? bandH : f.H;
        std::vector<cpu::nf::Frame> two((size_t)bands * 2);
        cpu::rows((int)two.size(), [&](int i) {
            two[(size_t)i] = cpu::frameOf(f.raw.data() + ((size_t)(i & 1) * f.H + (banded ? bandRow(i / 2) : 0)) * f.W, bh, f.W, f.black, f.white);
        });
        const double mu = cpu::noiseLevel(two, (size_t)bands);
        cpu::NoiseFit r;
        try {
            r = cpu::fitBurst(two, f.floor);
        } catch (const std::runtime_error&) { r.b[0] = NAN; }                         // nothing to compare with: the known noise is not used, the fit not kept
        return std::pair(r, mu);
    };
    const cpu::Known known = gpu && fast ? knownNoise() : cpu::Known{};
    auto ahead = [&] {
        if (!gpu || !apply || !f.perChannel || f.aligner) return;
        cpu::AlignOptions o = f.align;
        o.T = 16;                                                                     // 16 px tiles whatever the noise (D69)
        f.aligner = std::make_shared<VkAligner>(*gpu, o, f.H, f.W, true);
    };
    std::pair<cpu::NoiseFit, double> seen;
    bool kept = false;
    if (known.on) {
        auto check = std::async(std::launch::async, look);
        ahead(), seen = check.get(), kept = known.agrees(seen.first, seen.second, f.floor);
        if (!kept) say("noise known from earlier bursts does not fit this one\n");
    }
    std::vector<uint16_t> area;
    int n = f.F, h = f.H, w = f.W;
    if (std::ifstream(dir + "/noise_area.npy").good()) {
        Npy a = loadNpy(dir + "/noise_area.npy");
        area = a.as<uint16_t>(), n = (int)a.shape[0], h = (int)a.shape[1], w = (int)a.shape[2];
    }
    int areas = 1;
    if (banded && !kept) {
        // a large frame is sampled in four full-width bands spread over its height: the centre alone was up to 14 % off (F40)
        const int bh = bandH;
        n = std::min(n, 6), areas = 4;
        area.resize((size_t)areas * n * bh * w);
        for (int a = 0; a < areas; ++a) {
            const int y0 = bandRow(a);
            cpu::rows(n, [&](int k) { std::copy_n(f.raw.data() + ((size_t)k * h + y0) * w, (size_t)bh * w, area.data() + ((size_t)a * n + k) * bh * w); });
        }
        h = bh;
    }
    const uint16_t* src = area.empty() ? f.raw.data() : area.data();
    std::vector<cpu::nf::Frame> F(kept ? 0 : (size_t)areas * std::min(n, 6));
    auto masks = [&] { cpu::rows((int)F.size(), [&](int k) { F[(size_t)k] = cpu::frameOf(src + (size_t)k * h * w, h, w, f.black, f.white); }); };
    cpu::NoiseTrace tr;
    cpu::FlowFn flowFn = cpu::cpuFlow;
    cpu::NoiseFit m;
    if (kept) m = known.m, tr.first = seen.first;
    else if (gpu && fast && F.size() / areas > 1) {                                       // the flat patches of single frames on the CPU while the GPU aligns the frames
        auto single = std::async(std::launch::async, [&] {
            masks();
            const cpu::NoiseFit r = cpu::fitBurst(F, f.floor);
            const double mu = cpu::noiseLevel(F, (size_t)areas);
            if (!known.on) seen = look();
            return std::pair(r, mu);
        });
        {
            VkAligner vk(*gpu, cpu::noiseAlign(), h, w, true);
            vk.icaOnly = true;
            const size_t N = (size_t)h * w, per = F.size() / areas;
            for (size_t k = 0; k < F.size(); k += per) {
                vk.reference(src + k * N, rawOf(f));
                for (auto& q : vk.icaBatch(src + (k + 1) * N, N, (int)per - 1, rawOf(f))) tr.flow.push_back(std::move(q.ica));
            }
        }
        const auto one = single.get();
        tr.first = one.first;
        auto pairs = std::async(std::launch::async, [&] { return cpu::chooseNoise(F, f.floor, (size_t)areas, one.first, tr.flow, one.second); });
        ahead(), m = pairs.get();
        m = cpu::resolveLearned(m, learned);
    } else {
        masks();
        if (gpu)  // the GPU aligner (FP32); the flow decides which frame pairs count as whole-pixel shifts
        flowFn = [gpu](const std::vector<cpu::nf::Frame>& F, const cpu::AlignOptions& o) {
            const int H = F[0].h, W = F[0].w;
            VkAligner vk(*gpu, o, H, W);
            auto b = gpu->buf((size_t)H * W, "noise grey");
            std::vector<cpu::Grid<cpu::V2>> flow;
            for (size_t k = 0; k < F.size(); ++k) {
                cpu::Img<float> J(H, W);
                for (size_t i = 0; i < J.v.size(); ++i) J.v[i] = (float)F[k].at(i);
                cpu::Img<float> g = cpu::greyFir(J);
                b->upload(g.v.data(), g.v.size() * 4);
                if (k) flow.push_back(vk.frame(*b).ica);
                else vk.reference(*b);
            }
            return flow;
        };
        m = cpu::resolveLearned(cpu::estimateNoise(std::move(F), f.floor, 6, &tr, flowFn, (size_t)areas), learned);
    }
    if (gpu && fast) {                                                                // for the caller's store
        bool good = !kept && m.source.find("0.0625") != std::string::npos;            // enough pairs a whole pixel apart, a line that rises in every colour
        for (int c = 0; c < 3; ++c) good = good && m.a[c] > 0 && m.b[c] > 0;
        const double r = std::log(cpu::noiseAt(seen.first, seen.second, f.floor) / cpu::noiseAt(m, seen.second, f.floor));
        char b[256];
        std::snprintf(b, sizeof b, "%s %.9g %.9g %.9g %.9g %.9g %.9g %.6g", kept ? "known" : good && std::isfinite(r) ? "fit" : "weak", m.a[0], m.a[1], m.a[2], m.b[0], m.b[1], m.b[2], r);
        noiseReport = b;
        say("noise report: %s, at %.4f\n", b, seen.second);
    }
    if (!noDump) saveNpy(out + "/noise_first.npy", {2, 3}, std::vector<double>{tr.first.a[0], tr.first.a[1], tr.first.a[2], tr.first.b[0], tr.first.b[1], tr.first.b[2]});
    std::vector<double> fl;
    for (auto& g : tr.flow) for (auto& v : g.v) fl.insert(fl.end(), {v.x, v.y});
    if (!noDump && !tr.flow.empty()) saveNpy(out + "/noise_flow.npy", {tr.flow.size(), (size_t)tr.flow[0].ny, (size_t)tr.flow[0].nx, 2}, fl);
    if (!f.perChannel) {
        const double a = 0.25 * m.a[0] + 0.5 * m.a[1] + 0.25 * m.a[2], b = 0.25 * m.b[0] + 0.5 * m.b[1] + 0.25 * m.b[2];
        for (int c = 0; c < 3; ++c) m.a[c] = a, m.b[c] = b;
    }
    say("noise fit ms: %.1f, %s\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), m.source.c_str());
    saveNpy(out + "/noise_a.npy", {3}, std::vector<double>(m.a, m.a + 3)), saveNpy(out + "/noise_b.npy", {3}, std::vector<double>(m.b, m.b + 3));
    if (!apply) return;
    for (int c = 0; c < 3; ++c) f.a[c] = m.a[c], f.b[c] = m.b[c], f.push.a[c] = (float)m.a[c], f.push.b[c] = (float)m.b[c];
    f.align.a = 0.25 * m.a[0] + 0.5 * m.a[1] + 0.25 * m.a[2], f.align.b = 0.25 * m.b[0] + 0.5 * m.b[1] + 0.25 * m.b[2];
}

// ---------------------------------------------------------------- N4, N5: tables, SNR and parameters from the noise model alone
// Writes them and, with apply, uses them in place of the fixture's (the tile size too, so the flow must be native then).
void runNoise(Fixture& f, const std::string& out, bool apply) {
    auto t0 = std::chrono::steady_clock::now();
    const double am = 0.25 * f.a[0] + 0.5 * f.a[1] + 0.25 * f.a[2], bm = 0.25 * f.b[0] + 0.5 * f.b[1] + 0.25 * f.b[2];
    auto table = [&](double a, double b, uint64_t seed, int spp) {
        return fast ? cpu::curveTable(a, b, f.mcL, spp, f.floor) : cpu::monteCarlo(a, b, f.mcL, f.mcTrials, seed, spp, f.floor);
    };
    cpu::McCurve mos = table(am, bm, 0, 1), g[3];
    for (int c = 0; c < 3; ++c) g[c] = table(f.a[c], f.b[c], (uint64_t)c, c == 1 && f.perChannel ? 2 : 1);
    const size_t n1 = (size_t)f.mcL + 1;
    const double mean = f.meanRaw.valid() ? f.meanRaw.get() : meanOf(f);
    double snr = mean / cpu::interp(mos.sigma, mean);
    say("reference SNR %.1f\n", snr);
    if (f.perChannel && !std::getenv("MFSRV2_IPOL_SCHEDULE")) snr *= std::sqrt((double)f.F);   // D73: kernels from the merged image's noise
    if (const char* e = std::getenv("MFSRV2_SNR")) snr = std::atof(e);   // test: force the noise schedule
    auto p = cpu::schedule(snr);
    if (f.perChannel && !std::getenv("MFSRV2_IPOL_TILES")) p["T"] = 16;
    if (f.perChannel && !std::getenv("MFSRV2_IPOL_KERNELS")) p["k_detail"] *= std::getenv("MFSRV2_KDET_X") ? std::atof(std::getenv("MFSRV2_KDET_X")) : 0.72, p["k_denoise"] *= std::getenv("MFSRV2_KDEN_X") ? std::atof(std::getenv("MFSRV2_KDEN_X")) : 1.3;   // D78: thin in texture (1x mush), wider in flat areas
    if (const char* e = std::getenv("MFSRV2_KDETAIL")) p["k_detail"] = std::atof(e);    // test switches: kernel size
    if (const char* e = std::getenv("MFSRV2_KDENOISE")) p["k_denoise"] = std::atof(e);   // D69: 16 px tiles at every light level (paper mode keeps IPOL's)
    say("noise ms: %.1f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    std::vector<double> tm, tg, sm, sg, prm;
    for (auto* v : {&mos.sigma, &mos.d}) tm.insert(tm.end(), v->begin(), v->end());
    for (auto* v : {&mos.sigmaSe, &mos.dSe}) sm.insert(sm.end(), v->begin(), v->end());
    for (auto& c : g) {
        for (auto* v : {&c.sigma, &c.d}) tg.insert(tg.end(), v->begin(), v->end());
        for (auto* v : {&c.sigmaSe, &c.dSe}) sg.insert(sg.end(), v->begin(), v->end());
    }
    for (auto& [k, v] : p) prm.push_back(v);  // std::map: sorted names, as the fixture's params
    saveNpy(out + "/mc_mosaic.npy", {2, n1}, tm), saveNpy(out + "/mc_mosaic_se.npy", {2, n1}, sm);
    saveNpy(out + "/mc_guide.npy", {3, 2, n1}, tg), saveNpy(out + "/mc_guide_se.npy", {3, 2, n1}, sg);
    saveNpy(out + "/params.npy", {prm.size()}, prm), saveNpy(out + "/snr.npy", {1}, std::vector<double>{snr});
    if (!apply) return;
    f.tables = loadNpy(out + "/mc_guide.npy");
    Push& q = f.push;
    q.T = (int)p["T"], q.kDetail = (float)p["k_detail"], q.kDenoise = (float)p["k_denoise"], q.dTh = (float)p["D_th"], q.dTr = (float)p["D_tr"];
    f.align.T = q.T;  // grey step 1 (FIR and FFT grey)
    q.NY = (f.H + q.T - 1) / q.T, q.NX = (f.W + q.T - 1) / q.T;
}

// ---------------------------------------------------------------- Vulkan
void saveBuf(const std::string& dir, const std::string& name, Buffer& b, int h, int w, int c, int stride) {
    std::vector<float> t((size_t)h * w * stride);
    b.download(t.data(), t.size() * 4);
    cpu::Img<float> o(h, w, c);
    for (size_t i = 0; i < (size_t)h * w; ++i)
        for (int k = 0; k < c; ++k) o.v[i * c + k] = t[i * stride + k];
    save(dir, name, o);
}

void runVk(const Fixture& f, const std::string& out, Gpu& g, bool dump) {
    const int H = f.H, W = f.W, QH = H / 2, QW = W / 2, OH = H * f.S, OW = W * f.S;
    const size_t N = (size_t)H * W, Q = N / 4, O = (size_t)OH * OW, T = (size_t)f.push.NX * f.push.NY;
    auto raw = g.buf((N + 1) / 2, "raw"), J = g.buf(N, "J"), tmp = g.buf(N, "tmp"), grey = g.buf(N, "grey"), gd = g.buf(Q * 4, "guide");
    auto mu1 = g.buf(Q * 4, "mu1"), sg1 = g.buf(Q * 4, "sg1"), mun = g.buf(Q * 4, "mun"), sgn = g.buf(Q * 4, "sgn");
    auto Z = g.buf(Q, "gatq"), om = g.buf(Q * 4, "omega"), flow = g.buf(T * 2, "flow"), span = g.buf(T, "span");
    auto tab = g.buf(f.tables.count(), "tables"), Rc = g.buf(N, "Rc");
    std::unique_ptr<Buffer> R0[3], r[4];
    for (auto& b : R0) b = g.buf(N, "R");
    for (auto& b : r) b = g.buf(N, "r");
    auto num = g.buf(O * 4, "num"), den = g.buf(O * 4, "den"), rgb = g.buf(O * 4, "rgb");
    num->fillZero(), den->fillZero(), Rc->fillZero();
    auto t = f.tables.as<float>();
    tab->upload(t.data(), t.size() * 4);
    double taps[3];
    cpu::halfbandTaps(taps);

    Sequence seq(g.ctx);
    std::map<std::string, double> ms;
    auto run = [&](const std::string& scope, const std::string& sh, std::vector<Res> b, const Push& p, int w, int h) {
        seq.beginScope(scope);
        seq.dispatch(g.pipe(sh, (uint32_t)b.size()), b, &p, (uint32_t)(w + 7) / 8, (uint32_t)(h + 7) / 8);
        seq.endScope();
        seq.barrier();
    };
    auto submit = [&] {
        seq.end();
        seq.submitAndWait();
        for (auto& [k, v] : seq.scopeTimes()) ms[k] += v;
    };
    auto front = [&](int n, Push p) {  // raw -> J, kernel map, guide
        raw->upload(f.raw.data() + (size_t)n * N, N * 2);
        Push pn = p;
        for (int i = 0; i < 3; ++i) pn.a[i] = (float)f.black[i];
        pn.b[0] = (float)f.black[3], pn.b[1] = (float)f.white;
        run("normalize", "normalize", {raw.get(), J.get()}, pn, W, H);
        Push pg = p;
        for (int i = 0; i < 3; ++i) pg.a[i] = (float)taps[i];
        pg.mode = 1;
        run("grey", "grey_fir", {J.get(), tmp.get()}, pg, W, H);
        pg.mode = 0;
        run("grey", "grey_fir", {tmp.get(), grey.get()}, pg, W, H);
        run("kernel", "gat_quad", {J.get(), Z.get()}, p, QW, QH);
        run("kernel", "omega", {Z.get(), om.get()}, p, QW, QH);
        run("guide", "guide", {J.get(), gd.get()}, p, QW, QH);
    };
    Push p = f.push;
    seq.begin();
    front(0, p);
    run("stats", "stats", {gd.get(), mu1.get(), sg1.get()}, p, QW, QH);
    submit();
    if (dump) {
        saveBuf(out, "J_0", *J, H, W, 1, 1), saveBuf(out, "grey_0", *grey, H, W, 1, 1), saveBuf(out, "omega_0", *om, QH, QW, 3, 4);
        saveBuf(out, "mu_0", *mu1, QH, QW, 3, 4), saveBuf(out, "sigma_0", *sg1, QH, QW, 3, 4);
    }
    auto gains = f.gain.as<float>();
    for (int n = 1; n < f.F; ++n) {
        auto fl = flowOf<float>(f, n), M = cpu::flowSpan(fl);
        flow->upload(fl.v.data(), fl.v.size() * 4), span->upload(M.v.data(), M.v.size() * 4);
        p.gain = gains[n - 1];
        seq.begin();
        front(n, p);
        run("stats", "stats", {gd.get(), mun.get(), sgn.get()}, p, QW, QH);
        for (int m = 0; m < (f.crossCheck ? 3 : 1); ++m) {
            Push q = p;
            q.mode = m;
            run("robust", "robust", {mu1.get(), sg1.get(), mun.get(), flow.get(), span.get(), tab.get(), R0[m].get()}, q, W, H);
            q.mode = 0;
            run("erode", "erode", {R0[m].get(), R0[m].get(), tmp.get()}, q, W, H);
            q.mode = 1;
            run("erode", "erode", {tmp.get(), R0[m].get(), r[m].get()}, q, W, H);
        }
        Buffer* rf = r[0].get();
        if (f.crossCheck) {
            run("cross", "cross_tile", {r[0].get(), r[1].get(), r[2].get(), r[3].get()}, p, W, H);
            rf = r[3].get();
        }
        run("merge", "accumulate", {J.get(), om.get(), flow.get(), rf, num.get(), den.get()}, p, OW, OH);
        run("merge", "add_rc", {rf, Rc.get()}, p, W, H);
        submit();
        if (dump) {
            std::string s = "_" + std::to_string(n);
            saveBuf(out, "grey" + s, *grey, H, W, 1, 1), saveBuf(out, "gatq" + s, *Z, QH, QW, 1, 1), saveBuf(out, "omega" + s, *om, QH, QW, 3, 4);
            saveBuf(out, "guide" + s, *gd, QH, QW, 3, 4), saveBuf(out, "R" + s, *R0[0], H, W, 1, 1), saveBuf(out, "r" + s + "_final", *rf, H, W, 1, 1);
            save(out, "span" + s, M);
        }
    }
    if (dump) saveBuf(out, "num_moving", *num, OH, OW, 3, 4), saveBuf(out, "den_moving", *den, OH, OW, 3, 4), saveBuf(out, "Rc", *Rc, H, W, 1, 1);
    p.gain = 1;
    seq.begin();
    front(0, p);
    run("reference", "reference", {J.get(), om.get(), Rc.get(), num.get(), den.get(), rgb.get()}, p, OW, OH);
    submit();
    if (dump) {
        saveBuf(out, "num", *num, OH, OW, 3, 4), saveBuf(out, "den", *den, OH, OW, 3, 4), saveBuf(out, "rgb", *rgb, OH, OW, 3, 4);
        std::vector<float> a(O * 4);
        num->download(a.data(), a.size() * 4);
        cpu::Img<float> few(OH, OW);
        for (size_t i = 0; i < O; ++i) few.v[i] = a[4 * i + 3];
        save(out, "fallback", few);
    } else {  // timing runs: a sanity summary instead of the image
        std::vector<float> a(O * 4);
        rgb->download(a.data(), a.size() * 4);
        double m[3] = {};
        size_t bad = 0;
        for (size_t i = 0; i < O; ++i)
            for (int c = 0; c < 3; ++c) std::isfinite(a[4 * i + c]) ? (void)(m[c] += a[4 * i + c]) : (void)++bad;
        if (rgbOnly) saveBuf(out, "rgb", *rgb, OH, OW, 3, 4);
        say("rgb %dx%d mean %.5f %.5f %.5f, non-finite %zu\n", OW, OH, m[0] / O, m[1] / O, m[2] / O, bad);
    }
    say("gpu ms:");
    for (auto& [k, v] : ms) say(" %s %.2f", k.c_str(), v);
    say("\n");
}

// The fast merge (strip_vk.hpp). Writes rgb.npy unless --no-dump without --rgb-only.
void runStrips(Fixture& f, const std::string& out, Gpu& g) {
    const size_t N = (size_t)f.H * f.W;
    const int OH = f.H * f.S, OW = f.W * f.S;
    std::vector<cpu::Img<float>> flow = std::move(f.motion);
    for (int n = 1; n < f.F && (int)flow.size() < f.F - 1; ++n) flow.push_back(flowOf<float>(f, n));
    if (f.perChannel && f.F > 2) {                                      // D110: motion followed through the burst, off in paper mode
        auto go = [&](auto&& f1) {
            f1([&](int n) { return f.raw.data() + (size_t)n * N; }, f.F, f.H, f.W, f.gain.as<float>().data(), (float)f.black[0], (float)f.white,
               (f.a[0] + 2 * f.a[1] + f.a[2]) / 4, (f.b[0] + 2 * f.b[1] + f.b[2]) / 4, flow);
        };
        if (std::getenv("MFSRV2_TRACK_CPU")) {                           // the C++ twin
            MotionTrack tr;
            go([&](auto&&... x) { tr.run(x...); });
            say("motion track CPU %.1f ms, %.1f %% of the vectors changed\n", tr.ms, 100 * tr.share);
        } else {
            TrackVk own;
            TrackVk& tr = f.track ? *f.track : own;
            go([&](auto&&... x) { tr.run(g, x...); });
            say("motion track GPU %.1f ms (wall %.1f), %.1f %% of the vectors changed:", tr.ms, tr.wallMs, 100 * tr.share);
            for (auto& [k, t] : tr.passMs) say(" %s %.1f", k.c_str(), t);
            say("\n");
        }
        if (const char* e = std::getenv("MFSRV2_FLOW_DUMP"))              // checks: the motion the merge uses
            for (size_t n = 0; n < flow.size(); ++n) saveNpy(out + "/" + e + std::to_string(n) + ".npy", {(size_t)flow[n].h, (size_t)flow[n].w, 2}, flow[n].v);
    }
    std::string walls;                                                             // wall time of each part of this function
    auto w0 = std::chrono::steady_clock::now();
    auto lap = [&](const char* n) {
        const auto t = std::chrono::steady_clock::now();
        char b[64];
        std::snprintf(b, sizeof b, " %s %.0f", n, std::chrono::duration<double, std::milli>(t - w0).count()), walls += b, w0 = t;
    };
    StripMerger m(g, f.push, f.black, f.white, f.tables.as<float>(), f.F, stripRows);
    m.context = f.perChannel && !std::getenv("MFSRV2_NO_CONTEXT");   // false only in paper mode (and tests)
    m.opening = robOpening;
    m.fine = f.perChannel && !std::getenv("MFSRV2_NO_FINE");          // D57-D59, off in paper mode
    m.demosaic = f.perChannel && !std::getenv("MFSRV2_NO_DEMOSAIC");   // D60 / D61, off in paper mode
    m.chromaKernel = f.perChannel ? 4 : 0;                                // D77, off in paper mode
    m.guideBicubic = f.perChannel && !std::getenv("MFSRV2_NO_BICUBIC");             // D88, paper mode keeps Dodgson
    m.phase = f.perChannel && std::getenv("MFSRV2_PHASE");                          // D87 notch: OFF (costs truth), opt-in test
    m.exposureWeight = f.perChannel && !std::getenv("MFSRV2_NO_EXPOSURE_WEIGHT");   // D72, off in paper mode
    if (const char* e = std::getenv("MFSRV2_ROB_OPEN")) m.opening = std::atoi(e);
    const bool keep = !noDump || rgbOnly;
    KernelNet late;                                                                  // D122: MFSRV2_KERNELNET = weights (train/pkn_export.py)
    const std::shared_ptr<KernelNet> begun = std::move(f.net);                      // its images must go before the GPU does
    KernelNet& net = begun ? *begun : late;
    const char* netW = kernelNetWeights(f);
    const bool learnt = netW != nullptr;
    if (learnt) {
        if (begun) net.finish();                                                    // started beside the alignment
        else if (!net.load(netW, f.S)) throw std::runtime_error(std::string("KernelNet: cannot read weights ") + netW);
        if (!begun) net.run(g, m.push(), f.raw.data());
        if (std::getenv("MFSRV2_KERNELNET_DUMP"))                                    // checks: the network's two maps
            saveNpy(out + "/kn_m.npy", {net.M->height(), net.M->width(), 4}, g.read(*net.M)), saveNpy(out + "/kn_u.npy", {net.U->height(), net.U->width(), 4}, g.read(*net.U));
        if (!std::getenv("MFSRV2_KERNELNET_NO_KERNEL")) m.netM = net.M.get();
        say("KernelNet %.1f ms:", net.ms);
        for (auto& [k, t] : net.passMs) say(" %s %.1f", k.c_str(), t);
        say("\n");
    }
    Pixels rgb;
    if (keep) rgb.v.resize((size_t)OH * OW * 3);
    cpu::Img<float> rc(f.H, f.W);
    auto savePx = [&](const char* n, const Pixels& p, int h, int w) { saveNpyParts(out + "/" + n + ".npy", {(size_t)h, (size_t)w, 3}, [&](size_t i, size_t c, float* d) { toFloat(d, &p.v[i], c); }); };
    if (keep) m.rcOut = &rc.v;
    std::vector<float> single;                                                      // D92: MFSRV2_SCENE_GATE = weights (export_bin)
    const char* gateW = std::getenv("MFSRV2_SCENE_GATE");
    const bool gate = gateW && keep && f.perChannel && f.S == 1 && f.F > 1 && m.demosaic;
    if (gate) m.sfOut = &single;
    Pixels clean;                                                                   // D112: MFSRV2_SELECT = weights of the selector
    std::vector<uint32_t> evidence;
    const char* selectW = std::getenv("MFSRV2_SELECT");
    const bool select = selectW && keep && f.perChannel && f.F > 2 && m.demosaic;
    if (select) m.cleanOut = &clean, m.evidenceOut = &evidence;
    if (std::getenv("MFSRV2_DUMP"))
        m.dump = [&](const char* n, Image& t) { saveNpy(out + "/fm_" + n + ".npy", {t.height(), t.width(), 4}, g.read(t)); };
    double mean[3] = {};
    size_t bad = 0;
    double sinkMs = 0;                    // this test program's own work on the finished strips
    m.run([&](int n) { return f.raw.data() + (size_t)n * N; }, flow, f.gain.as<float>(), [&](int y, int rows, const float* p) {
        auto t = std::chrono::steady_clock::now();
        const size_t c = (size_t)rows * OW * 3;
        if (keep) rgb.set((size_t)y * OW * 3, p, c);
        for (size_t i = 0; i < c && !resultSink; ++i) std::isfinite(p[i]) ? (void)(mean[i % 3] += p[i]) : (void)++bad;
        sinkMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    });
    lap("strips");
    float wbR = 1, wbB = 1;
    if (keep && f.perChannel && f.F > 1) {
        // white balance of the reference: ratio of channel medians over the brighter half (python single.white_balance)
        // (counted per sample value, so exact and without a copy of the frame)
        std::vector<uint32_t> hist[3];
        for (auto& h : hist) h.assign(65536, 0);
        for (int y = 0; y + 1 < f.H; y += 2) {
            const uint16_t *r0 = f.raw.data() + (size_t)y * f.W, *r1 = r0 + f.W;
            for (int x = 0; x + 1 < f.W; x += 2) ++hist[0][r0[x]], ++hist[1][r0[x + 1]], ++hist[1][r1[x]], ++hist[2][r1[x + 1]];
        }
        float med[3];
        for (int c = 0; c < 3; ++c) {
            auto at = [&](uint64_t k) { uint32_t v = 0; for (uint64_t n = hist[c][0]; n <= k && v < 65535;) n += hist[c][++v]; return v; };   // k-th smallest
            uint64_t n = 0, low = 0;
            for (uint32_t h : hist[c]) n += h;
            const uint32_t m0 = at(n / 2);
            for (uint32_t v = 0; v <= m0; ++v) low += hist[c][v];                   // samples above the median: n - low
            med[c] = ((float)(n > low ? at(low + (n - low) / 2) : m0) - (float)f.black[0]) / ((float)f.white - (float)f.black[0]);
        }
        wbR = med[1] / std::max(med[0], 1e-6f), wbB = med[1] / std::max(med[2], 1e-6f);
    }
    lap("white balance");
    if (select && wantClean && resultSink) { resultSink(clean, f.W, f.H, true, 0, f.H); return; }
    if (select && std::getenv("MFSRV2_SELECT_DUMP")) {                               // checks: the selector's inputs
        savePx("sl_o", rgb, OH, OW), savePx("sl_c", clean, f.H, f.W);
        std::vector<float> e(evidence.size() * 2);
        for (size_t i = 0; i < evidence.size(); ++i) for (int k = 0; k < 2; ++k) {
            const uint32_t h = (evidence[i] >> (16 * k)) & 0xffff, x = (h >> 10) & 31, mt = h & 1023;
            e[2 * i + k] = (h >> 15 ? -1.f : 1.f) * (x ? std::ldexp(1.f + mt / 1024.f, (int)x - 15) : std::ldexp(mt / 1024.f, -14));
        }
        saveNpy(out + "/sl_e.npy", {(size_t)f.H / 2, (size_t)f.W / 2, 4}, e);
    }
    if (select && !std::getenv("MFSRV2_SELECT_SKIP")) {                              // MFSRV2_SELECT_SKIP: only the inputs (training data)
        Selector sl;
        if (!sl.load(selectW, f.S)) throw std::runtime_error(std::string("selector: cannot read weights ") + selectW);
        sl.run(g, rgb, clean, evidence, rc.v, f.raw.data(), f.W, f.H, (float)((f.black[0] + f.black[1] + f.black[2] + f.black[3]) / 4), (float)f.white, (float)f.a[1], (float)f.b[1], f.F, wbR, wbB);
        say("selector %.1f ms:", sl.ms);
        for (auto& [k, t] : sl.passMs) say(" %s %.1f", k.c_str(), t);
        say("\n");
        if (std::getenv("MFSRV2_SELECT_DUMP")) savePx("sl_out", rgb, OH, OW);
        std::vector<uint32_t>().swap(evidence);
    }
    lap("selector");
    bool handed = false;                                                           // the texture step already gave the rows to resultSink
    Pixels smooth;                                                                 // the image before the texture step
    auto sharpen = [&] {
        if (!learnt || !net.sharpens() || std::getenv("MFSRV2_KERNELNET_NO_SHARPEN")) return;
        net.ms = 0, net.passMs.clear();
        net.sharpen(g, rgb, smooth.v.empty() ? rgb : smooth, rc.v, f.W, f.H, wbR, wbB);
        say("KernelNet sharpening %.1f ms:", net.ms);
        for (auto& [k, t] : net.passMs) say(" %s %.1f", k.c_str(), t);
        say("\n");
        lap("sharpen");
    };
    const bool early = std::getenv("MFSRV2_KERNELNET_EARLY");                      // test: before the colour and texture steps, which then change their answer
    if (early) sharpen();
    if (keep && f.perChannel && f.F > 1 && !std::getenv("MFSRV2_NO_CHROMA")) {   // D66 / D66b on the GPU
        float a[3], b[3];
        for (int c = 0; c < 3; ++c) a[c] = (float)f.a[c], b[c] = (float)f.b[c];
        const bool texture = !std::getenv("MFSRV2_NO_TEXTURE");              // D111
        const bool night = std::getenv("MFSRV2_NIGHT");                      // D131: opt-in until the real bursts are approved
        const bool two = texture || night;                                   // the image before is needed later: the result goes to other memory
        Pixels before;
        if (two) {
            before.v.swap(rgb.v), rgb.v.swap(clean.v);                       // the selector is done with the clean candidate: the same size at 1x
            if (rgb.v.size() != before.v.size()) std::vector<uint16_t>().swap(rgb.v), rgb.v.resize(before.v.size());
        }
        clean = Pixels();
        lap("swap");
        ChromaDenoiser cd;
        cd.run(g, rgb, two ? before : rgb, rc.v, OW, OH, f.S, a, b, wbR, wbB);
        lap("colour");
        say("colour denoise %.1f ms:", cd.ms);
        for (auto& t : cd.passMs) say(" %s %.1f", t.first.c_str(), t.second);
        say("\n");
        if (texture) {
            if (learnt && net.sharpens() && !std::getenv("MFSRV2_KERNELNET_LATE")) smooth = rgb;
            if (std::getenv("MFSRV2_TEXTURE_CPU")) {                         // the C++ twin
                TextureKeep tk;
                std::vector<float> t = rgb.floats();
                tk.run(t, before.floats(), rc.v, f.W, f.H, f.S, a, b, wbR, wbB);
                rgb.assign(t);
                say("texture CPU %.1f ms\n", tk.ms);
            } else {
                TextureVk tk;
                if (resultSink && !night && !gate && !std::getenv("MFSRV2_LUMA") && !(learnt && net.sharpens()))
                    handed = true, tk.rows = [&](int y0, int y1) { resultSink(rgb, OW, OH, false, y0, y1); };
                tk.run(g, rgb, before, rc.v, OW, OH, f.S, a, b, wbR, wbB);
                lap("texture");
                say("texture GPU %.1f ms:", tk.ms);
                for (auto& t : tk.passMs) say(" %s %.1f", t.first.c_str(), t.second);
                say("\n");
            }
        }
        if (night) {
            NightCleaner nc;
            nc.run(g, rgb, before, rc.v, f.W, f.H, f.S, a, b, wbR, wbB);
            lap("night");
            say("night cleaner %.1f ms (cpu %.1f, %d of %d strips):", nc.ms, nc.cpuMs, nc.strips, nc.all);
            for (auto& t : nc.passMs) say(" %s %.1f", t.first.c_str(), t.second);
            say("\n");
        }
        if (std::getenv("MFSRV2_LUMA")) {                                     // D108: brightness noise, judged on the merged image
            LumaDct lw;
            float om[3];
            double eff[3];
            const double sigma = f.push.kDetail * std::max(f.push.kDenoise * 0.45f, 1.0f);   // flat kernel; 0.45 = DENOISE_FLAT (strip.glsl)
            ChromaDenoiser::baseWeights(rgb, a, b, wbR, wbB, om);
            LumaDct::noiseFromMotion(flow, sigma, f.S, eff);
            std::vector<float> t = rgb.floats();
            lw.run(g, t, rc.v, OW, OH, f.S, a, b, wbR, wbB, om, eff, sigma), rgb.assign(t);
            say("brightness denoise %.1f ms:", lw.ms);
            for (auto& t : lw.passMs) say(" %s %.1f", t.first.c_str(), t.second);
            say("\n");
        }
    }
    if (!early) sharpen();
    if (gate) {                                                                  // D92 after the colour steps: the single-frame image gets the
        if (!std::getenv("MFSRV2_NO_DIFFLP") && !std::getenv("MFSRV2_NO_CHROMA")) {   // colour-difference low-pass only (pipeline scene_gate_post,
            ChromaDenoiser dl;                                                   // scene_gate_single_tail "difflp")
            Pixels sp;
            sp.assign(single), dl.diffLowpass(g, sp, OW, OH, f.S, wbR, wbB);
            single = sp.floats();
            say("scene gate single low-pass %.1f ms\n", dl.ms);
        }
        if (std::getenv("MFSRV2_SG_DUMP")) {                                    // checks: the gate's inputs
            cpu::Img<float> a(OH, OW, 3), b(OH, OW, 3);
            a.v = rgb.floats(), b.v = single;
            save(out, "sg_merged", a), save(out, "sg_single", b);
        }
        SceneGate sg;
        if (!sg.load(gateW)) throw std::runtime_error(std::string("scene gate: cannot read weights ") + gateW);
        const float bl = (float)((f.black[0] + f.black[1] + f.black[2] + f.black[3]) / 4.0);
        if (std::getenv("MFSRV2_SG_WARM")) {                                    // timing: a warm-up run first (pipeline compiles)
            std::vector<float> tmp = rgb.floats();
            SceneGate w0;
            w0.load(gateW), w0.run(g, tmp, single, rc.v, f.raw.data(), OW, OH, bl, (float)f.white, (float)f.a[1], (float)f.b[1], f.F);
            say("scene gate cold %.1f ms\n", w0.ms);
        }
        std::vector<float> t = rgb.floats();
        sg.run(g, t, single, rc.v, f.raw.data(), OW, OH, bl, (float)f.white, (float)f.a[1], (float)f.b[1], f.F);
        rgb.assign(t);
        say("scene gate %.1f ms:", sg.ms);
        for (auto& [k, t] : sg.passMs) say(" %s %.1f", k.c_str(), t);
        say("\n");
    }

    if (resultSink) { if (!handed) resultSink(rgb, OW, OH, false, 0, OH); }
    else if (keep) savePx("rgb", rgb, OH, OW), save(out, "Rc", rc);
    lap("files");
    say("wall ms:%s\n", walls.c_str());
    const double O = (double)OH * OW;
    say("rgb %dx%d mean %.5f %.5f %.5f, non-finite %zu; %d strips of %d rows, upload %.1f ms, gpu wait %.1f ms, test sums %.1f ms, allocate %.1f ms, read back %.1f ms\ngpu ms:", OW, OH, mean[0] / O, mean[1] / O,
                mean[2] / O, bad, m.strips, stripRows, m.uploadMs, m.waitMs, sinkMs, m.allocMs, m.readMs);
    for (auto& [k, v] : m.ms) say(" %s %.2f", k.c_str(), v);
    say("\n");
}

}  // namespace

#ifndef MFSRV2_LIBRARY
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);          // a log cut short still shows the last step
    std::string fix, out, backend = "cpu64", spv;
    bool own = false, native = false, warm = false;
    std::vector<uint16_t> warmRaw;
    uint64_t maxMb = 0;
    int vfPriority = 2, nice = 100;  // 2 = no viewfinder stand-in; 100 = not given
    bool givenPriority = false;
    Context::Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--fixture") fix = next();
        else if (a == "--out") out = next();
        else if (a == "--backend") backend = next();
        else if (a == "--spv") spv = next();
        else if (a == "--validation") opt.validation = true;
        else if (a == "--own-flow") own = true;
        else if (a == "--native") own = native = true;
        else if (a == "--no-dump") noDump = true;
        else if (a == "--warm") warm = true;                       // the made-up burst of warm.hpp instead of the fixture's frames
        else if (a == "--fast") fast = true;
        else if (a == "--slice") opt.sliceMs = std::atof(next().c_str());
        else if (a == "--priority") opt.priority = std::atoi(next().c_str()), givenPriority = true;
        else if (a == "--nice") nice = std::atoi(next().c_str());
        else if (a == "--vf") vfPriority = std::atoi(next().c_str());
        else if (a == "--strip") stripRows = std::max(std::atoi(next().c_str()), 2);
        else if (a == "--rob-open") robOpening = std::atoi(next().c_str());
        else if (a == "--cache") opt.pipelineCachePath = next();   // an existing folder; compiled shaders are kept there
        else if (a == "--rgb-only") rgbOnly = true;
        else if (a == "--learned-noise") {
            double v[5] = {0, 0, 1, learned.sa, learned.sb};
            const int n = std::sscanf(next().c_str(), "%lf,%lf,%lf,%lf,%lf", v, v + 1, v + 2, v + 3, v + 4);
            if (n < 2 || !(v[0] >= 0) || !(v[1] >= 0)) { std::fprintf(stderr, "--learned-noise a,b[,samples[,spread_a,spread_b]]\n"); return 2; }
            learned = {true, v[0], v[1], v[2], v[3], v[4]};
        }
        else if (a == "--max-mb") maxMb = std::strtoull(next().c_str(), nullptr, 10);
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (fix.empty() || out.empty()) { std::fprintf(stderr, "need --fixture and --out\n"); return 2; }
    memguard::start(maxMb);  // Android / Linux: never push the device into low memory (memguard.hpp)
    auto t0 = std::chrono::steady_clock::now();
    Fixture f = loadFixture(fix);
    const float wb[4] = {(float)f.black[0], (float)f.black[1], (float)f.black[2], (float)f.black[3]};
    if (warm) f.F = kWarmFrames, f.H = f.W = kWarmSize, f.raw.shape = {(size_t)f.F, (size_t)f.H, (size_t)f.W}, warmRaw = warmBurst(wb, (float)f.white), f.raw.p = warmRaw.data(), f.push.W = f.W, f.push.H = f.H, f.push.rMax = 8.0f * (f.F - 1) / 19;
    say("load ms: %.1f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (backend == "noise") return runNoise(f, out, false), 0;
    if (backend == "noisefit") return runNoiseFit(f, fix, out, false), 0;
    std::unique_ptr<VfSim> vf;
    if (vfPriority < 2) {
        vf = std::make_unique<VfSim>(spv, vfPriority);
        vf->start(), std::this_thread::sleep_for(std::chrono::seconds(2)), vf->finish("alone"), vf->start();
        t0 = std::chrono::steady_clock::now();
    }
    // The fast path runs behind everything else by default (D55): the viewfinder and the system UI keep their frame rate.
    if (fast && !givenPriority) opt.priority = -1;
    if (nice == 100) nice = fast ? 10 : 0;
    if (nice) setpriority(PRIO_PROCESS, 0, nice);  // the merge's CPU threads inherit it
    std::unique_ptr<Gpu> gpu;
    if (backend == "vk" || backend == "alignvk" || backend == "noisefitvk") gpu = std::make_unique<Gpu>(opt, spv);
    if (gpu && fast) say("gpu priority %s, submissions %s\n", gpu->ctx.priority() < 0 ? "low" : "default", gpu->ctx.sliceMs() > 0 ? ("cut to about " + std::to_string((int)gpu->ctx.sliceMs()) + " ms").c_str() : "whole");
    if (gpu) say("gpu start ms: %.1f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (backend == "noisefitvk") return runNoiseFit(f, fix, out, false, gpu.get()), 0;
    if (native) {
        if (!std::getenv("MFSRV2_FIXED_NOISE")) runNoiseFit(f, fix, out, true, gpu.get());   // tests with known noise: a, b of the fixture
        runNoise(f, out, true);
    }
    if (backend == "cpu64") {
        if (own) runAlign<double>(f, fix, out, nullptr);
        runCpu<double>(f, out);
    } else if (backend == "cpu32") {
        if (own) runAlign<float>(f, fix, out, nullptr);
        runCpu<float>(f, out);
    }
    else if (backend == "align64") runAlign<double>(f, fix, out, nullptr);
    else if (backend == "align32") runAlign<float>(f, fix, out, nullptr);
    else if (backend == "alignvk") runAlign<float>(f, fix, out, gpu.get());
    else if (backend == "vk") {
        say("%s\n", gpu->ctx.describe().c_str());
        if (own) runAlign<float>(f, fix, out, gpu.get());
        auto t = std::chrono::steady_clock::now();
        if (fast) runStrips(f, out, *gpu);
        else runVk(f, out, *gpu, !noDump);
        say("merge ms: %.1f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    } else { std::fprintf(stderr, "unknown backend %s\n", backend.c_str()); return 2; }
    if (vf) vf->finish("during the merge");
    if (std::ifstream st("/proc/self/status"); st)  // Linux / Android: peak resident memory of this process
        for (std::string l; std::getline(st, l);)
            if (l.rfind("VmHWM", 0) == 0) say("peak memory (VmHWM): %s\n", l.substr(6).c_str());
    if (gpu) say("peak gpu memory: %llu MiB\n", (unsigned long long)(memguard::state().peak >> 20));
    if (gpu) gpu->reportPipes();
    if (gpu && !opt.pipelineCachePath.empty()) gpu->ctx.savePipelineCache();
    say("total ms: %.1f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
#endif
