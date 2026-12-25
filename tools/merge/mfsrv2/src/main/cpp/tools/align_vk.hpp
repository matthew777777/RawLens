// SPDX-License-Identifier: Apache-2.0
// Alignment on the GPU (shaders/nodes/al_*.comp); twin of cpu/align.hpp. Everything per pixel runs in shaders, the
// per-tile solves (chain choice, camera motion D45, consensus D43) stay on the CPU in double, as in the C++ twin.
#pragma once
#include "../framework/fatal.hpp"
#include <functional>
#include <cstdio>
#include <cmath>
#include <optional>
#include <future>
#include <cstdlib>
#include "../cpu/align.hpp"
#include "../cpu/global_motion.hpp"
#include "gpu.hpp"

#include <chrono>
#include <map>
#include <memory>

namespace mfsrv2 {

struct AlignPush {                    // shaders/nodes/align.glsl
    int32_t W = 0, H = 0, n = 0, NX = 0, NY = 0, PNX = 0, PNY = 0, pn = 0, f = 1, r = 0, norm = 1, zeroEdge = 0, gate = 0, mode = 0;
    float corr = 1, q3 = 0, qk = 0, gain = 1;
    float taps[13] = {};
};
static_assert(sizeof(AlignPush) == 124, "must match align.glsl and stay within 128 bytes");

class VkAligner {
public:
    std::map<std::string, double> ms;  // GPU time per step, all frames
    double cpuMs = 0;
    std::map<std::string, double> sect;   // MFSRV2_ALIGN_STATS: wall ms per section (submit waits and CPU parts)
    bool deferConsensus = false;       // frame() leaves D43 out; the caller runs finish() on it, on any thread
    void finish(cpu::FrameFlow& f) const { if (o.consensus) f.flow = cpu::consensus(f.flow, A, 0.1, 4.0, 40, o.consensusGate); }

    void noiseModel(double a, double b) { o.a = a, o.b = b; }   // known after the constructor
    int tile() const { return o.T; }

    struct Raw {                       // how to read a RAW frame (reference(const uint16_t*), frame(const uint16_t*), fast only)
        float taps[3], black[4], white;
    };
    VkAligner(Gpu& gpu, const cpu::AlignOptions& opt, int H, int W, bool fp16 = false) : g(gpu), o(opt), fast(fp16), seq(std::make_unique<Sequence>(gpu.ctx)) {
        for (int l = 0, h = H, w = W; l < cpu::kLevels; ++l) {
            if (l) h /= cpu::kFactor[l - 1], w /= cpu::kFactor[l - 1];
            Level& v = L[l];
            v.h = h, v.w = w, v.n = cpu::tileAt(o.T, l), v.ny = cpu::tiles(h, v.n), v.nx = cpu::tiles(w, v.n);
            const size_t px = (size_t)h * w, t = (size_t)v.ny * v.nx;
            v.sums = g.buf(6 * t, "al sums"), v.noise = g.buf(2 * t, "al noise");
            if (fast) {
                v.iref = g.img(w, h, VK_FORMAT_R16_UNORM, "fa ref");   // imov: at the first frame, when inv is gone
                if (l) v.itmp = g.img(L[l - 1].w, h, VK_FORMAT_R16_UNORM, "fa tmp");
            } else {
                v.ref = g.buf(px, "al ref"), v.mov = g.buf(px, "al mov"), v.nv = g.buf(wantsNoise() ? px : 1, "al nv");
            }
            for (auto& u : v.u) u = g.buf(2 * t, "al u");
        }
        const size_t N = (size_t)H * W, t = tilesOf();
        if (fast) igrey = g.img(W, H, VK_FORMAT_R16_UNORM, "fa grey");
        half = fast && o.dual && !o.zeroEdge && o.noiseGate && halfWanted();
        if (half) halfNoise();
        if (half) hSums = g.buf(6 * t, "al half sums"), hNoise = g.buf(2 * t, "al half noise");
        if (fast) igrad = g.img(half ? L[1].w : W, half ? L[1].h : H, VK_FORMAT_R16G16_SFLOAT, "fa grad");
        else tmp = g.buf(N, "al tmp"), grad = g.buf(2 * N, "al grad");
        for (auto& b : v) b = g.buf(2 * t, "al v");
        res = g.buf(2 * t, "al res");
        if (o.cameraPrior && fast)
            iblur[0] = g.img(L[1].w, L[1].h, VK_FORMAT_R16_UNORM, "fa blur"), iblur[2] = g.img(L[1].w, L[1].h, VK_FORMAT_R16_UNORM, "fa blur tmp");
        else if (o.cameraPrior) blurRef = g.buf(N, "al blur ref"), blurMov = g.buf(N, "al blur mov");
        const DeviceCaps& c = g.ctx.caps();
        if (fast && (c.blockMatchR16 || c.blockMatch8)) {      // Adreno texture-unit block matching (fa_match_qcom)
            qcom = true, q8 = !c.blockMatchR16, qSep = std::getenv("MFSRV2_QCOM_SEP") != nullptr;
            qMin = q8 && !std::getenv("MFSRV2_QCOM_FINE") ? 1 : 0;   // 8-bit: coarse levels only unless asked (precision)
            bmW = (float)std::min(c.blockMatchW, 64u), bmH = (float)std::min(c.blockMatchH, 64u);
            if (q8) for (int l = qMin; l < cpu::kLevels; ++l) L[l].r8 = g.img(L[l].w, L[l].h, VK_FORMAT_R8_UNORM, "fa ref8"), L[l].m8 = g.img(L[l].w, L[l].h, VK_FORMAT_R8_UNORM, "fa mov8");
            say("align: qcom block match on levels %d+ (%s, %s descriptors, block %gx%g)\n", qMin, q8 ? "R8 copies" : "R16", qSep ? "separate" : "combined", bmW, bmH);
        }
    }

    ~VkAligner() { jobs.clear(); }                               // after a failure: their CPU threads read this object

    // RAW in: the grey is filtered on the GPU (N1 + N7); needs raw to be set
    void reference(const uint16_t* data, const Raw& r) { uploadRaw(data, r), whole(data, r, wholeRef), reference(*rawBuf); }
    cpu::FrameFlow frame(const uint16_t* data, const Raw& r) { return uploadRaw(data, r), whole(data, r, wholeMov), frame(*rawBuf); }

    void reference(Buffer& grey) {
        if (fast && !L[0].inv)
            for (int l = 0; l < cpu::kLevels; ++l) {
                const bool n = wantsNoise() && (o.noiseGate || !l);
                L[l].inv = g.img(n ? L[l].w : 1, n ? L[l].h : 1, VK_FORMAT_R16_UNORM, "fa nv");
            }
        begin();
        AlignPush p = push(0);
        if (fast) {
            first(grey), second(grey, L[0].iref, 1);
            if (!half) pix("map", "fa_grad", {tx(L[0].iref), st(igrad)}, p);
            pyramid(&Level::iref);
            if (half) pix("map", "fa_grad", {tx(L[1].iref), st(igrad)}, fine());
            if (q8) for (int l = qMin; l < cpu::kLevels; ++l) pix("pyramid", "fa_to8", {tx(L[l].iref), st(L[l].r8)}, push(l));
        } else {
            pix("map", "al_map", {&grey, L[0].ref.get()}, p);
            p.mode = 2;
            pix("map", "al_map", {L[0].ref.get(), grad.get()}, p);
            pyramid(&Level::ref);
            if (o.cameraPrior) blur(*L[0].ref, *blurRef);
        }
        if (wantsNoise()) {
            p = push(0), p.mode = 1, p.corr = (float)o.a, p.q3 = (float)o.b, p.qk = (float)o.floor, p.gain = (float)o.greyGain;
            if (fast) pix("map", "fa_map", {&grey, st(L[0].inv), tx(L[0].iref)}, p);
            else pix("map", "al_map", {L[0].ref.get(), L[0].nv.get()}, p);
            if (o.noiseGate) fast ? pyramid(&Level::inv) : pyramid(&Level::nv);
        }
        for (int l = 0; l < (o.noiseGate ? cpu::kLevels : 1); ++l) {
            p = push(l), p.mode = wantsNoise() ? 0 : 1, p.r = l == 0;
            if (fast) til("tiles", "fa_tiles", {tx(L[l].iref), tx(L[l].inv), L[l].sums.get(), tx(igrey)}, p);
            else til("tiles", "al_tiles", {L[l].ref.get(), L[l].nv.get(), L[l].sums.get()}, p);
        }
        if (half) p = fine(), til("tiles", "fa_tiles", {tx(L[1].iref), tx(L[1].inv), hSums.get(), tx(igrey)}, p);
        if (fast && o.cameraPrior) blur(L[1].iref, iblur[0]);
        if (also && &grey == rawBuf.get()) alsoAt = 0, also(*seq, grey, alsoAt++, 1.0f);
        submit();
        if (fast && wantsNoise()) for (auto& v : L) v.inv.reset();      // the noise map is summed up per tile now
        if (qcom && !(sadScale > 0)) probe();
        Clock c(cpuMs);
        refMean = means(0);
        if (!wantsNoise()) return;
        double total = 0;
        for (int l = 0; l < (o.noiseGate ? cpu::kLevels : 1); ++l) {
            const Level& q = L[l];
            std::vector<float> s = get(*q.sums), nz(2 * (size_t)q.ny * q.nx);
            cpu::Grid<cpu::M2> h(q.ny, q.nx);
            const double k = (l ? o.pyrGain[l] : 1.0) / (fast ? 1024 : 1);
            for (int ty = 0, i = 0; ty < q.ny; ++ty)
                for (int tx = 0; tx < q.nx; ++tx, ++i) {
                    const float* e = &s[6 * (size_t)i];
                    double n = k * e[3], l1, l2, cs, sn;
                    cpu::eig2({e[0] - 0.5 * n, e[1], e[2] - 0.5 * n}, l1, l2, cs, sn);
                    h.v[(size_t)i] = cpu::compose(std::max(l1, 0.0), std::max(l2, 0.0), cs, sn);
                    nz[2 * (size_t)i] = (float)(n / cpu::tileRect(ty, tx, q.n, q.h, q.w).count());
                    nz[2 * (size_t)i + 1] = (float)h.v[(size_t)i].trace();
                    if (!l) total += n;
                }
            q.noise->upload(nz.data(), nz.size() * 4);
            if (!l) H0 = h, s2 = nz;
        }
        if (half) {                                             // the tiles of level 0 on level 1: noise per pixel, gradient energy
            std::vector<float> s = get(*hSums), nz(2 * (size_t)L[0].ny * L[0].nx);
            const double k = o.pyrGain[1] / 1024;
            for (int i = 0; i < L[0].ny * L[0].nx; ++i) {
                const float* e = &s[6 * (size_t)i];
                const double n = k * e[3];
                nz[2 * (size_t)i] = (float)(n / fineCount(i)), nz[2 * (size_t)i + 1] = (float)std::max(e[0] + e[2] - n, 0.0);
            }
            hNoise->upload(nz.data(), nz.size() * 4), s2h = nz;
            if (const char* d = std::getenv("MFSRV2_ENERGY_DUMP"))                     // checks: gradient energy per tile, full size and half size
                if (FILE* f = std::fopen(d, "wb")) {
                    for (size_t i = 0; i < nz.size() / 2; ++i) { const float e[4] = {s2[2 * i], s2[2 * i + 1], nz[2 * i], nz[2 * i + 1]}; std::fwrite(e, 4, 4, f); }
                    std::fclose(f);
                }
        }
        A = cpu::precision(H0, total / ((double)L[0].h * L[0].w));
        if (half && foldWanted()) folds();
    }

    double exposure() {                                         // median ratio of the tile means to the reference's
        Clock c(cpuMs), c2(sect["cpu gain"]);
        std::vector<double> m = means(0), q;
        for (size_t i = 0; i < m.size(); ++i) if (refMean[i] > 0 && m[i] > 0) q.push_back(m[i] / refMean[i]);
        return q.size() >= 4 ? cpu::median(q) : 1.0;
    }
    void record(Buffer& grey, const cpu::FrameFlow& out) {      // everything on the GPU after the exposure gain
        AlignPush p = push(0);
        p.gain = (float)out.gain;
        if (fast) second(grey, L[0].imov, (float)out.gain), pyramid(&Level::imov);
        else pix("map", "al_map", {&grey, L[0].mov.get()}, p), pyramid(&Level::mov);
        if (q8) for (int l = qMin; l < cpu::kLevels; ++l) pix("pyramid", "fa_to8", {tx(L[l].imov), st(L[l].m8)}, push(l));
        if (also && &grey == rawBuf.get()) also(*seq, grey, alsoAt++, (float)out.gain);
        match(0, o.dual ? 1 : 4);
        if (o.dual) match(1, 4);
        const Level& Q = L[half ? 1 : 0];                       // the image of the finest step
        p = fine(), p.mode = std::getenv("MFSRV2_ICA_IT") ? std::atoi(std::getenv("MFSRV2_ICA_IT")) : 3, p.f = alignSub();
        for (int c = 0; c < (o.dual ? 2 : 1); ++c)
        {
            p.r = c;
            if (fast) til("ica", small() ? "fa_ica8" : "fa_ica", {tx(Q.iref), tx(Q.imov), L[0].u[c].get(), v[c].get(), L[0].u[0].get(), tx(igrad)}, p, false);
            else til("ica", "al_ica", {L[0].ref.get(), grad.get(), L[0].mov.get(), L[0].u[c].get(), v[c].get(), L[0].u[0].get()}, p, false);
        }
        seq->barrier();
        if (half && lastSteps() > 0) {                          // D120: the half-size solve leans to its own pixel grid; correct on the full-size image
            p = push(0), p.mode = lastSteps(), p.f = lastBlocks();
            for (int c = 0; c < (o.dual ? 2 : 1); ++c)
                p.r = c, til("last", small() ? "fa_last" : "fa_last_s", {tx(L[0].iref), tx(L[0].imov), L[0].u[c].get(), v[c].get(), L[0].u[0].get()}, p, false);
            seq->barrier();
        }
        p = push(0), p.r = 1;
        AlignPush pr = fine();
        pr.f = std::getenv("MFSRV2_RES_SUB") ? std::max(std::atoi(std::getenv("MFSRV2_RES_SUB")), 1) : alignSub();
        if (o.dual && fast) til("residual", small() ? "fa_residual8" : "fa_residual", {tx(Q.iref), tx(Q.imov), v[1].get(), v[0].get(), res.get(), L[0].u[1].get(), L[0].u[0].get()}, pr);
        else if (o.dual) til("residual", "al_residual", {L[0].ref.get(), L[0].mov.get(), v[1].get(), v[0].get(), res.get(), L[0].u[1].get(), L[0].u[0].get()}, p);
    }
    void chains(cpu::FrameFlow& out) {                          // read back, choose between the two chains
        {
            Clock c(cpuMs), c2(sect["cpu chain"]);
            out.bm = ints(*L[0].u[0]), out.ica = vecs(*v[0]);
            if (o.dual) {  // the far chain must win beyond the noise (D35, D47)
                cpu::Grid<cpu::I2> ua = ints(*L[0].u[1]);
                cpu::Grid<cpu::V2> va = vecs(*v[1]);
                std::vector<float> r = get(*res);
                const double q = cpu::normIsf(0.01);
                int same = 0, took = 0;
                for (int i = 0; i < (int)ua.v.size(); ++i) {
                    if (ua.v[(size_t)i] == out.bm.v[(size_t)i]) { ++same; continue; }
                    const int n = fineCount(i);
                    const double m = o.noiseGate ? q * std::sqrt(o.pyrCorr[half ? 1 : 0] * n * 2 * (half ? s2h : s2)[2 * (size_t)i]) : 0;
                    if (r[2 * (size_t)i] < r[2 * (size_t)i + 1] - m) out.bm.v[(size_t)i] = ua.v[(size_t)i], out.ica.v[(size_t)i] = va.v[(size_t)i], ++took;
                }
                if (std::getenv("MFSRV2_ALIGN_STATS")) say("align chains: same %d, far chain taken %d of %d tiles\n", same, took, (int)ua.v.size());
            }
            if (half) {                                         // level-1 pixels -> pixels
                for (auto& x : out.bm.v) x = {2 * x.x, 2 * x.y};
                for (auto& x : out.ica.v) x = {2 * x.x, 2 * x.y};
            }
            out.flow = out.ica;
        }
    }
    // The .ica of several moving frames (RAW) against the current reference in two submissions instead of two per frame; same results.
    std::vector<cpu::FrameFlow> icaBatch(const uint16_t* data, size_t step, int n, const Raw& r) {
        std::vector<cpu::FrameFlow> out((size_t)n);
        if (!fast || !o.exposure || n < 2) {
            for (int k = 0; k < n; ++k) out[(size_t)k] = frame(data + (size_t)k * step, r);
            return out;
        }
        if (!L[0].imov) for (auto& v : L) v.imov = g.img(v.w, v.h, VK_FORMAT_R16_UNORM, "fa mov");
        const size_t t = tilesOf();
        while (own.size() < (size_t)n) {
            Own a;
            a.raw = g.buf((size_t)L[0].h * L[0].w / 2, "fa raw"), a.grey = g.img(L[0].w, L[0].h, VK_FORMAT_R16_UNORM, "fa grey"), a.sums = g.buf(6 * t, "al sums"), a.res = g.buf(2 * t, "al res");
            for (int c = 0; c < 2; ++c) a.u[c] = g.buf(2 * t, "al u"), a.v[c] = g.buf(2 * t, "al v");
            own.push_back(std::move(a));
        }
        auto swap = [&](Own& a) {                               // the members the passes are recorded with
            std::swap(a.raw, rawBuf), std::swap(a.grey, igrey), std::swap(a.sums, L[0].sums), std::swap(a.res, res);
            for (int c = 0; c < 2; ++c) std::swap(a.u[c], L[0].u[c]), std::swap(a.v[c], v[c]);
        };
        begin();
        for (int k = 0; k < n; ++k) {
            swap(own[(size_t)k]);
            uploadRaw(data + (size_t)k * step, r);
            AlignPush p = push(0);
            p.mode = 1;
            first(*rawBuf), til("tiles", "fa_tiles", {tx(L[0].iref), tx(L[0].iref), L[0].sums.get(), tx(igrey)}, p);
            swap(own[(size_t)k]);
        }
        submit();
        begin();
        for (int k = 0; k < n; ++k) {
            swap(own[(size_t)k]);
            out[(size_t)k].gain = exposure(), record(*rawBuf, out[(size_t)k]);
            swap(own[(size_t)k]);
        }
        submit();
        for (int k = 0; k < n; ++k) swap(own[(size_t)k]), chains(out[(size_t)k]), swap(own[(size_t)k]);
        return out;
    }
    cpu::FrameFlow frame(Buffer& grey) { return frameImpl(grey); }
    // Records more work on the RAW frame that is on the GPU anyway (the tracker's brightness images): 0 = reference, then the moving frames in order.
    std::function<void(Sequence&, Buffer& raw, int frame, float gain)> also;
    int alsoAt = 0;
    bool icaOnly = false;                                       // the caller reads .ica alone: no camera motion, no consensus
    cpu::FrameFlow frameImpl(Buffer& grey) {
        cpu::FrameFlow out;
        if (fast && !L[0].imov) for (auto& v : L) v.imov = g.img(v.w, v.h, VK_FORMAT_R16_UNORM, "fa mov");
        if (o.exposure) begin(), brightness(grey), submit(), out.gain = exposure();
        begin();
        if (fast && !o.exposure) first(grey);
        record(grey, out);
        submit();
        chains(out);
        if (icaOnly) return out;
        if (o.cameraPrior) {
            weights();
            Model m = model(out.flow, wholeMov, out.gain);
            sect["cpu affine"] += m.ms;
            cam = std::move(m.cam), factor = std::move(m.factor);
            prior(out, m.m);
        }
        Clock c(cpuMs);
        if (!deferConsensus) finish(out);
        return out;
    }
    // All moving frames of a burst (RAW, n = 1 .. count), same results as frame() on each. Every frame is a job with its own buffers and
    // command buffer that goes through the submissions of frame(); the jobs overlap, so the GPU has the next submission before one ends and
    // the CPU parts run beside it. idle: called when little is queued, may submit other work. ready(n, flow): in any order.
    void frames(const std::function<const uint16_t*(int)>& raw, int count, const Raw& r, const std::function<void()>& idle, const std::function<void(int, cpu::FrameFlow&&)>& ready) {
        std::vector<Job> pool((size_t)std::min(count, kJobs));
        jobs.swap(pool);
        for (Job& j : jobs) { allocate(j); if (idle) idle(); }  // not in the loop: next to a busy GPU it takes twice as long
        weights();
        int next = 1, main = 1, left = count;                   // next frame to load; next frame to match (in order: `also` counts them)
        while (left) {
            bool did = false;
            int queued = 0, waiting = 0;
            for (Job& j : jobs)
                if (j.at == Job::kDone) ready(j.n, std::move(j.out)), j.at = Job::kFree, --left, did = true;
            for (Job& j : jobs) {
                if (j.at == Job::kFree || j.at == Job::kModel) continue;
                if (!j.seq->finished()) { ++queued; continue; }
                if (j.at == Job::kBright && j.n != main) { ++waiting; continue; }
                step(j, main), did = true;
                break;                                          // the frames that wait for the GPU first
            }
            if (did) continue;
            for (Job& j : jobs)
                if (j.at == Job::kModel && j.model.wait_for(std::chrono::seconds(0)) == std::future_status::ready) { step(j, main), did = true; break; }
            if (!did && next <= count && next - main < 2)
                for (Job& j : jobs)
                    if (j.at == Job::kFree) { load(j, next, raw(next), r), ++next, did = true; break; }
            if (did) continue;
            if (queued + waiting < 2 && idle) idle();
            Clock w(sect[queued ? "nothing to do" : "gpu idle, cpu fit"]);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        jobs.clear();
    }

private:
    cpu::Grid<cpu::V2> cam;                                   // D101: camera motion of the frame being decided
    std::unique_ptr<Buffer> vCam, resGrain;
    struct Model { cpu::Grid<cpu::V2> m, cam; cpu::Grid<double> factor; double ms = 0; };
    struct Job {
        enum At { kFree, kBright, kMatch, kModel, kDecide, kFold, kFold2, kDone } at = kFree;   // the submission (kModel: CPU thread) it waits for
        int n = 0;
        cpu::FrameFlow out;
        std::unique_ptr<Sequence> seq;
        std::unique_ptr<Buffer> raw, sums, res, u[2], v[2], foldB, list[2], vCam, resGrain;
        std::unique_ptr<Image> grey, mov[cpu::kLevels];
        std::shared_ptr<const cpu::GmPyramid> whole;
        std::future<Model> model;
        Model m;
        cpu::Grid<cpu::V2> fixed;                             // refold: the corrected motion
        std::vector<uint8_t> ask;
    };
    std::vector<Job> jobs;
    static constexpr int kJobs = 4;                           // frames in work at once: 3 leaves gaps, 7 gained nothing (G615)
    void allocate(Job& j) {
        Clock c(sect["allocate"]);
        const size_t t = tilesOf();
        j.seq = std::make_unique<Sequence>(g.ctx);
        j.raw = g.buf((size_t)L[0].h * L[0].w / 2, "fa raw"), j.grey = g.img(L[0].w, L[0].h, VK_FORMAT_R16_UNORM, "fa grey"), j.sums = g.buf(6 * t, "al sums"), j.res = g.buf(2 * t, "al res");
        for (int c = 0; c < 2; ++c) j.u[c] = g.buf(2 * t, "al u"), j.v[c] = g.buf(2 * t, "al v");
        for (int l = 0; l < cpu::kLevels; ++l) j.mov[l] = g.img(L[l].w, L[l].h, VK_FORMAT_R16_UNORM, "fa mov");
        if (!fold.empty()) j.foldB = g.buf(2 * t, "al fold");
    }
    void swap(Job& j) {                                       // the members the passes are recorded with
        std::swap(j.seq, seq), std::swap(j.raw, rawBuf), std::swap(j.grey, igrey), std::swap(j.sums, L[0].sums), std::swap(j.res, res), std::swap(j.foldB, foldB);
        std::swap(j.vCam, vCam), std::swap(j.resGrain, resGrain), std::swap(j.whole, wholeMov), std::swap(j.m.cam, cam), std::swap(j.m.factor, factor);
        std::swap(j.fixed, fixed), std::swap(j.ask, ask);
        for (int c = 0; c < 2; ++c) std::swap(j.u[c], L[0].u[c]), std::swap(j.v[c], v[c]), std::swap(j.list[c], listB[c]);
        for (int l = 0; l < cpu::kLevels; ++l) std::swap(j.mov[l], L[l].imov);
    }
    void load(Job& j, int n, const uint16_t* data, const Raw& r) {
        swap(j);
        j.n = n, j.out = {};
        uploadRaw(data, r);
        begin(), brightness(*rawBuf), start(), j.at = Job::kBright;
        whole(data, r, wholeMov);
        swap(j);
    }
    void step(Job& j, int& main) {                            // what follows the finished submission, up to the next one
        swap(j);
        if (j.at != Job::kModel) finishWait();
        switch (j.at) {
        case Job::kBright:
            j.out.gain = exposure(), ++main;
            begin(), record(*rawBuf, j.out), start(), j.at = Job::kMatch;
            break;
        case Job::kMatch:
            chains(j.out), j.at = Job::kModel;
            j.model = std::async(std::launch::async, [this, f = j.out.flow, w = std::move(wholeMov), gain = j.out.gain] { return model(f, w, gain); });
            break;
        case Job::kModel: {
            Model m = j.model.get();
            sect["cpu affine (thread)"] += m.ms, j.m.m = std::move(m.m), cam = std::move(m.cam), factor = std::move(m.factor);
            if (decideStart(j.out, j.m.m)) { start(), j.at = Job::kDecide; break; }
            [[fallthrough]];
        }
        case Job::kDecide:
            if (j.at == Job::kDecide) decideEnd(j.out, j.m.m);
            if (foldStart(j.out, j.m.m)) start(), j.at = Job::kFold;
            else j.at = Job::kDone;
            break;
        case Job::kFold: foldNext(j.m.m), start(), j.at = Job::kFold2; break;
        case Job::kFold2: foldEnd(j.out), j.at = Job::kDone; break;
        default: break;
        }
        swap(j);
    }
    void brightness(Buffer& grey) {                           // the tile means the exposure gain is measured from
        AlignPush p = push(0);
        p.mode = 1;
        if (fast) first(grey), til("tiles", "fa_tiles", {tx(L[0].iref), tx(L[0].iref), L[0].sums.get(), tx(igrey)}, p);
        else til("tiles", "al_tiles", {&grey, L[0].nv.get(), L[0].sums.get()}, p);
    }
    struct Own { std::unique_ptr<Buffer> raw, sums, res, u[2], v[2]; std::unique_ptr<Image> grey; };
    std::vector<Own> own;                                     // icaBatch: what each frame needs for itself
    cpu::Grid<double> voteW, factor;                          // D98: vote weights (reference only), residual factor of the frame being decided
    // D128: sums over 4 x 4 .. 32 x 32 raw px, for the camera motion measured on the whole picture (RAW frames only)
    std::shared_ptr<const cpu::GmPyramid> wholeRef, wholeMov;
    static constexpr int kWholeMin = 768;                       // smaller pictures (tests, crops) have too few 32 px sums for the first shift
    static bool wholeWanted() { const char* e = std::getenv("MFSRV2_WHOLE"); return !e || std::atoi(e); }
    void whole(const uint16_t* data, const Raw& r, std::shared_ptr<const cpu::GmPyramid>& to) {
        if (!o.cameraPrior || !wholeWanted() || std::min(L[0].h, L[0].w) < kWholeMin) return;
        Clock c(sect["cpu whole sums"]);
        to = std::make_shared<cpu::GmPyramid>(cpu::gmPyramid(data, L[0].h, L[0].w, r.black));
    }
    void weights() { if (o.cameraPrior && o.localPrior && voteW.v.empty()) voteW = cpu::voteWeight(A); }   // before model()
    Model model(const cpu::Grid<cpu::V2>& f, const std::shared_ptr<const cpu::GmPyramid>& mov, double gain) const {    // D45 camera motion, D98 local motion where enough tiles agree; any thread
        Model r;
        {
            Clock c(r.ms);
            cpu::Grid<cpu::V2> m = cpu::globalAffine(f, A);
            if (wholeRef && mov) {
                double cost[2] = {};
                const bool took = cpu::globalMotion(*wholeRef, *mov, (float)(1 / gain), L[0].n, L[0].h, L[0].w, m, cost);
                if (std::getenv("MFSRV2_ALIGN_STATS")) say("align whole picture: cost %.4f, tile fit %.4f -> %s, centre %.2f %.2f\n", cost[0], cost[1], took ? "whole picture" : "tile fit", m.at(m.ny / 2, m.nx / 2).x, m.at(m.ny / 2, m.nx / 2).y);
            }
            r.cam = m;
            if (o.localPrior) r.factor = cpu::priorCandidate(f, voteW, m);
            r.m = std::move(m);
        }
        return r;
    }
    void prior(cpu::FrameFlow& out, const cpu::Grid<cpu::V2>& m) {   // D45 decision per tile away from the camera motion
        if (decideStart(out, m)) submit(), decideEnd(out, m);
        if (foldStart(out, m)) submit(), foldNext(m), submit(), foldEnd(out);
    }
    static bool farFrom(const cpu::V2& x, const cpu::V2& y, double d) { return std::hypot(x.x - y.x, x.y - y.y) > d; }
    bool decideStart(const cpu::FrameFlow& out, const cpu::Grid<cpu::V2>& m) {
        { Clock c(cpuMs); put(*v[0], out.flow), put(*v[1], m); }
        auto far = [&](size_t i) { return farFrom(out.flow.v[i], m.v[i], 0.5); };
        const bool grain = fast && o.grainPrior;
        auto off = [&](size_t i) { return farFrom(out.flow.v[i], cam.v[i], cpu::kGrainJump); };
        bool any = !fast;                                  // no tile away from the camera motion: nothing to decide
        for (size_t i = 0; i < m.v.size() && !any; ++i) any = far(i) || (grain && off(i));
        if (!any) return false;
        begin();
        if (fast) {
            if (!iblur[1]) iblur[1] = g.img(L[1].w, L[1].h, VK_FORMAT_R16_UNORM, "fa blur");
            blur(L[1].imov, iblur[1]);
            AlignPush q = push(0);               // the tiles and vectors of level 0 on the half-size image
            q.W = L[1].w, q.H = L[1].h, q.n = L[0].n / 2, q.mode = 1;
            lis(0, "residual", small() ? "fa_residual8" : "fa_residual", {tx(iblur[0]), tx(iblur[1]), v[0].get(), v[1].get(), res.get(), L[0].u[1].get(), L[0].u[0].get()}, q, far);
            if (grain) {                         // D101: the same on the unblurred half-size images, own vector against the camera motion
                if (!vCam) vCam = g.buf(2 * cam.v.size(), "al camera"), resGrain = g.buf(2 * cam.v.size(), "al grain residual");
                put(*vCam, cam);
                lis(1, "residual", small() ? "fa_residual8" : "fa_residual", {tx(L[1].iref), tx(L[1].imov), v[0].get(), vCam.get(), resGrain.get(), L[0].u[1].get(), L[0].u[0].get()}, q, off);
            }
        } else {
            blur(*L[0].mov, *blurMov);
            til("residual", "al_residual", {blurRef.get(), blurMov.get(), v[0].get(), v[1].get(), res.get(), L[0].u[1].get(), L[0].u[0].get()}, push(0));
        }
        return true;
    }
    void decideEnd(cpu::FrameFlow& out, const cpu::Grid<cpu::V2>& m) {
        auto far = [&](size_t i) { return farFrom(out.flow.v[i], m.v[i], 0.5); };
        const bool grain = fast && o.grainPrior;
        auto off = [&](size_t i) { return farFrom(out.flow.v[i], cam.v[i], cpu::kGrainJump); };
        Clock c(cpuMs);
        std::vector<float> r = get(*res), rs = grain ? get(*resGrain) : std::vector<float>();
        for (size_t i = 0; i < m.v.size(); ++i)
        {
            // D128: a tile tried many places, so in noise its own vector always fits a little better. It must win by more than noise gives.
            // Only against a camera motion checked on the whole picture.
            const double n = half && wholeRef ? (double)fineCount((int)i) * 2 * s2h[2 * i] : 0, sd = std::sqrt(n);
            if (grain && off(i) && rs[2 * i + 1] < o.grainOdds * rs[2 * i] + kOwnGrain * sd) out.flow.v[i] = cam.v[i];
            else if (far(i) && r[2 * i + 1] < (factor.v.empty() ? 1.0 : factor.v[i]) * r[2 * i] + kOwn * sd) out.flow.v[i] = m.v[i];
        }
    }
    using Buf = std::unique_ptr<Buffer>;
    using Tex = std::unique_ptr<Image>;
    struct Level { int h, w, n, ny, nx; Buf ref, mov, nv, sums, noise, u[2]; Tex iref, imov, inv, itmp, r8, m8; };   // r8, m8: QCOM 8-bit copies
    static Res st(const Tex& t) { return {t.get(), Res::kStore}; }
    static Res tx(const Tex& t) { return {t.get(), Res::kNearest}; }
    struct Clock {
        double& t;
        std::chrono::steady_clock::time_point a = std::chrono::steady_clock::now();
        explicit Clock(double& x) : t(x) {}
        ~Clock() { t += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); }
    };
    Gpu& g;
    cpu::AlignOptions o;
    bool fast;   // fa_* shaders on 16-bit textures (ledger D51)
    std::unique_ptr<Sequence> seq;
    Level L[cpu::kLevels];
    Buf tmp, grad, v[2], res, blurRef, blurMov;
    Tex igrad, igrey, iblur[3];  // D45 on level 1: blurred reference, blurred moving frame (only once a tile needs it), between the axes
    Buf rawBuf;
    Raw rawInfo{};

    void uploadRaw(const uint16_t* data, const Raw& r) { uploadRaw(data, r, rawBuf); }
    void uploadRaw(const uint16_t* data, const Raw& r, Buf& to) {
        Clock w(sect["upload raw"]);
        const size_t bytes = (size_t)L[0].h * L[0].w * 2;
        if (!to) to = g.buf(bytes / 4, "fa raw");
        rawInfo = r;
        to->upload(data, bytes);
    }
    // Grey of a frame in two steps: first() -> igrey (RAW: FIR along x; given grey: a copy), from which the exposure gain is
    // measured; second() -> the level-0 texture divided by that gain (RAW: FIR along y).
    void first(Buffer& in) {
        AlignPush p = push(0);
        if (&in != rawBuf.get()) return pix("map", "fa_map", {&in, st(igrey), tx(L[0].iref)}, p);
        for (int i = 0; i < 3; ++i) p.taps[i] = rawInfo.taps[i];
        for (int i = 0; i < 4; ++i) p.taps[3 + i] = rawInfo.black[i];
        p.taps[7] = rawInfo.white;
        run("grey", "fa_grey", {&in, tx(L[0].iref), st(igrey)}, p, (p.W / 2 + 7) / 8, (p.H + 7) / 8, true);
    }
    void second(Buffer& in, const Tex& dst, float gain) {
        AlignPush p = push(0);
        p.gain = gain;
        if (&in != rawBuf.get()) return pix("map", "fa_map", {&in, st(dst), tx(igrey)}, p);
        for (int i = 0; i < 3; ++i) p.taps[i] = rawInfo.taps[i];
        p.mode = 1;
        pix("grey", "fa_grey", {&in, tx(igrey), st(dst)}, p);
    }
    std::vector<double> refMean;
    std::vector<float> s2, s2h;
    // Half-size finest step: the tiles of level 0 matched and solved on level 1 (a quarter of the pixels). The merge solves the motion again
    // per 4 x 4 block at full size (D57), so the tiles only have to land in the right place.
    bool half = false;
    Buf hSums, hNoise;
    static int halfRadius() { const char* e = std::getenv("MFSRV2_HALF_R"); return e ? std::atoi(e) : 2; }   // 2 half-size px = the 4 px of the full-size search
    // 8 x 8 tiles in one subgroup of 16 threads or more (fa_ica8, fa_residual8): the time went into the barriers of the 64-thread groups
    bool small() const { return half && L[0].n == 16 && g.ctx.caps().subgroupArith && g.ctx.caps().subgroupSize >= 16 && !std::getenv("MFSRV2_NO_SMALL"); }
    static bool halfWanted() { const char* e = std::getenv("MFSRV2_ALIGN_HALF"); return !e || std::atoi(e); }              // D119, 0 = full size
    static int lastSteps() { static const char* e = std::getenv("MFSRV2_LAST"); return e ? std::atoi(e) : 1; }             // D120, 0 = off
    static int lastBlocks() { static const char* e = std::getenv("MFSRV2_LAST_BLOCKS"); return e ? std::atoi(e) : 4; }     // of the four 2 x 2 blocks per thread
    static double kHalfSigma() { static const double v = std::getenv("MFSRV2_HALF_SIGMA") ? std::atof(std::getenv("MFSRV2_HALF_SIGMA")) : 1; return v; }
    // Level 1 with another blur: variance gain and squared autocorrelation of its noise (half-band * Gaussian * 2-tap box, every second pixel)
    void halfNoise() {
        const double hb[6] = {0.5, 0.299140906, 0, -0.0534363761, 0, 0.0042954701}, s = kHalfSigma();
        double g[9], sum = 0, k[20] = {}, e = 0, c = 1, a0 = 0;
        for (int i = 0; i < 9; ++i) g[i] = std::exp(-0.5 * (i - 4) * (i - 4) / (s * s)), sum += g[i];
        for (int i = 0; i < 11; ++i) { const double h = hb[std::abs(i - 5)]; e += h * h; for (int j = 0; j < 9; ++j) k[i + j] += 0.5 * h * g[j] / sum, k[i + j + 1] += 0.5 * h * g[j] / sum; }
        for (double x : k) a0 += x * x;
        for (int l = 1; l < 10; ++l) { double a = 0; for (int i = 0; i + 2 * l < 20; ++i) a += k[i] * k[i + 2 * l]; c += 2 * a * a / (a0 * a0); }
        o.pyrGain[1] = a0 * a0 / (e * e), o.pyrCorr[1] = c * c;
    }
    AlignPush fine() const {
        AlignPush p = push(0);
        if (half) p.W = L[1].w, p.H = L[1].h, p.n = L[0].n / 2;
        return p;
    }
    int fineCount(int i) const { const Level& q = L[half ? 1 : 0]; return cpu::tileRect(i / L[0].nx, i % L[0].nx, half ? L[0].n / 2 : L[0].n, q.h, q.w).count(); }
    cpu::Grid<cpu::M2> H0, A;
    // D123: a fine pattern that the half-size image has lost (or folded) gives a confident wrong match there. Such tiles, known from the reference
    // alone (share of the gradient energy that is left at half size), do not vote on the camera motion, and are decided on the full-size image.
    static float env(const char* n, float v) { const char* e = std::getenv(n); return e ? (float)std::atof(e) : v; }
    const float kFoldLo = env("MFSRV2_FOLD_LO", 0.1f), kFoldHi = env("MFSRV2_FOLD_HI", 0.25f), kFoldSnr = 1.0f, kFoldLook = env("MFSRV2_FOLD_LOOK", 0.4f);
    const float kOwn = env("MFSRV2_OWN", 2.0f), kOwnGrain = env("MFSRV2_OWN_GRAIN", 2.0f);   // D128: in standard deviations of a tile's summed noise
    static bool foldWanted() { const char* e = std::getenv("MFSRV2_FOLD"); return !e || std::atoi(e); }
    static double foldOdds() { static const double v = std::getenv("MFSRV2_FOLD_ODDS") ? std::atof(std::getenv("MFSRV2_FOLD_ODDS")) : 1.0; return v; }
    static double foldFar() { static const double v = env("MFSRV2_FOLD_FAR", 0.3f); return v; }   // nearer: the same match, the tile's own vector stays
    std::vector<uint8_t> fold;
    Buf foldA, foldB;                                          // two int vectors per tile, different where the tile is a fold (the shaders skip equal ones)
    void folds() {
        const size_t n = tilesOf();
        fold.assign(n, 0);
        std::vector<int32_t> a(2 * n, 0);
        int count = 0;
        for (size_t i = 0; i < n; ++i) {
            const float e0 = s2[2 * i + 1], left = s2h[2 * i + 1] / std::max(e0, 1e-20f), px = (float)cpu::tileRect((int)i / L[0].nx, (int)i % L[0].nx, L[0].n, L[0].h, L[0].w).count();
            const double w = std::min(std::max((left - kFoldLo) / (kFoldHi - kFoldLo), 1e-3f), 1.0f);
            A.v[i] = {A.v[i].xx * w, A.v[i].xy * w, A.v[i].yy * w};
            if (left < kFoldLook && e0 > kFoldSnr * px * s2[2 * i]) fold[i] = 1, ++count;
        }
        if (std::getenv("MFSRV2_ALIGN_STATS")) say("align: %d of %d tiles hold a pattern too fine for the half-size image\n", count, (int)n);
        if (!count) { fold.clear(); return; }
        if (!foldA) foldA = g.buf(2 * n, "al fold"), foldB = g.buf(2 * n, "al fold");
        foldA->upload(a.data(), a.size() * 4);
    }
    cpu::Grid<cpu::V2> fixed;                                  // the corrected motion of the frame in work
    std::vector<uint8_t> ask;                                  // its tiles to decide
    bool foldStart(const cpu::FrameFlow& out, const cpu::Grid<cpu::V2>& m) {   // the camera / local motion corrected on the full-size image against the tile's own vector
        if (fold.empty()) return false;
        const size_t n = m.v.size();
        std::vector<int32_t> on(2 * n, 0);
        ask.assign(n, 0);
        bool any = false;
        for (size_t i = 0; i < n; ++i)                          // a vector close to that motion already is settled
            if (fold[i] && std::hypot(out.flow.v[i].x - m.v[i].x, out.flow.v[i].y - m.v[i].y) > foldFar()) ask[i] = 1, on[2 * i] = 1, any = true;
        if (!any) return false;
        foldB->upload(on.data(), on.size() * 4);
        cpu::Grid<cpu::V2> h = m;
        for (auto& x : h.v) x = {0.5 * x.x, 0.5 * x.y};
        { Clock c(cpuMs); put(*v[0], out.flow), put(*v[1], h); }
        begin();
        AlignPush p = push(0);
        p.mode = 3, p.f = 4, p.r = 1;
        lis(0, "fold", small() ? "fa_last" : "fa_last_s", {tx(L[0].iref), tx(L[0].imov), foldB.get(), v[1].get(), foldA.get()}, p, [&](size_t i) { return ask[i] != 0; });
        return true;
    }
    void foldNext(const cpu::Grid<cpu::V2>& m) {
        cpu::Grid<cpu::V2>& c = fixed;
        c = vecs(*v[1]);
        for (size_t i = 0; i < c.v.size(); ++i) {
            c.v[i] = {2 * c.v[i].x, 2 * c.v[i].y};
            if (!ask[i] || !(std::hypot(c.v[i].x - m.v[i].x, c.v[i].y - m.v[i].y) <= 1.0)) c.v[i] = m.v[i];   // a correction, not a new match
        }
        put(*v[1], c);
        begin();
        AlignPush p = push(0);
        p.f = 1;
        lis(0, "fold", "fa_residual", {tx(L[0].iref), tx(L[0].imov), v[0].get(), v[1].get(), res.get(), foldA.get(), foldB.get()}, p, [&](size_t i) { return ask[i] != 0; });
    }
    void foldEnd(cpu::FrameFlow& out) {
        const cpu::Grid<cpu::V2>& c = fixed;
        const std::vector<float> r = get(*res);
        int took = 0;
        for (size_t i = 0; i < c.v.size(); ++i)
            if (ask[i] && std::hypot(c.v[i].x - out.flow.v[i].x, c.v[i].y - out.flow.v[i].y) > foldFar() && r[2 * i] >= foldOdds() * r[2 * i + 1]) out.flow.v[i] = c.v[i], ++took;
        if (std::getenv("MFSRV2_ALIGN_STATS")) say("align folds: %d tiles take the camera motion\n", took);
    }

    bool wantsNoise() const { return o.noiseGate || o.cameraPrior || o.consensus; }
    // D96: sample step of the finest ICA and chain residual (fine motion re-solves per 4 x 4 block at full resolution afterwards)
    static int alignSub() { static const int v = std::getenv("MFSRV2_ALIGN_SUB") ? std::atoi(std::getenv("MFSRV2_ALIGN_SUB")) : 1; return std::max(v, 1); }
    size_t tilesOf() const { return (size_t)L[0].ny * L[0].nx; }
    AlignPush push(int l) const {
        AlignPush p;
        p.W = L[l].w, p.H = L[l].h, p.n = L[l].n, p.NX = L[l].nx, p.NY = L[l].ny, p.zeroEdge = o.zeroEdge, p.gate = o.noiseGate;
        return p;
    }
    void begin() { seq->begin(); }
    void submit() { start(), finishWait(); }
    void start() { seq->end(), seq->submit(); }
    void finishWait() {
        Clock w(sect["submit+wait"]);
        seq->wait();
        for (auto& [k, t] : seq->scopeTimes()) ms[k] += t;
    }
    void run(const char* scope, const char* sh, const std::vector<Res>& b, const AlignPush& p, int gx, int gy, bool barrier) {
        seq->beginScope(scope);
        seq->dispatch(g.pipe(sh, b, sizeof(AlignPush)), b, &p, (uint32_t)gx, (uint32_t)gy);
        seq->endScope();
        if (barrier) seq->barrier();
    }
    void pix(const char* scope, const char* sh, const std::vector<Res>& b, const AlignPush& p) { run(scope, sh, b, p, (p.W + 7) / 8, (p.H + 7) / 8, true); }
    // The tiles of a list only: shader sh + "_l" with the list as its last binding. Same results, the other tiles would return at once.
    Buf listB[2];
    template <class Want> void lis(int slot, const char* scope, const std::string& sh, std::vector<Res> b, AlignPush p, const Want& want) {
        std::vector<int32_t> t;
        for (size_t i = 0; i < tilesOf(); ++i) if (want(i)) t.push_back((int32_t)i);
        if (t.empty()) return;
        if (!listB[slot]) listB[slot] = g.buf(tilesOf(), "al tile list");
        listB[slot]->upload(t.data(), t.size() * 4);
        b.push_back(listB[slot].get()), p.PNX = (int)t.size();
        const bool w = wide(sh);
        run(scope, (sh + (w ? "_w_l" : "_l")).c_str(), b, p, w ? (std::min(p.PNX, 8192) + 3) / 4 : std::min(p.PNX, 8192), (p.PNX + 8191) / 8192, true);
    }
    // Shaders with 16 threads per tile that have a version with four tiles per group
    bool wide(const std::string& sh) const {
        return g.ctx.caps().wide16 && (sh == "fa_match8" || sh == "fa_match16r1" || sh == "fa_ica8" || sh == "fa_residual8" || sh == "fa_last");
    }
    void til(const char* scope, const char* sh, const std::vector<Res>& b, const AlignPush& p, bool barrier = true) {
        if (wide(sh)) run(scope, (std::string(sh) + "_w").c_str(), b, p, (p.NX + 3) / 4, p.NY, barrier);
        else run(scope, sh, b, p, p.NX, p.NY, barrier);
    }

    void down(Buf Level::*i, int l, AlignPush p, int f) {
        pix("pyramid", "al_down", {(L[l - 1].*i).get(), tmp.get()}, p);
        p.H /= f, p.mode = 1;
        pix("pyramid", "al_down", {tmp.get(), (L[l].*i).get()}, p);
    }
    void down(Tex Level::*i, int l, AlignPush p, int f) {
        pix("pyramid", "fa_down", {tx(L[l - 1].*i), st(L[l].itmp)}, p);
        p.H /= f, p.mode = 1;
        pix("pyramid", "fa_down", {tx(L[l].itmp), st(L[l].*i)}, p);
    }
    template <class T>
    void pyramid(T Level::*img) {
        for (int l = 1; l < cpu::kLevels; ++l) {
            const int f = cpu::kFactor[l - 1], r = 2 * f;        // Gaussian sigma f/2, radius 4 sigma, then an f-tap box
            AlignPush p = push(l - 1);
            p.f = f, p.r = f / 2 + r;
            double k[17], sum = 0;
            for (int i = 0; i <= r; ++i) k[i] = std::exp(-0.5 * i * i / (l == 1 && half ? kHalfSigma() * kHalfSigma() : 0.25 * f * f)), sum += i ? 2 * k[i] : k[i];
            for (int i = 0; i < p.r; ++i) {
                double w = 0;
                for (int b = 0; b < f; ++b) if (int d = std::abs(f / 2 + i - b); d <= r) w += k[d];
                p.taps[i] = (float)(w / (sum * f));
            }
            down(img, l, p, f);
        }
    }
    AlignPush blurPush() const {
        AlignPush p = push(0);
        double k[13], sum = 0;
        p.r = 12;
        for (int i = 0; i <= 12; ++i) k[i] = std::exp(-0.5 * i * i / 9.0), sum += i ? 2 * k[i] : k[i];
        for (int i = 0; i <= 12; ++i) p.taps[i] = (float)(k[i] / sum);
        return p;
    }
    void blur(const Tex& src, const Tex& dst) {              // level-1 images: sigma 3 px in all = 1 px + the 2x2 box + 1.38 level-1 px
        AlignPush p = push(0);
        p.W = L[1].w, p.H = L[1].h, p.r = 4;
        double k[5], sum = 0;
        const double sigma = std::sqrt(9.0 - 1.0 - 0.25) / 2;
        for (int i = 0; i <= 4; ++i) k[i] = std::exp(-0.5 * i * i / (sigma * sigma)), sum += i ? 2 * k[i] : k[i];
        for (int i = 0; i <= 4; ++i) p.taps[i] = (float)(k[i] / sum);
        pix("blur", "fa_blur", {Res(src.get(), Res::kLinear), st(iblur[2])}, p);
        p.mode = 1;
        pix("blur", "fa_blur", {Res(iblur[2].get(), Res::kLinear), st(dst)}, p);
    }
    void blur(Buffer& src, Buffer& dst) {
        AlignPush p = blurPush();
        pix("blur", "al_blur", {&src, tmp.get()}, p);
        p.mode = 1;
        pix("blur", "al_blur", {tmp.get(), &dst}, p);
    }
    void match(int chain, int coarseRadius) {
        for (int l = cpu::kLevels - 1; l >= 0; --l) {
            const bool hf = half && !l;
            const Level& I = L[hf ? 1 : l];
            AlignPush p = l ? push(l) : fine();
            p.r = l ? coarseRadius : hf ? halfRadius() : 4, p.norm = cpu::kNorm[l], p.corr = (float)o.pyrCorr[hf ? 1 : l], p.mode = (l == 0) + (chain == 1 && (l == 0 || coarseRadius == 1) ? 2 : 0);
            p.q3 = (float)cpu::normIsf(0.01 / 3), p.qk = (float)cpu::normIsf(0.01 / ((2 * p.r + 1) * (2 * p.r + 1)));
            const Level& q = L[std::min(l + 1, cpu::kLevels - 1)];
            if (l < cpu::kLevels - 1) p.PNX = q.nx, p.PNY = q.ny, p.pn = q.n, p.f = hf ? 1 : cpu::kFactor[l];
            Buffer *prev = q.u[l < cpu::kLevels - 1 ? chain : 1 - chain].get(), *near = chain ? L[l].u[0].get() : L[l].sums.get();
            const char* name = l ? "match coarse" : "match fine";
            if (fast && qcom && l >= qMin && !hf) {
                p.taps[0] = bmW, p.taps[1] = bmH, p.taps[2] = sadScale, p.taps[3] = ssdScale;
                std::vector<Res> b{tx(L[l].iref), tx(L[l].imov), prev, L[l].noise.get(), L[l].u[chain].get(), q.u[0].get(), near};
                for (Res r : bmRes(l, false)) b.push_back(r);
                til(name, qSep ? "fa_match_qcoms" : "fa_match_qcom", b, p);
            } else if (fast && l && p.r == 1 && p.n == 16 && p.norm == 2 && p.PNX > 0 && o.noiseGate && !o.zeroEdge && small() && !std::getenv("MFSRV2_NO_MATCH16")) {
                til(name, "fa_match16r1", {tx(I.iref), tx(I.imov), prev, L[l].noise.get(), L[l].u[chain].get(), q.u[0].get(), near}, p);   // same decisions, one subgroup per tile
            } else if (fast) til(name, hf && small() && p.r == 2 && !std::getenv("MFSRV2_NO_MATCH8") ? "fa_match8" : "fa_match", {tx(I.iref), tx(I.imov), prev, (hf ? hNoise : L[l].noise).get(), L[l].u[chain].get(), q.u[0].get(), near}, p);
            else til(name, "al_match", {L[l].ref.get(), L[l].mov.get(), prev, L[l].noise.get(), L[l].u[chain].get(), q.u[0].get(), near}, p);
        }
    }
    // QCOM block matching: images of level l for the texture unit (R16 levels or their 8-bit copies); ref = true: the reference twice
    std::vector<Res> bmRes(int l, bool ref) {
        Image* a = q8 ? L[l].r8.get() : L[l].iref.get();
        Image* m = ref ? a : (q8 ? L[l].m8.get() : L[l].imov.get());
        if (qSep) return {Res(a, Res::kBmImage), Res(m, Res::kBmImage), Res(a, Res::kBmSampler)};
        return {Res(a, Res::kBlockMatch), Res(m, Res::kBlockMatch)};
    }
    // The units of the hardware sums (the extension does not say): one block pair summed by the texture unit and by texelFetch of the
    // same images. Scales take the sums to the decoded grey of fa_match (dec: / 0.7).
    void probe() {
        auto out = g.buf(4, "bm probe");
        Image* a = q8 ? L[qMin].r8.get() : L[qMin].iref.get();
        begin();
        std::vector<Res> b = bmRes(qMin, true);
        b.push_back(Res(a, Res::kNearest)), b.push_back(Res(a, Res::kNearest)), b.push_back(out.get());
        run("probe", qSep ? "fa_bmprobes" : "fa_bmprobe", b, push(qMin), 1, 1, true);
        submit();
        std::vector<float> r = get(*out);
        const bool ok = r[0] > 0 && r[1] > 0 && r[2] > 0 && r[3] > 0 && std::isfinite(r[0] + r[1] + r[2] + r[3]);
        say("align: qcom probe hw SAD %.6g sw %.6g, hw SSD %.6g sw %.6g -> %s\n", r[0], r[1], r[2], r[3], ok ? "on" : "OFF");
        if (!ok) { qcom = q8 = false; return; }
        sadScale = (float)(r[1] / r[0] / 0.7), ssdScale = (float)(r[3] / r[2] / 0.49);
    }
    bool qcom = false, q8 = false, qSep = false;
    int qMin = 0;
    float bmW = 0, bmH = 0, sadScale = 0, ssdScale = 0;
    std::vector<float> get(Buffer& b) {
        std::vector<float> t(b.bytes() / 4);
        b.download(t.data(), t.size() * 4);
        return t;
    }
    std::vector<double> means(int l) {  // of whole tiles; partial ones are 0 = skipped, as in exposure_gain
        std::vector<float> s = get(*L[l].sums);
        std::vector<double> m(s.size() / 6);
        for (size_t i = 0; i < m.size(); ++i)
            if (cpu::tileRect((int)i / L[l].nx, (int)i % L[l].nx, L[l].n, L[l].h, L[l].w).count() == L[l].n * L[l].n) m[i] = s[6 * i + 4];
        return m;
    }
    cpu::Grid<cpu::I2> ints(Buffer& b) {
        cpu::Grid<cpu::I2> t(L[0].ny, L[0].nx);
        static_assert(sizeof(cpu::I2) == 8, "");
        b.download(t.v.data(), t.v.size() * 8);
        return t;
    }
    cpu::Grid<cpu::V2> vecs(Buffer& b) {
        std::vector<float> f = get(b);
        cpu::Grid<cpu::V2> t(L[0].ny, L[0].nx);
        for (size_t i = 0; i < t.v.size(); ++i) t.v[i] = {f[2 * i], f[2 * i + 1]};
        return t;
    }
    void put(Buffer& b, const cpu::Grid<cpu::V2>& t) {
        std::vector<float> f(2 * t.v.size());
        for (size_t i = 0; i < t.v.size(); ++i) f[2 * i] = (float)t.v[i].x, f[2 * i + 1] = (float)t.v[i].y;
        b.upload(f.data(), f.size() * 4);
    }
};

}  // namespace mfsrv2
