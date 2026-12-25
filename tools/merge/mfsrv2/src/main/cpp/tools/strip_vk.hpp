// SPDX-License-Identifier: Apache-2.0
// Fast merge (ledger D52): the burst is merged in horizontal strips of the output. For each strip only the rows a frame can
// contribute are uploaded, so GPU memory depends on width, scale and strip height, not on the image height or the frame count
// (except two bytes per uploaded RAW sample). Same maths as nodes N1, N6, N10 - N17, D44; shaders fm_*.comp.
#pragma once
#include <optional>
#include <cstdlib>
#include "../cpu/nodes.hpp"
#include "../framework/memguard.hpp"
#include "gpu.hpp"
#include "pixels.hpp"

#include <chrono>
#include <cstring>
#include <functional>

namespace mfsrv2 {

struct StripPush {  // shaders/nodes/strip.glsl
    int32_t W, H, NX, NY, T, S, ry, rh, sy, sh, oy, oh, first, frame;
    float gain, kDetail, kDenoise, dTh, dTr, rMax, a[3], b[3];
    float black[4], white;
    int32_t opening = 0;  // fm_rfinal: 0 = 5x5 minimum; 1 = opening max3+min7; 2 = max5+min13 (raw px)
};
static_assert(sizeof(StripPush) == 128, "must match strip.glsl and stay within 128 bytes");

class StripMerger {
public:
    std::map<std::string, double> ms;
    double uploadMs = 0, waitMs = 0, allocMs = 0, readMs = 0, sinkMs = 0;
    int strips = 0;
    StripPush push() const { return base; }
    bool context = true;                   // kernel law of D56; false = the plain threshold law (paper mode)
    bool fine = true;                      // D57-D59: 4 px block motion, its median, rejection across edges
    int chromaKernel = 0;                  // D77: R/B kernel exponent x (1 - code / 8); 4 = 1.4x wider than green
    bool exposureWeight = false;           // D72: a frame of other exposure counts by its noise (bit 16)
    Image* netM = nullptr;                 // D122: kernel change of KernelNet, whole image at half resolution (pk_vk.hpp)
    bool phase = false;                    // D87: phase-locked coverage notch after fm_final (fm_phase.comp)
    bool guideBicubic = false;             // D88: robustness guides resampled bicubic, not Dodgson quadratic (bit 17)
    bool demosaic = true;                  // D60 / D61: demosaic of the reference where the burst is rejected, soft switch
    int opening = 0;                       // fm_rfinal robustness morphology: 0 = 5x5 minimum; 1 = max3+min7; 2 = max5+min13 (raw px)
    std::function<void(const char*, Image&)> dump;  // checks: called after the first strip with the maps of the last frame
    std::vector<float>* rcOut = nullptr;  // checks: receives Rc (H x W)
    Pixels* cleanOut = nullptr;     // D112: receives the clean candidate (H x W x 3, 1x at every scale); needs the sparse path
    std::vector<uint32_t>* evidenceOut = nullptr;  // D112: its evidence, 2 x 2 halves per quad (cl_out.comp)
    std::vector<float>* sfOut = nullptr;  // D92: receives the single-frame image (OH x OW x 3) for the scene gate (opening bit 18)

    // rows: strip height in RAW rows (even). tables: [3][2][L + 1].
    StripMerger(Gpu& gpu, const Push& p, const double black[4], double white, const std::vector<float>& tables, int frames, int rows)
        : g(gpu), F(frames), rowsMax(std::min(rows & ~1, p.H)), seqs{Sequence(gpu.ctx, 1024, 512), Sequence(gpu.ctx, 1024, 512)} {
        base = pushOf(p, black, white);
        tab = g.buf(tables.size(), "fm tables"), tab->upload(tables.data(), tables.size() * 4);
    }
    static StripPush pushOf(const Push& p, const double black[4], double white) {
        StripPush base{};
        base.W = p.W, base.H = p.H, base.NX = p.NX, base.NY = p.NY, base.T = p.T, base.S = p.S;
        base.gain = 1, base.kDetail = p.kDetail, base.kDenoise = p.kDenoise, base.dTh = p.dTh, base.dTr = p.dTr, base.rMax = p.rMax;
        for (int i = 0; i < 3; ++i) base.a[i] = p.a[i], base.b[i] = p.b[i];
        for (int i = 0; i < 4; ++i) base.black[i] = (float)black[i];
        base.white = (float)white;
        return base;
    }

    // frame(n) -> its RAW (H x W); flow[n - 1] (NY x NX x 2, raw px) and gain[n - 1] of the moving frames. sink(first output row,
    // rows, RGB) is called once per strip, top to bottom.
    void run(const std::function<const uint16_t*(int)>& frame, const std::vector<cpu::Img<float>>& flow, const std::vector<float>& gain,
             const std::function<void(int, int, const float*)>& sink) {
        out_ = &sink;
        std::vector<float> v;                                  // all moving frames: x, y, span, 0 per tile
        for (int n = 1; n < F; ++n) {
            const auto& f = flow[(size_t)n - 1];
            auto span = cpu::flowSpan(f);
            for (size_t i = 0; i < span.v.size(); ++i) v.insert(v.end(), {f.v[2 * i], f.v[2 * i + 1], span.v[i], 0.f});
        }
        if (F > 1) fl = g.buf(v.size(), "fm flow"), fl->upload(v.data(), v.size() * 4);
        base.opening = opening | (demosaic ? 256 : 0) | (fine && F > 1 ? 512 : 0) | ((chromaKernel & 7) << 13) | (exposureWeight ? 65536 : 0) | (guideBicubic ? 131072 : 0) |
                        (sfOut && demosaic && !phase ? 262144 : 0);
        if (sparse()) base.opening |= 1048576;                 // D115 / D116: edge weight, r and Rc once per quad
        if (phase) base.opening |= 2097152;
        for (auto [env, bit] : {std::pair{"MFSRV2_NO_BOTH", 1024}, {"MFSRV2_NO_EDGEFULL", 2048}, {"MFSRV2_NO_FINEMV", 4096}, {"MFSRV2_NO_ALIAS", 524288}})
            if (std::getenv(env)) base.opening |= bit;                 // tests: switch single D57-D59 parts off
        if (const char* e = std::getenv("MFSRV2_CHROMA_KERNEL")) base.opening = (base.opening & ~(7 << 13)) | ((std::atoi(e) & 7) << 13);   // D77 test: R/B kernel exponent x (1 - code / 8)
        // D117: every frame is prepared once for a tall region (the whole image at 1x) and dropped; only the sums stay, in bands of rowsMax
        // rows. Strips of rowsMax rows made each strip load all rows its largest vectors reach (4.3 x the image on a 16-frame burst with
        // moving things). The image is then finished band by band.
        const char* rg = std::getenv("MFSRV2_REGIONS");        // 2 at 1x: about 0.6 s faster than 4 on a 16-frame 12.5 MP burst, 131 MiB more (G615)
        const int regions = std::max(base.S * base.S, rg ? std::atoi(rg) : base.S == 1 && roomy() ? 2 : 4), tall = sparse() ? std::max(rowsMax, (base.H / regions + 255) & ~255) : rowsMax;
        std::vector<std::vector<StripPush>> plan;
        int movRows = 0, mapRows = 0, refRows = 0;             // the largest regions
        const bool cl = clean();
        for (int oy = 0; oy < base.H; oy += tall) {
            plan.push_back(strip(oy, std::min(tall, base.H - oy), flow, gain));
            for (auto& q : plan.back()) movRows = std::max(movRows, q.rh);
            mapRows = std::max(mapRows, plan.back()[0].sh);
        }
        for (int oy = 0; oy < base.H; oy += rowsMax) refRows = std::max(refRows, strip(oy, std::min(rowsMax, base.H - oy), {}, {})[0].rh);
        const size_t row = (size_t)base.W;
        const int K = std::max(std::min(batch(), F - 1), 1);
        for (auto& ps : plan) {
            const StripPush& p = ps[0];
            const int nb = (p.oh + rowsMax - 1) / rowsMax;
            auto load = [&](Buf& b, int n, const StripPush& c) { Timer up(uploadMs); b->upload(frame(n) + (size_t)c.ry * row, (size_t)c.rh * row * 2); };
            if (F > 1) {
                { Timer t(allocMs); allocate(movRows, mapRows, tall); }
                load(raw[(size_t)(cur * K)], 0, p);
                seq().begin(), recordReference(p), kick();
                for (int n = 1; n < F; n += K) {
                    for (int k = 0; k < K && n + k < F; ++k) load(raw[(size_t)(cur * K + k)], n + k, ps[(size_t)(n + k)]);
                    seq().begin(), recordBatch(ps, n, std::min(K, F - n)), kick();
                }
                drain();
                if (dump && !strips)
                    for (auto& [n, t] : {std::pair<const char*, Image*>{"mu1", mu1.get()}, {"sg1", sg1.get()}, {"m1", m1.get()}, {"terms", terms.get()}, {"mun", mun.get()}, {"z", z.get()}}) if (t) dump(n, *t);
                if (cl) recordNeff(p);
                if (&ps == &plan.back()) { Timer t(allocMs); release(); }
            }
            { Timer t(allocMs); allocateFinal(refRows); }
            for (int b = 0; b < nb; ++b) {
                const int oy = p.oy + b * rowsMax;
                StripPush c = strip(oy, std::min(rowsMax, p.oy + p.oh - oy), {}, {})[0];
                load(rawF[cur], 0, c);
                seq().begin(), recordFinal(c, F > 1 ? b : -1, law(p, mixed(ps)).first, cl ? &p : nullptr), done[cur] = Band{c, F > 1 ? b : -1}, kick();
                ++strips;
            }
            drain();
        }
        for (Tex* t : {&cq, &cD, &cE, &cW}) t->reset();
        for (int s = 0; s < 2; ++s) cRgb[s].reset(), cEv[s].reset();
        cN.reset();
    }

private:
    static constexpr int kGreyBand = 512;                      // rows of the grey and edge scratch
    static constexpr int kBatch = 4;                           // most moving frames merged per dispatch (layers of the shaders)
    int batch() const { return sparse() ? 2 : kBatch; }
    void submit() { seqs[cur].submit(), busy[cur] = true, drain(); }
    void finishBand(const StripPush& c, int b, int s, const std::function<void(int, int, const float*)>& sink) {
        Timer rd(readMs);
        const size_t row = (size_t)base.W;
        const int oh = c.oh * base.S;
        const float* px = static_cast<const float*>(rgb[s]->mapped());
        if (px) rgb[s]->willRead(0, (size_t)oh * base.W * base.S * 12);
        else out.resize((size_t)rowsMax * base.S * base.W * base.S * 3), rgb[s]->download(out.data(), (size_t)oh * base.W * base.S * 12), px = out.data();
        if (rcOut && b >= 0) {
            const bool half = sparse();                        // one value per quad
            const size_t w4 = half ? row / 2 : (row + 3) & ~(size_t)3;
            std::vector<float> t(w4 * (size_t)(half ? c.oh / 2 : c.oh));
            Rc[(size_t)b]->download(t.data(), t.size() * 4), rcOut->resize((size_t)base.H * row);
            for (size_t y = 0; y < (size_t)c.oh; ++y) {
                float* d = &(*rcOut)[((size_t)c.oy + y) * row];
                if (half) for (size_t x = 0; x < row; ++x) d[x] = t[(y / 2) * w4 + x / 2];
                else std::copy_n(&t[y * w4], row, d);
            }
        }
        if (sfOut && demosaic && !phase) {                      // D92: fm_final wrote the single-frame image into DW (rgb, 0)
            const size_t ow = (size_t)base.W * base.S, n = (size_t)oh * ow;
            std::vector<float> t(4 * n);
            DW[s]->download(t.data(), t.size() * 4), sfOut->resize((size_t)base.H * base.S * ow * 3);
            float* d = &(*sfOut)[(size_t)c.oy * base.S * ow * 3];
            for (size_t i = 0; i < n; ++i) d[3 * i] = t[4 * i], d[3 * i + 1] = t[4 * i + 1], d[3 * i + 2] = t[4 * i + 2];
        }
        if (cRgb[s]) {                                            // D112
            const size_t n = (size_t)c.oh * base.W * 3, e = (size_t)(c.oh / 2) * (row / 2) * 2;
            cleanOut->v.resize((size_t)base.H * base.W * 3), evidenceOut->resize((size_t)(base.H / 2) * (row / 2) * 2);
            cleanOut->get(*cRgb[s], (size_t)c.oy * base.W * 3, n), cEv[s]->download(&(*evidenceOut)[(size_t)(c.oy / 2) * (row / 2) * 2], e * 4);
        }
        rd.stop();
        Timer sk(sinkMs);
        sink(c.oy * base.S, oh, px);
    }
    using Buf = std::unique_ptr<Buffer>;
    using Tex = std::unique_ptr<Image>;
    struct Timer {
        double& t;
        bool on = true;
        std::chrono::steady_clock::time_point a = std::chrono::steady_clock::now();
        explicit Timer(double& x) : t(x) {}
        void stop() { if (on) t += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(), on = false; }
        ~Timer() { stop(); }
    };
    Gpu& g;
    int F, rowsMax;
    // Speed: two sequences take turns. While the GPU works on one, the CPU loads the RAW of the next or converts the band before;
    // `cur` picks the sequence and its own copy of every buffer the CPU touches. Order on the queue is unchanged, so are the results.
    Sequence seqs[2];
    struct Band { StripPush c; int b = -1; };
    std::optional<Band> done[2];                               // a finished-image band the sequence is working on
    bool busy[2] = {};
    int cur = 0;
    const std::function<void(int, int, const float*)>* out_ = nullptr;
    Sequence& seq() { return seqs[cur]; }
    void collect(int s) {
        if (!busy[s]) return;
        busy[s] = false, waitMs += seqs[s].wait();
        for (auto& [k, t] : seqs[s].scopeTimes()) ms[k] += t;
        if (done[s]) { Band d = *done[s]; done[s].reset(), finishBand(d.c, d.b, s, *out_); }
    }
    void kick() { seqs[cur].submit(), busy[cur] = true, cur ^= 1, collect(cur); }
    void drain() { collect(cur), collect(cur ^ 1); }           // the older one first
    StripPush base;
    std::vector<float> out;
    Buf tab, Ru, rgb[2], V, DW[2], fl, blkRaw, blk, rawF[2];
    std::vector<Buf> raw, info, A, Rc;                         // raw: per layer of a batch; info: layer -> frame, region, gain; A, Rc: sums per band
    Buf none, cRgb[2], cEv[2], cN;
    Tex cq, cx, cy, cPr, cTmp, cT[2], cV[2], cP[2], cErr[2], cD, cE, cW;     // D112
    double neff = 1;
    Tex blkR, blkT, fq, fz, fom, qG, cG, tabT, mu1, sg1, m1, terms, q, z, om, mun, R, r, rK, rHV, rG, E, sep, stab, sgn, gtmp, g1, gn, eW, eH4, eH1;

    bool roomy() const {                                       // the larger regions fit above the memory guard's reserve (always where /proc is missing)
        const uint64_t avail = memguard::procKb("/proc/meminfo", "MemAvailable") << 10, total = memguard::procKb("/proc/meminfo", "MemTotal") << 10;
        return !avail || avail + g.ctx.memory().spare() > std::max<uint64_t>(768ull << 20, total / 10) + (uint64_t)base.W * base.H * (82 + F);   // GPU 52 + F bytes per pixel, pictures 30
    }
    static int even(int v) { return v & ~1; }
    bool clean() const { return cleanOut && evidenceOut && demosaic && F > 2 && sparse(); }
    bool sparse() const { return fine && base.T == 16 && opening == 0 && !phase && guideBicubic && !std::getenv("MFSRV2_FINE_DENSE"); }   // D115: motion sums on every second pixel; D116: robustness per quad
    // Push constants of every frame for one strip: the rows of it that can be read (kMargin covers the widest filter chain:
    // 3x3 samples + bilinear covariance + its 2x2 gradients; resampled 3x3 means).
    std::vector<StripPush> strip(int oy, int oh, const std::vector<cpu::Img<float>>& flow, const std::vector<float>& gain) const {
        constexpr int kMargin = 10;
        const int H = base.H, T = base.T;
        StripPush p = base;
        const int nf = flow.empty() ? 1 : F;                   // no flow: the reference only
        const int halo = clean() ? 48 : opening == 2 ? 8 : opening == 1 ? 4 : 2;  // map rows the robustness minimum (or opening) reads past the strip
        p.oy = oy, p.oh = oh, p.sy = even(std::max(oy - halo, 0)), p.sh = std::min(even(oy + oh + halo + 1), H) - p.sy;
        p.first = F == 1;
        auto region = [&](double lo, double hi) {
            p.ry = even(std::clamp((int)std::floor(lo) - kMargin, 0, H - 2));
            p.rh = std::clamp(even((int)std::ceil(hi) + kMargin + 1), p.ry + 2, H) - p.ry;
        };
        std::vector<StripPush> out;
        region(p.sy, p.sy + p.sh);
        out.push_back(p);
        const int t0 = std::max(p.sy / T - 1, 0), t1 = std::min((p.sy + p.sh - 1) / T + 1, base.NY - 1);
        for (int n = 1; n < nf; ++n) {
            float lo = 1e9f, hi = -1e9f;
            for (int ty = t0; ty <= t1; ++ty)
                for (int tx = 0; tx < base.NX; ++tx) lo = std::min(lo, flow[(size_t)n - 1].at(ty, tx, 1)), hi = std::max(hi, flow[(size_t)n - 1].at(ty, tx, 1));
            region(p.sy + lo, p.sy + p.sh + hi);
            p.gain = gain[(size_t)n - 1], p.first = n == 1, p.frame = n - 1;
            out.push_back(p);
        }
        return out;
    }
    void allocate(int rows, int mapRows, int tall) {   // rows: of the largest region of any frame
        if (mu1) return;
        const int W = base.W, QW = W / 2, K = std::min(batch(), F - 1);
        const bool half = sparse();                            // D116: maps per quad
        auto tex = [&](int w, int h, VkFormat f, const char* n) { return g.img(w, std::max(h, 1), f, n); };
        const VkFormat u16x4 = VK_FORMAT_R16G16B16A16_UNORM, f16x4 = VK_FORMAT_R16G16B16A16_SFLOAT, f32 = VK_FORMAT_R32_SFLOAT, f16 = VK_FORMAT_R16_SFLOAT, f32x4 = VK_FORMAT_R32G32B32A32_SFLOAT;
        mu1 = tex(QW, rows / 2, u16x4, "fm mu1"), sg1 = tex(QW, rows / 2, f16x4, "fm sg1");
        if (half) tabT = tex((int)(tab->bytes() / 24), 3, VK_FORMAT_R16G16_SFLOAT, "fm table");
        else m1 = tex(W, mapRows, u16x4, "fm m1"), terms = tex(W, mapRows, f16x4, "fm terms"), sep = tex(W, mapRows, f16x4, "fm ref std"), stab = tex(W, mapRows, f16x4, "fm noise std");
        q = g.img(QW, rows / 2, u16x4, "fm quads", K), om = g.img(QW, rows / 2, f16x4, "fm omega", K), z = tex(QW, rows / 2, f32, "fm z");
        mun = tex(QW, rows / 2, u16x4, "fm mean"), sgn = tex(QW, rows / 2, f16x4, "fm moving std");
        if (half) R = g.img(QW, mapRows / 2, VK_FORMAT_R8G8B8A8_UNORM, "fm R", K), r = tex(QW, rowsMax / 2, VK_FORMAT_R32_UINT, "fm r");
        else R = g.img((W + 3) / 4, mapRows, VK_FORMAT_R32G32B32A32_UINT, "fm R", K), r = tex((W + 3) / 4, rowsMax, VK_FORMAT_R32G32B32A32_UINT, "fm r");
        for (int n = 1; n < F; n += K) info.push_back(g.buf(4 * kBatch, "fm info"));
        const size_t nb = (size_t)(W / 4) * (base.H / 4) * K * 4;
        if (half) blkR = tex(W / 4, base.H / 4, f32x4, "fm blocks raw"), blkT = g.img(W / 4, base.H / 4, f32x4, "fm blocks", K);
        else if (fine) blkRaw = g.buf(nb, "fm blocks raw"), blk = g.buf(nb, "fm blocks");
        E = half ? g.img(QW, mapRows / 2, VK_FORMAT_R16_SFLOAT, "fm edge weight", K) : g.img(W, std::max(rowsMax, 1), VK_FORMAT_R16_SFLOAT, "fm edge weight", K);
        if (fine) {
            gtmp = tex(QW, std::min(rows, kGreyBand) / 2 + 6, f16x4, "fm grey tmp"), g1 = tex(W, rows, f16, "fm ref grey"), gn = tex(W, rows, f16, "fm moving grey");
            if (half) eH4 = tex(QW, kGreyBand / 2 + 16, f16x4, "fm edge sums"), eH1 = tex(QW, kGreyBand / 2 + 16, VK_FORMAT_R16G16_SFLOAT, "fm edge sums 2");
            else eH4 = tex(W, rowsMax + 8, f32x4, "fm edge sums"), eH1 = tex(W, rowsMax + 8, f32, "fm edge sums 2"), eW = tex(W, rowsMax + 10, f32, "fm edge warped grey");
        }
        if (clean()) {
            const int hw = (W + 2) / 4, hh = (mapRows + 2) / 4, qh = mapRows / 2;
            const VkFormat rg32 = VK_FORMAT_R32G32_SFLOAT, rg16 = VK_FORMAT_R16G16_SFLOAT;
            cq = tex(2 * hw, 2 * hh, u16x4, "cl quads"), cG = tex(2 * hw, 2 * hh, VK_FORMAT_R16_UNORM, "cl ref brightness"), qG = tex(QW, rows / 2, VK_FORMAT_R16_UNORM, "cl brightness"), cx = tex(hw, hh, f16x4, "cl gx"), cy = tex(hw, hh, f16x4, "cl gy"), cPr = tex(hw, hh, f32x4, "cl products"), cTmp = tex(hw, hh, f32x4, "cl tmp");
            for (int i = 0; i < 2; ++i) cT[i] = tex(hw, hh, f32x4, "cl tensor"), cV[i] = g.img(hw, std::max(hh, 1), rg32, "cl motion", i ? K : 1), cP[i] = tex(hw, hh, rg32, "cl step"), cErr[i] = g.img(QW, std::max(qh, 1), rg16, "cl misfit", i ? K : 1);
            cD = tex(QW, qh, f16x4, "cl sum"), cE = tex(QW, qh, f16x4, "cl evidence"), cW = tex(QW, qh, f32, "cl weights"), cN = g.buf((size_t)(W / 16) * (tall / 16 + 1), "cl neff");
        }
        for (int k = 0; k < 2 * K; ++k) raw.push_back(g.buf((size_t)rows * W / 2, "fm raw"));
        const size_t N = (size_t)rowsMax * W;
        for (int b = 0; b < (tall + rowsMax - 1) / rowsMax; ++b)
            A.push_back(g.buf(3 * N * base.S * base.S, "fm sums")), Rc.push_back(g.buf(half ? N / 4 : (size_t)rowsMax * ((W + 3) & ~3), "fm Rc", true));
        Ru = g.buf(half ? 4 : (size_t)rowsMax * ((W + 3) & ~3), "fm Ru");
    }
    void release() {                                           // the per-frame maps: the last region has its sums
        for (Tex* t : {&tabT, &mu1, &sg1, &m1, &terms, &q, &om, &z, &mun, &sgn, &R, &r, &E, &sep, &stab, &gtmp, &g1, &gn, &eW, &eH4, &eH1, &cx, &cy, &cPr, &cTmp, &cT[0], &cT[1], &cV[0], &cV[1], &cP[0], &cP[1], &cErr[0], &cErr[1], &cG, &qG}) t->reset();
        raw.clear(), blkRaw.reset(), blk.reset(), blkR.reset(), blkT.reset();
    }
    void allocateFinal(int rows) {
        if (rawF[0]) return;
        const int W = base.W, QW = W / 2;
        const VkFormat f32 = VK_FORMAT_R32_SFLOAT;
        fq = g.img(QW, rows / 2, VK_FORMAT_R16G16B16A16_UNORM, "fm final quads"), fz = g.img(QW, rows / 2, f32, "fm final z"), fom = g.img(QW, rows / 2, VK_FORMAT_R16G16B16A16_SFLOAT, "fm final omega");
        if (demosaic) rK = g.img(W, rows, f32, "fm ref levelled"), rHV = g.img(W, rows, VK_FORMAT_R32G32B32A32_SFLOAT, "fm ref green estimates"), rG = g.img(W, rows, f32, "fm ref green");
        const size_t O = (size_t)rowsMax * W * base.S * base.S;
        V = g.buf(phase ? 3 * O : 4, "fm merged");
        for (int s = 0; s < 2; ++s) rgb[s] = g.buf(3 * O, "fm rgb", true), DW[s] = g.buf(phase || sfOut ? 4 * O : 4, "fm weights"), rawF[s] = g.buf((size_t)rows * W / 2, "fm final raw");
        if (F == 1) none = g.buf(3 * O, "fm no sums");         // full size: Mali reads the sums ahead of the test that skips them
        for (int s = 0; s < 2 && clean(); ++s) cRgb[s] = g.buf(3 * (size_t)rowsMax * W, "cl rgb", true), cEv[s] = g.buf((size_t)rowsMax / 2 * QW * 2, "cl evidence out", true);
    }
    bool mixed(const std::vector<StripPush>& ps) const {       // D114: a frame of another exposure (its D72 factor counts); 1x only, no gain at 2x
        bool m = false;
        for (int n = 1; n < F; ++n) m |= exposureWeight && base.S == 1 && std::abs(ps[(size_t)n].gain - 1.0f) > 0.05f;
        return m && !std::getenv("MFSRV2_NO_WEAK_KERNEL");
    }
    StripPush law(StripPush c, bool mix) const { return c.first = context ? (mix ? 2 : 1) : 0, c; }   // fm_omega reads its law from `first`
    static Res st(const Tex& t, int layer = -1) { return {t.get(), Res::kStore, layer}; }
    static Res nr(const Tex& t, int layer = -1) { return {t.get(), Res::kNearest, layer}; }
    static Res li(const Tex& t, int layer = -1) { return {t.get(), Res::kLinear, layer}; }
    void pass(const char* scope, const char* sh, const std::vector<Res>& b, const StripPush& p, int w, int h, bool barrier = true) {
        seq().beginScope(scope);
        seq().dispatch(g.pipe(sh, b, sizeof(StripPush)), b, &p, (uint32_t)(w + 7) / 8, (uint32_t)(h + 7) / 8);
        seq().endScope();
        if (barrier) seq().barrier();
    }
    void grey(const char* first, Res quads, const Tex& to, StripPush p) {   // half-band filtered grey of the region, in bands
        for (int y = 0; y < p.rh; y += kGreyBand) {
            p.sy = y, p.sh = std::min(kGreyBand, p.rh - y);
            pass("grey", first, {quads, st(gtmp)}, p, p.W / 2, p.sh / 2 + 6);
            pass("grey", "fm_greyy", {nr(gtmp), st(to)}, p, p.W / 2, p.sh / 2);
        }
    }
    void recordReference(const StripPush& p) {
        const int W = p.W, QW = W / 2;
        pass("front", "fm_front", {raw[(size_t)(cur * std::min(batch(), F - 1))].get(), st(q, 0), st(z)}, p, QW, p.rh / 2);
        if (fine) {                                             // D59: full-resolution grey of the reference region
            grey("fm_greyx_ref", nr(q, 0), g1, p);              // the reference borrows layer 0 of the moving frames' quads
        }
        pass("ref stats", "fm_refstats", {nr(q, 0), st(mu1), st(sg1)}, p, QW, p.rh / 2);
        if (sparse()) pass("ref stats", "fm_table", {tab.get(), st(tabT)}, p, (int)tabT->width(), 3);
        else pass("ref stats", "fm_refterms", {li(mu1), li(sg1), tab.get(), st(m1), st(terms), st(sep), st(stab)}, p, W, p.sh);
        if (clean()) {                                          // D112: gradients of the reference and their window sums, once
            const int hw = (W + 2) / 4, hh = (p.sh + 2) / 4;
            pass("clean", "cl_ref", {nr(q, 0), st(cq), st(cx), st(cy), st(cPr), st(cG)}, p, hw, hh);
            for (int s = 0; s < 2; ++s) {
                StripPush c = p;
                c.T = s, c.first = 0;
                pass("clean", "cl_win", {nr(cPr), st(cTmp)}, c, hw, hh);
                c.first = 1;
                pass("clean", "cl_win", {nr(cTmp), st(cT[s])}, c, hw, hh);
            }
        }
        seq().end();
    }
    void recordClean(StripPush c, int refRow, int k) {          // D112: frame in layer k of the batch joins the clean mosaic (cl.glsl)
        const int QW = c.W / 2, hw = (c.W + 2) / 4, hh = (c.sh + 2) / 4;
        c.oy = refRow, c.frame = k;
        for (int it = 0; it < 4; ++it) {                       // windows of 3 and 1.2 quad px, two steps each
            const Res from = it & 1 ? nr(cV[0]) : nr(cV[1], k), to = it & 1 ? st(cV[1], k) : st(cV[0]);   // the last step ends in layer k of cV[1]
            c.T = it / 2, c.first = it;
            pass("clean motion", "cl_grad", {li(qG), nr(cG), nr(cx), nr(cy), from, nr(blkT), st(cP[0])}, c, hw, hh);
            pass("clean motion", "cl_pqx", {nr(cP[0]), st(cP[1])}, c, hw, hh);
            pass("clean motion", "cl_step", {nr(cP[1]), nr(cT[c.T]), from, nr(blkT), to}, c, hw, hh);
        }
        pass("clean misfit", "cl_err", {li(qG), nr(cG), nr(cT[1]), nr(cV[1], k), nr(blkT), st(cErr[0])}, c, QW, c.sh / 2);
        pass("clean misfit", "cl_errx", {nr(cErr[0]), st(cErr[1], k)}, c, QW, c.sh / 2);
    }
    void recordCleanSum(const std::vector<StripPush>& ps, int n, int K) {   // frames n .. n + K - 1, prepared by recordClean in layers 0 .. K - 1
        StripPush c = ps[(size_t)n];
        c.T = K, c.first = n == 1;
        if (K > 1) { const StripPush& d = ps[(size_t)n + 1]; c.NX = d.ry, c.NY = d.rh, c.kDetail = d.gain; }
        pass("clean sum", "cl_sum", {li(q), nr(cq), nr(cErr[1]), nr(cV[1]), nr(blkT), st(cD), st(cE), st(cW)}, c, c.W / 2, c.sh / 2);
    }
    void recordNeff(const StripPush& p) {
        seq().begin();
        pass("clean sum", "cl_neff", {nr(cE), nr(cW), cN.get()}, p, p.W / 16, p.oh / 16);
        seq().end(), submit();
        std::vector<float> v((size_t)(p.W / 16) * (p.oh / 16));
        if (v.empty()) { neff = 1; return; }
        cN->download(v.data(), v.size() * 4);
        std::nth_element(v.begin(), v.begin() + (long)(v.size() / 2), v.end());
        neff = v[v.size() / 2];
    }
    void recordBatch(const std::vector<StripPush>& ps, int n, int K) {   // frames n .. n + K - 1
        const StripPush& p = ps[0];
        const int W = p.W, QW = W / 2, OW = W * p.S;
        const int batch = (n - 1) / std::min(this->batch(), F - 1), k0 = n;
        const bool mix = mixed(ps);
        {
            std::vector<float> inf(4 * kBatch);
            for (int k = 0; k < K; ++k, ++n) {
                const StripPush& c = ps[(size_t)n];
                inf[4 * (size_t)k] = fine ? (float)k : (float)(n - 1), inf[4 * (size_t)k + 1] = (float)(c.ry / 2), inf[4 * (size_t)k + 2] = (float)(c.rh / 2), inf[4 * (size_t)k + 3] = 1 / c.gain;
                std::vector<Res> fr{raw[(size_t)(cur * std::min(this->batch(), F - 1) + k)].get(), st(q, k), st(z)};
                if (clean()) fr.push_back(st(qG));
                pass("front", clean() ? "fm_front_g" : "fm_front", fr, c, QW, c.rh / 2);
                pass("omega", "fm_omega", {nr(z), st(om, k)}, law(c, mix), QW, c.rh / 2, false);
                if (!fine) pass("mean", "fm_mean", {li(q, k), st(mun)}, c, QW, c.rh / 2);
                else {                                         // D59: the moving frame's own local std, with its mean
                    StripPush ms = c;
                    ms.oh = k;
                    pass("mean", "fm_movmean", {nr(q), st(mun), st(sgn)}, ms, QW, c.rh / 2);
                    grey("fm_greyx", nr(q), gn, ms);
                }
                StripPush cr = c;
                if (fine) {                                    // D57-D59 on this strip; the merge then reads blocks, not tiles
                    StripPush f = c;
                    f.oy = p.ry, f.oh = k;
                    const int y0 = std::max(c.sy / 4 - 2, 0), y1 = std::min((c.sy + c.sh) / 4 + 2, p.H / 4 - 1);
                    if (sparse())
                        pass("fine motion", "fm_fine3", {nr(g1), li(gn), fl.get(), st(blkR)}, f, W / 4, y1 - (y0 & ~3) + 1);
                    else if (p.T == 16 && !std::getenv("MFSRV2_FINE_V1"))  // speed: shared-memory window costs, 2 x 2 tiles per group
                        pass("fine motion", "fm_fine2", {nr(g1), li(gn), fl.get(), blkRaw.get()}, f, W / 4, y1 - (y0 & ~3) + 1);
                    else
                        pass("fine motion", "fm_fine", {nr(g1), li(gn), fl.get(), blkRaw.get()}, f, W / 4, y1 - y0 + 1);
                    if (sparse()) pass("fine motion", "fm_fmed", {nr(blkR), st(blkT, k)}, f, W / 4, y1 - y0 + 1);
                    else pass("fine motion", "fm_fmed_buf", {blkRaw.get(), blk.get()}, f, W / 4, y1 - y0 + 1);
                    if (clean()) recordClean(c, p.ry, k);
                    StripPush e = f;
                    if (!sparse()) e.sy = p.oy, e.sh = p.oh;   // the sparse weight covers the map rows
                    if (sparse()) {
                        for (int y = 0; y < c.sh; y += kGreyBand) {
                            e.sy = c.sy + y, e.sh = std::min(kGreyBand, c.sh - y), e.first = y / 2;
                            pass("edge", "fm_edge2h", {nr(g1), li(gn), nr(blkT), st(eH4), st(eH1)}, e, (W / 2 + 31) / 32 * 8, (e.sh / 2 + 16) * 8);
                            pass("edge", "fm_edge2v", {nr(g1), nr(eH4), nr(eH1), nr(blkT), st(E, -1)}, e, W / 2, e.sh / 2);
                        }
                    } else if (std::getenv("MFSRV2_EDGE_V1"))
                        pass("edge", "fm_edgefull", {nr(g1), li(gn), blk.get(), st(E, -1)}, e, W, p.oh);
                    else {                                     // speed: separable (warped grey, row products + blur, column blur)
                        pass("edge", "fm_edgew", {li(gn), blk.get(), st(eW)}, e, W, p.oh + 10);
                        pass("edge", "fm_edgeh", {nr(g1), nr(eW), st(eH4), st(eH1)}, e, (W + 63) / 64 * 8, (p.oh + 8) * 8);
                        pass("edge", "fm_edgev", {nr(g1), nr(eH4), nr(eH1), blk.get(), st(E, -1)}, e, W, p.oh);
                    }
                    cr.T = 4, cr.NX = W / 4, cr.NY = p.H / 4, cr.frame = k;
                }
                if (sparse()) {
                    StripPush c2 = cr;
                    c2.oy = p.ry;                              // first row of the reference maps
                    pass("robust", "fm_robust2", {nr(mu1), nr(sg1), li(tabT), li(mun), li(sgn), nr(blkT), st(R, k)}, c2, QW, c.sh / 2);
                } else
                pass("robust", "fm_robust", {nr(m1), nr(terms), li(mun), fine ? blk.get() : fl.get(), st(R, k), nr(sep), nr(stab), li(fine ? sgn : mun)}, cr, (W + 3) / 4 * 4, c.sh);
            }
            if (clean()) recordCleanSum(ps, k0, K);
            info[(size_t)batch]->upload(inf.data(), inf.size() * 4);
            StripPush c = p;
            c.ry = K, c.first = k0 == 1;                       // here: number of layers
            if (fine) c.T = 4, c.NX = W / 4, c.NY = p.H / 4;
            for (int b = 0; b * rowsMax < p.oh; ++b) {
                c.oy = p.oy + b * rowsMax, c.oh = std::min(rowsMax, p.oy + p.oh - c.oy);
                const int OH = c.oh * p.S;
                if (sparse()) pass("erode", "fm_rfinal2", {nr(R), st(r), Rc[(size_t)b].get(), nr(E)}, c, QW, c.oh / 2);
                else pass("erode", (c.opening & 255) ? "fm_rfinal_open" : "fm_rfinal", {nr(R), st(r), Rc[(size_t)b].get(), nr(E), fine ? blk.get() : fl.get(), Ru.get()}, c, (W + 3) / 4, c.oh);
                bool longs = false;                                // D113: other exposures count by their noise in Rc too
                for (int k = 0; k < K; ++k) longs |= std::abs(inf[4 * (size_t)k + 3] - 1.0f) > 0.05f * inf[4 * (size_t)k + 3];
                const std::string dense = sparse() ? "" : "_buf";       // the block table as a texture or a buffer
                std::vector<Res> mr{nr(q), li(om), nr(r), sparse() ? nr(blkT) : Res(fine ? blk.get() : fl.get()), info[(size_t)batch].get(), A[(size_t)b].get()};
                if (longs && exposureWeight && !std::getenv("MFSRV2_NO_LONG_COUNT")) {
                    mr.push_back(Rc[(size_t)b].get());
                    if (netM) mr.push_back(Res{netM, Res::kLinear});
                    pass("merge", ((netM ? "fm_accum_long_net" : "fm_accum_long") + dense).c_str(), mr, c, (OW + 1) / 2, OH);
                } else {
                    if (netM) mr.push_back(Res{netM, Res::kLinear});
                    pass("merge", ((netM ? "fm_accum_net" : "fm_accum") + dense).c_str(), mr, c, (OW + 1) / 2, OH);
                }
            }
        }
        seq().end();
    }
    void recordFinal(const StripPush& p, int band, int lawCode, const StripPush* region = nullptr) {    // band: of the sums, -1 = no moving frame
        const int W = p.W, QW = W / 2, OW = W * p.S, OH = p.oh * p.S;
        Buffer *rc = band < 0 ? none.get() : Rc[(size_t)band].get(), *a = band < 0 ? none.get() : A[(size_t)band].get(), *ru = band < 0 ? none.get() : Ru.get();
        StripPush l = p;
        l.first = lawCode;
        pass("front", "fm_front", {rawF[cur].get(), st(fq), st(fz)}, p, QW, p.rh / 2);
        pass("omega", "fm_omega", {nr(fz), st(fom)}, l, QW, p.rh / 2);
        if (demosaic) {                                         // D60: green plane of the reference region
            pass("demosaic", "fm_green1", {nr(fq), st(rK)}, p, W, p.rh);
            pass("demosaic", "fm_green2", {nr(rK), st(rHV)}, p, W, p.rh);
            pass("demosaic", "fm_green3", {nr(rK), nr(rHV), st(rG)}, p, W, p.rh);
        }
        if (phase) {                                            // D87: phase-locked coverage notch
            pass("final", "fm_final", {nr(fq), li(fom), rc, a, V.get(), nr(demosaic ? rG : fq), DW[cur].get(), ru}, p, OW, OH);
            pass("final", "fm_phase", {V.get(), DW[cur].get(), rgb[cur].get()}, p, OW, OH);
        } else if (netM && band >= 0)
            pass("final", "fm_final_net", {nr(fq), li(fom), rc, a, rgb[cur].get(), nr(demosaic ? rG : fq), DW[cur].get(), ru, Res{netM, Res::kLinear}}, p, OW, OH);
        else
            pass("final", "fm_final", {nr(fq), li(fom), rc, a, rgb[cur].get(), nr(demosaic ? rG : fq), DW[cur].get(), ru}, p, OW, OH);
        if (region) {                                           // D112: the clean mosaic through the same single-frame reconstruction
            StripPush c = p, e = p;
            c.sy = region->sy, c.sh = region->sh;
            pass("clean image", "cl_front", {nr(cq), nr(cD), nr(cE), st(fq), st(fz)}, c, QW, p.rh / 2);
            for (float& x : l.black) x = 0.15f * 65535;
            l.white = 0.85f * 65535;
            pass("clean image", "fm_omega", {nr(fz), st(fom)}, l, QW, p.rh / 2);
            l.first = 1, l.S = 1, l.opening &= ~(262144 | 2097152);
            for (int i = 0; i < 3; ++i) l.a[i] /= (float)neff, l.b[i] /= (float)neff;
            pass("clean image", "fm_green1", {nr(fq), st(rK)}, l, W, p.rh);
            pass("clean image", "fm_green2", {nr(rK), st(rHV)}, l, W, p.rh);
            pass("clean image", "fm_green3", {nr(rK), nr(rHV), st(rG)}, l, W, p.rh);
            pass("clean image", "fm_final", {nr(fq), li(fom), rc, a, cRgb[cur].get(), nr(rG), DW[cur].get(), ru}, l, W, p.oh);
            e.sy = region->sy, e.sh = region->sh, e.frame = F - 1;
            pass("clean image", "cl_out", {nr(cE), cEv[cur].get()}, e, QW, p.oh / 2);
        }
        seq().end();
    }
};

}  // namespace mfsrv2
