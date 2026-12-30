// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "highlight_net.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace rawlens::highlight {
namespace {
constexpr float kLo = 0.93f, kHi = 0.985f, kEps = 1e-3f;      // what the network was trained to call clipped (tools/models/highlight/net.py)
constexpr float kFixLo = 0.97f, kFixHi = 0.987f;              // where pixels really change, shaders/raw/highlight_net.glsl has the same
constexpr float kNearClip = 0.98f;                            // the plain donors go right up to here
constexpr int kRise = 12;                                      // blocks from the edge of a fully clipped area to the full dome
constexpr int kDeep = 60;                                      // distances are measured up to here
constexpr float kLevelOff = 20.f;                              // blocks after which the growing light levels off
constexpr int kSeen = 17, kInputs = kSeen + 3, kGrid = 256;    // block statistics, then the plain rule: two colours and how much the neighbours disagree
constexpr int kLevels = 6, kWhite = kLevels + 1, kRule = kLevels + 2, kVotes = kLevels + 3, kOutputs = 2 * kVotes + 4;    // donor distances + whole image + white + plain rule, for two colours

double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Helper threads that stay alive between the steps: the steps are short, and starting threads for each cost more than the work itself.
class Crew {
    std::mutex one, m;
    std::condition_variable wake, done;
    std::vector<std::thread> crew;
    const std::function<void(int)>* job = nullptr;
    std::atomic<int> next{0};
    int count = 0, seats = 0, busy = 0;
    uint64_t turn = 0;
    void help() {
        std::unique_lock<std::mutex> l(m);
        for (uint64_t seen = 0;;) {
            wake.wait(l, [&] { return turn != seen; });
            seen = turn;
            if (seats <= 0) continue;
            --seats, ++busy;
            const auto* f = job;
            const int n = count;
            l.unlock();
            for (int i; (i = next.fetch_add(1)) < n;) (*f)(i);
            l.lock();
            if (--busy == 0) done.notify_one();
        }
    }
public:
    void run(int n, int threads, const std::function<void(int)>& f) {
        std::unique_lock<std::mutex> alone(one, std::try_to_lock);
        if (!alone) { for (int i = 0; i < n; ++i) f(i); return; }          // another photo has the crew
        {
            std::lock_guard<std::mutex> l(m);
            while (int(crew.size()) < threads - 1) crew.emplace_back([this] { help(); }), crew.back().detach();
            job = &f, count = n, seats = threads - 1, next = 0, ++turn;
        }
        wake.notify_all();
        for (int i; (i = next.fetch_add(1)) < n;) f(i);
        std::unique_lock<std::mutex> l(m);
        seats = 0;                                                          // late helpers go back to sleep
        done.wait(l, [&] { return busy == 0; });
    }
};
void parallel(int n, int threads, const std::function<void(int)>& f) {
    threads = std::clamp(threads, 1, std::max(1, n));
    if (threads == 1) { for (int i = 0; i < n; ++i) f(i); return; }
    static Crew* crew = new Crew;                                          // lives as long as the app: its threads never end
    crew->run(n, threads, f);
}

float soft(float v, float lo = kLo, float hi = kHi) {
    const float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}
float half(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) { const float f = std::ldexp(float(m), -24); return s ? -f : f; }
    const uint32_t b = s | ((e == 31 ? 255 : e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &b, 4); return f;
}

struct Map {                                                   // channels x h x w
    int c = 0, h = 0, w = 0;
    std::vector<float> v;
    Map() = default;
    Map(int c_, int h_, int w_) : c(c_), h(h_), w(w_) {
        const size_t n = size_t(c_) * h_ * w_;
        for (auto& s : spare) if (s.capacity() >= n && s.capacity() <= 4 * n) { v.swap(s); break; }
        v.assign(n, 0.f);
    }
    Map(const Map&) = default;
    Map(Map&&) = default;
    Map& operator=(const Map&) = default;
    Map& operator=(Map&& o) noexcept { c = o.c, h = o.h, w = o.w, v.swap(o.v); return *this; }
    ~Map() { if (v.capacity() > 4096 && keep) spare.push_back(std::move(v)); }
    // Fresh memory costs as much as a layer: while a [Reuse] lives, freed maps are handed out again.
    static thread_local std::vector<std::vector<float>> spare;
    static thread_local bool keep;
    float* row(int k, int y) { return &v[(size_t(k) * h + y) * w]; }
    const float* row(int k, int y) const { return &v[(size_t(k) * h + y) * w]; }
};
thread_local std::vector<std::vector<float>> Map::spare;
thread_local bool Map::keep = false;
struct Reuse { Reuse() { Map::keep = true; } ~Reuse() { Map::keep = false, Map::spare.clear(); } };
struct Weights { int in = 0, out = 0; const float *w = nullptr, *b = nullptr; };
}  // namespace

class Net {
public:
    std::vector<float> data;
    std::vector<int> ch;
    Weights stem, head;
    struct Sep { Weights depth, point; };                      // 3 x 3 per channel, then 1 x 1, ReLU
    std::vector<Sep> down, up;                                 // 3 per level down, 2 per level up
    std::vector<Weights> lift;                                 // 1 x 1 before each way up

    static void conv3(const Map& x, Map& y, const Weights& k, int threads) {
        y = Map(k.out, x.h, x.w);
        const std::vector<float> zero(size_t(x.w), 0.f);
        parallel(x.h, threads, [&](int r) {
            for (int o = 0; o < k.out; ++o) {
                float* d = y.row(o, r);
                std::fill(d, d + x.w, k.b[o]);
                for (int i = 0; i < k.in; ++i) addRows(d, x, i, r, zero.data(), k.w + (size_t(o) * k.in + i) * 9);
            }
        });
    }
    // Adds one 3 x 3 filter of channel c at row r; zeros outside. The three rows go in one pass, so the output is loaded and stored once.
    static void addRows(float* __restrict d, const Map& x, int c, int r, const float* zero, const float* q) {
        const float *u = r > 0 ? x.row(c, r - 1) : zero, *m = x.row(c, r), *l = r + 1 < x.h ? x.row(c, r + 1) : zero;
        const int w = x.w;
        const auto edge = [&](int p) {
            float v = q[1] * u[p] + q[4] * m[p] + q[7] * l[p];
            if (p > 0) v += q[0] * u[p - 1] + q[3] * m[p - 1] + q[6] * l[p - 1];
            if (p + 1 < w) v += q[2] * u[p + 1] + q[5] * m[p + 1] + q[8] * l[p + 1];
            d[p] += v;
        };
        edge(0);
        for (int p = 1; p + 1 < w; ++p)
            d[p] += q[0] * u[p - 1] + q[1] * u[p] + q[2] * u[p + 1] + q[3] * m[p - 1] + q[4] * m[p] + q[5] * m[p + 1] + q[6] * l[p - 1] + q[7] * l[p] + q[8] * l[p + 1];
        if (w > 1) edge(w - 1);
    }
    // 1 x 1 layer, eight inputs per pass for the same reason.
    static void point(const Map& x, Map& y, const Weights& k, bool relu, const Map* skip, int threads) {
        y = Map(k.out, x.h, x.w);
        parallel(x.h, threads, [&](int r) {
            for (int o = 0; o < k.out; ++o) {
                float* __restrict d = y.row(o, r);
                const float* a = k.w + size_t(o) * k.in;
                std::fill(d, d + x.w, k.b[o]);
                int i = 0;
                for (; i + 8 <= k.in; i += 8, a += 8) {
                    const float *s0 = x.row(i, r), *s1 = x.row(i + 1, r), *s2 = x.row(i + 2, r), *s3 = x.row(i + 3, r);
                    const float *s4 = x.row(i + 4, r), *s5 = x.row(i + 5, r), *s6 = x.row(i + 6, r), *s7 = x.row(i + 7, r);
                    for (int c = 0; c < x.w; ++c)
                        d[c] += a[0] * s0[c] + a[1] * s1[c] + a[2] * s2[c] + a[3] * s3[c] + a[4] * s4[c] + a[5] * s5[c] + a[6] * s6[c] + a[7] * s7[c];
                }
                for (; i < k.in; ++i, ++a) { const float* s = x.row(i, r); for (int c = 0; c < x.w; ++c) d[c] += *a * s[c]; }
                if (relu) for (int c = 0; c < x.w; ++c) d[c] = std::max(d[c], 0.f);
                if (skip) { const float* s = skip->row(o, r); for (int c = 0; c < x.w; ++c) d[c] += s[c]; }
            }
        });
    }
    static Map sep(const Map& x, const Sep& k, int stride, int threads) {
        Map a(x.c, (x.h + stride - 1) / stride, (x.w + stride - 1) / stride), y;
        const std::vector<float> zero(size_t(x.w), 0.f);
        parallel(x.c, threads, [&](int c) {
            std::vector<float> t(x.w);
            for (int r = 0; r < a.h; ++r) {
                const int m = r * stride;
                std::fill(t.begin(), t.end(), k.depth.b[c]);
                addRows(t.data(), x, c, m, zero.data(), k.depth.w + size_t(c) * 9);
                float* d = a.row(c, r);
                for (int i = 0; i < a.w; ++i) d[i] = t[i * stride];
            }
        });
        point(a, y, k.point, true, stride == 1 && k.point.in == k.point.out ? &x : nullptr, threads);
        return y;
    }
    static Map resize(const Map& x, int h, int w, int threads) {               // bilinear, pixel centres
        Map y(x.c, h, w);
        const float sy = float(x.h) / h, sx = float(x.w) / w;
        parallel(x.c, threads, [&](int c) {
            for (int r = 0; r < h; ++r) {
                const float fy = std::clamp((r + .5f) * sy - .5f, 0.f, float(x.h - 1));
                const int y0 = int(fy), y1 = std::min(y0 + 1, x.h - 1);
                const float *a = x.row(c, y0), *b = x.row(c, y1), ty = fy - y0;
                float* d = y.row(c, r);
                for (int i = 0; i < w; ++i) {
                    const float fx = std::clamp((i + .5f) * sx - .5f, 0.f, float(x.w - 1));
                    const int x0 = int(fx), x1 = std::min(x0 + 1, x.w - 1);
                    const float tx = fx - x0;
                    d[i] = (a[x0] * (1 - tx) + a[x1] * tx) * (1 - ty) + (b[x0] * (1 - tx) + b[x1] * tx) * ty;
                }
            }
        });
        return y;
    }
    Map run(const Map& in, int threads) const {
        Map x, t;
        conv3(in, x, stem, threads);
        for (float& v : x.v) v = std::max(v, 0.f);
        std::vector<Map> skip;
        const int L = int(ch.size()) - 1;
        for (int l = 0; l < L; ++l) {
            Map y = sep(x, down[l * 3], 2, threads);
            skip.push_back(std::move(x));
            x = sep(y, down[l * 3 + 1], 1, threads);
            x = sep(x, down[l * 3 + 2], 1, threads);
        }
        for (int l = 0; l < L; ++l) {
            const Map& k = skip[L - 1 - l];
            point(x, t, lift[l], false, nullptr, threads);
            x = resize(t, k.h, k.w, threads);
            for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += k.v[i];
            x = sep(x, up[l * 2], 1, threads);
            x = sep(x, up[l * 2 + 1], 1, threads);
        }
        conv3(x, t, head, threads);
        return t;
    }
};

std::shared_ptr<const Net> load(const uint8_t* p, size_t bytes) {              // "HLN2", levels, channels..., half floats
    int32_t n = 0;
    if (!p || bytes < 8 || std::memcmp(p, "HLN2", 4) != 0) return nullptr;
    std::memcpy(&n, p + 4, 4);
    if (n < 2 || n > 8 || bytes < 8 + size_t(n) * 4) return nullptr;
    auto net = std::make_shared<Net>();
    net->ch.resize(n);
    for (int i = 0; i < n; ++i) {
        int32_t c; std::memcpy(&c, p + 8 + i * 4, 4);
        if (c < 1 || c > 512) return nullptr;
        net->ch[i] = c;
    }
    const auto& ch = net->ch;
    size_t need = 0;
    auto each = [&](const std::function<void(Weights&, int, int, int)>& f) {   // order of export.py
        auto go = [&](Weights& d, int in, int out, int k) { d.in = in, d.out = out; f(d, in, out, k); };
        auto s = [&](Net::Sep& q, int i, int o) { go(q.depth, 1, i, 9); go(q.point, i, o, 1); };
        net->down.resize((n - 1) * 3), net->up.resize((n - 1) * 2), net->lift.resize(n - 1);
        go(net->stem, kInputs, ch[0], 9);
        for (int l = 0; l + 1 < n; ++l) { s(net->down[l * 3], ch[l], ch[l + 1]); s(net->down[l * 3 + 1], ch[l + 1], ch[l + 1]); s(net->down[l * 3 + 2], ch[l + 1], ch[l + 1]); }
        for (int l = 0; l + 1 < n; ++l) { const int i = ch[n - 1 - l], o = ch[n - 2 - l]; go(net->lift[l], i, o, 1); s(net->up[l * 2], o, o); s(net->up[l * 2 + 1], o, o); }
        go(net->head, ch[0], kOutputs, 9);
    };
    each([&](Weights&, int in, int out, int k) { need += size_t(in) * out * k + out; });
    const uint8_t* q = p + 8 + size_t(n) * 4;
    if (bytes != 8 + size_t(n) * 4 + need * 2) return nullptr;
    net->data.resize(need);
    for (size_t i = 0; i < need; ++i) { uint16_t h; std::memcpy(&h, q + i * 2, 2); net->data[i] = half(h); if (!std::isfinite(net->data[i])) return nullptr; }
    size_t at = 0;
    each([&](Weights& w, int in, int out, int k) { w.w = &net->data[at]; at += size_t(in) * out * k; w.b = &net->data[at]; at += out; });
    return net;
}

namespace {
// Natural logarithm to about 1e-6, in a form the compiler turns into vector code. x > 0.
inline float ln(float x) {
    int32_t i; std::memcpy(&i, &x, 4);
    const int32_t e = (i - 0x3f3504f3) >> 23;                  // x = 2^e * (1 + f), 1 + f between sqrt(1/2) and sqrt(2)
    i -= e * (1 << 23);
    float m; std::memcpy(&m, &i, 4);
    const float f = m - 1.f, z = f * f;
    float p = 7.0376836292e-2f;
    for (float k : {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f}) p = p * f + k;
    return f + (f * z * p - .5f * z) + .693147181f * float(e);
}
struct Pixel { float v[3], lost[3]; bool out[3]; };          // value (1 = clip), how far each channel is clipped, 0..1, and no plain donor
// Block statistics (net.py feats). get(x, y): the three channels, 1 = clip; every [step]-th pixel is enough for them.
template <class Get>
bool statistics(Map& f, Map& donors, Map& plain, const Get& get, int W, int H, int b, int step, const float lwb[3], int threads) {
    const int bw = (W + b - 1) / b, bh = (H + b - 1) / b;
    f = Map(kInputs, bh, bw), donors = Map(5, bh, bw), plain = Map(6, bh, bw);
    std::atomic<bool> any{false};
    parallel(bh, threads, [&](int by) {
        const int y0 = by * b, y1 = std::min(H, y0 + b);
        std::vector<float> top, gone, ls;
        const int tw = (W + step - 1) / step, th = (y1 - y0 + step - 1) / step;
        std::vector<Pixel> px(size_t(tw) * (th + 2));
        top.resize(px.size()), gone.resize(px.size()), ls.resize(px.size() * 3);
        for (int r = -1; r <= th; ++r) {
            const int y = std::clamp(y0 + r * step, 0, ((H - 1) / step) * step);
            for (int i = 0; i < tw; ++i) {
                Pixel p = get(i * step, y);
                px[size_t(r + 1) * tw + i] = p;
                top[size_t(r + 1) * tw + i] = std::max({p.v[0], p.v[1], p.v[2]});
                gone[size_t(r + 1) * tw + i] = std::max({p.lost[0], p.lost[1], p.lost[2]});
            }
            const float* v = px[size_t(r + 1) * tw].v;
            float* to = &ls[size_t(r + 1) * tw * 3];
            constexpr int stride = sizeof(Pixel) / sizeof(float);
            for (int c = 0; c < 3; ++c) for (int i = 0; i < tw; ++i) to[c * tw + i] = ln(std::max(v[i * stride + c], kEps)) + lwb[c];
        }
        bool hit = false;
        for (int bx = 0; bx < bw; ++bx) {
            const int i0 = bx * b / step, i1 = std::min(tw, (bx * b + b) / step);
            double q = 0, d4[5] = {}, p6[6] = {}, dn[3] = {}, hot = 0, hq = 0, cl[3] = {}, al[3] = {}, mean[3] = {}, peak = 0;
            int n = 0;
            float near = 0;                                    // nothing clipped here or next to it: the neighbours need no look
            for (int r = 0; r <= th + 1; ++r) for (int i = std::max(i0 - 1, 0); i < std::min(i1 + 1, tw); ++i) near = std::max(near, gone[size_t(r) * tw + i]);
            for (int r = 1; r <= th; ++r)
                for (int i = i0; i < i1; ++i) {
                    const Pixel& p = px[size_t(r) * tw + i];
                    const float t = top[size_t(r) * tw + i];
                    float l[3];
                    for (int c = 0; c < 3; ++c) l[c] = ls[(size_t(r) * 3 + c) * tw + i], mean[c] += l[c], al[c] += p.lost[c];
                    peak = std::max(peak, double(t));
                    float round = gone[size_t(r) * tw + i], redBlue = 0;
                    bool rough = false, roughRb = false;
                    if (near > 0) for (int j = -1; j <= 1; ++j) for (int k = std::max(i - 1, 0); k <= std::min(i + 1, tw - 1); ++k) {
                        const size_t e = size_t(r + j) * tw + k;
                        round = std::max(round, gone[e]), redBlue = std::max({redBlue, px[e].lost[0], px[e].lost[2]});
                        roughRb |= px[e].out[0] || px[e].out[2], rough |= roughRb || px[e].out[1];
                    }
                    const float w = (round > 0 ? 0.f : t * t) + 1e-6f, h = gone[size_t(r) * tw + i] > 0 ? 1.f : 0.f;
                    q += w, dn[0] += w * (l[0] - l[1]), dn[1] += w * (l[2] - l[1]), dn[2] += w * (l[0] + l[1] + l[2]) / 3;
                    const float g = std::clamp((t - .35f) / .4f, 0.f, 1.f), br = g * g + 1e-7f;
                    const float e = std::clamp((t - .35f) / .6f, 0.f, 1.f), e2 = e * e, e4 = e2 * e2, bright = e4 * e4 + 1e-7f;    // the plain rule: sky, not the rocks below it
                    if (round <= 0) d4[0] += br, d4[1] += br * (l[1] - .5f * (l[0] + l[2]));       // green against red + blue
                    if (redBlue <= 0) d4[2] += br, d4[3] += br * (l[0] - l[2]);                    // red against blue, green may be lost
                    const float green = l[1] - .5f * (l[0] + l[2]), warm = l[0] - l[2];
                    if (!rough) p6[0] += bright, p6[1] += bright * green, p6[4] += bright * (green * green + .25f * warm * warm), p6[5] += bright * warm;
                    if (!roughRb) p6[2] += bright, p6[3] += bright * warm;
                    d4[4] += soft(std::min({p.v[0], p.v[1], p.v[2]}), kFixLo, kFixHi);             // nothing left, as the pixel rule sees it
                    hot += h, hq += h + 1e-6f;
                    for (int c = 0; c < 3; ++c) cl[c] += (h + 1e-6f) * l[c];
                    ++n;
                }
            const double v[kSeen] = {dn[0] / q, dn[1] / q, dn[2] / q * .5, std::sqrt(q / n), hot / n, cl[0] / hq * .5, cl[1] / hq * .5, cl[2] / hq * .5,
                                       al[0] / n, al[1] / n, al[2] / n, mean[0] / n * .5, mean[1] / n * .5, mean[2] / n * .5, peak, lwb[0], lwb[2]};
            for (int k = 0; k < kSeen; ++k) f.row(k, by)[bx] = float(v[k]);
            for (int k = 0; k < 5; ++k) donors.row(k, by)[bx] = float(d4[k] / n);
            for (int k = 0; k < 6; ++k) plain.row(k, by)[bx] = float(p6[k] / n);
            hit |= hot > 0;
        }
        if (hit) any = true;
    });
    return any;
}

Map blur(const Map& x, float sigma, int threads) {             // Gaussian, edges repeated
    const int r = std::min(std::max(1, int(std::ceil(2.5f * sigma))), std::min(x.h, x.w) - 1);
    std::vector<float> k(2 * r + 1);
    float sum = 0;
    for (int i = -r; i <= r; ++i) sum += k[i + r] = std::exp(-.5f * (i / sigma) * (i / sigma));
    for (float& v : k) v /= sum;
    Map a(x.c, x.h, x.w), y(x.c, x.h, x.w);
    parallel(x.c * x.h, threads, [&](int j) {
        std::vector<float> t(x.w + 2 * r);
        const float* s = x.row(j / x.h, j % x.h);
        float* d = a.row(j / x.h, j % x.h);
        std::fill(t.begin(), t.begin() + r, s[0]), std::copy(s, s + x.w, t.begin() + r), std::fill(t.end() - r, t.end(), s[x.w - 1]);
        for (int i = 0; i <= 2 * r; ++i) for (int c = 0; c < x.w; ++c) d[c] += k[i] * t[c + i];
    });
    parallel(x.c * x.h, threads, [&](int j) {
        float* d = y.row(j / x.h, j % x.h);
        for (int i = -r; i <= r; ++i) {
            const float* s = a.row(j / x.h, std::clamp(j % x.h + i, 0, x.h - 1));
            for (int c = 0; c < x.w; ++c) d[c] += k[i + r] * s[c];
        }
    });
    return y;
}
// The plain rule (net.py plain): mean colour of the bright neighbours, from wide to narrow, each window counts as far as it has donors.
// Three maps: green against red + blue, red against blue, and how much the neighbours disagree about both.
Map neighbours(const Map& s, int threads) {
    constexpr int kPairs[4][2] = {{1, 0}, {3, 2}, {4, 0}, {5, 0}};              // sum and its weight
    Map r(4, s.h, s.w), out(3, s.h, s.w);
    const int n = s.h * s.w;
    for (int k = 0; k < 4; ++k) {
        double q = 0, v = 0;
        for (int i = 0; i < n; ++i) v += s.row(kPairs[k][0], 0)[i], q += s.row(kPairs[k][1], 0)[i];
        std::fill(r.row(k, 0), r.row(k, 0) + n, float((v / n) / (q / n + 1e-3)));
    }
    if (std::min(s.h, s.w) > 1) for (float sigma : {48.f, 24.f, 8.f, 3.f}) {
        const Map b = blur(s, std::min(sigma, std::min(s.h, s.w) / 3.f), threads);
        for (int k = 0; k < 4; ++k) {
            const float *v = b.row(kPairs[k][0], 0), *w = b.row(kPairs[k][1], 0);
            float* d = r.row(k, 0);
            for (int i = 0; i < n; ++i) { const float t = w[i] / (w[i] + .02f); d[i] = t * v[i] / (w[i] + 1e-8f) + (1 - t) * d[i]; }
        }
    }
    for (int i = 0; i < n; ++i) {
        const float gm = r.row(0, 0)[i], wc = r.row(3, 0)[i];
        out.row(0, 0)[i] = gm, out.row(1, 0)[i] = r.row(1, 0)[i];
        out.row(2, 0)[i] = std::sqrt(std::max(r.row(2, 0)[i] - gm * gm - .25f * wc * wc, 0.f) + 1e-6f);
    }
    return out;
}
// A coarse level of the donors, smoothed (1 2 1, twice): enlarged as it is, a vote would end at a block edge and paint a patch.
Map soften(const Map& x) {
    Map a = x, b(x.c, x.h, x.w);
    for (int pass = 0; pass < 2; ++pass) {
        for (int k = 0; k < x.c; ++k) for (int y = 0; y < x.h; ++y) {
            const float* s = a.row(k, y);
            float* d = b.row(k, y);
            for (int i = 0; i < x.w; ++i) d[i] = (s[std::max(i - 1, 0)] + 2 * s[i] + s[std::min(i + 1, x.w - 1)]) * .25f;
        }
        for (int k = 0; k < x.c; ++k) for (int y = 0; y < x.h; ++y) {
            const float *u = b.row(k, std::max(y - 1, 0)), *m = b.row(k, y), *l = b.row(k, std::min(y + 1, x.h - 1));
            float* d = a.row(k, y);
            for (int i = 0; i < x.w; ++i) d[i] = (u[i] + 2 * m[i] + l[i]) * .25f;
        }
    }
    return a;
}

// Shrinks an area of blocks by one, again and again (square and cross in turn: eight-sided steps), and hands over what is left each time.
void shrink(Map& e, int steps, int threads, const std::function<void(int, const float*)>& each) {
    const int h = e.h, w = e.w;
    Map t(1, h, w), u(1, h, w);
    for (int k = 0; k < steps && *std::max_element(e.v.begin(), e.v.end()) > 0; ++k) {
        const bool cross = k & 1;
        parallel(h, threads, [&](int y) {
            const float *a = e.row(0, std::max(y - 1, 0)), *b = e.row(0, y), *c = e.row(0, std::min(y + 1, h - 1));
            float* d = t.row(0, y);
            for (int x = 0; x < w; ++x) d[x] = std::min(b[x], std::min(a[x], c[x]));
        });
        parallel(h, threads, [&](int y) {
            const float *a = cross ? e.row(0, y) : t.row(0, y), *v = t.row(0, y);
            float* d = u.row(0, y);
            for (int x = 1; x + 1 < w; ++x) d[x] = std::min(std::min(v[x], a[x]), std::min(a[x - 1], a[x + 1]));
            d[0] = std::min(v[0], a[std::min(1, w - 1)]), d[w - 1] = std::min(v[w - 1], a[std::max(w - 2, 0)]);
        });
        std::swap(e.v, u.v);
        each(k, e.v.data());
    }
}
// How far a block lies inside a fully clipped area. 0: the area itself. 1: how far the dome may rise, 0 in and beside every block where some
// channel survived, 1 from kRise blocks inwards; the survivors get no dome, so without this slope a noisy sky at the clipping point breaks
// up into dots of two brightnesses. 2: distance from the edge in blocks.
Map inside(const float* gone, int h, int w, int threads) {
    Map e(1, h, w), r(3, h, w);
    const int n = h * w;
    for (int i = 0; i < n; ++i) e.v[i] = std::clamp((gone[i] - .95f) / .05f, 0.f, 1.f);
    std::copy(e.v.begin(), e.v.end(), r.row(0, 0));
    shrink(e, kDeep, threads, [&](int k, const float* d) {
        float *up = r.row(1, 0), *deep = r.row(2, 0);
        if (k >= 1 && k <= kRise) for (int i = 0; i < n; ++i) up[i] += d[i] * (1.f / kRise);
        for (int i = 0; i < n; ++i) deep[i] += d[i];
    });
    return r;
}
// The light goes on growing inside a fully clipped area as it did in the clipped sky just outside it, then levels off. If it stopped at the
// edge, the eye would see a ring there. x: the network's inputs (clipped share and mean log value of each channel), c: colour, in: inside().
Map climb(const Map& x, const Map& c, const Map& in, int threads) {
    const int h = x.h, w = x.w, n = h * w;
    Map r(1, h, w);
    if (std::min(h, w) < 2 || *std::max_element(in.v.begin(), in.v.begin() + n) <= 0) return r;
    constexpr int kRing = 10;
    Map away(1, h, w), out(1, h, w), q(5, h, w);
    for (int i = 0; i < n; ++i) away.v[i] = 1.f - in.v[i];
    shrink(away, kRing, threads, [&](int, const float* d) { for (int i = 0; i < n; ++i) out.v[i] += d[i]; });
    const float *rg = c.row(0, 0), *bg = c.row(1, 0);
    std::vector<float> use(n);
    for (int i = 0; i < n; ++i) {                              // level of the ring's blocks, from the channels that survived there
        const float D[3] = {rg[i], 0.f, bg[i]};
        float sum = 0, level = 0, best = 0, lost = 0;
        for (int k = 0; k < 3; ++k) {
            const float a = x.row(8 + k, 0)[i], s2 = (1 - a) * (1 - a), s4 = s2 * s2, s = s4 * s4 + 1e-6f;
            sum += s, level += s * (x.row(11 + k, 0)[i] * 2 - D[k]), best = std::max(best, s), lost = std::max(lost, a);
        }
        level /= sum;
        const float t = best > .5f && lost > .5f && out.v[i] < kRing ? 1.f - in.v[i] : 0.f, d = out.v[i];
        use[i] = t, q.row(0, 0)[i] = t, q.row(1, 0)[i] = t * level, q.row(2, 0)[i] = t * d, q.row(3, 0)[i] = t * level * d, q.row(4, 0)[i] = t * d * d;
    }
    q = blur(q, 6.f, threads);
    Map p(2, h, w);
    for (int i = 0; i < n; ++i) {                              // slope of the level over the distance, a straight line through the ring nearby
        const float m = q.row(0, 0)[i] + 1e-6f, a = q.row(1, 0)[i] / m, d = q.row(2, 0)[i] / m;
        const float k = -(q.row(3, 0)[i] / m - a * d) / (q.row(4, 0)[i] / m - d * d + 1.f);
        p.row(0, 0)[i] = q.row(0, 0)[i] * use[i], p.row(1, 0)[i] = p.row(0, 0)[i] * std::clamp(k, 0.f, .04f);
    }
    for (float sigma : {24.f, 8.f}) {
        const Map b = blur(p, std::min(sigma, std::min(h, w) / 3.f), threads);
        for (int i = 0; i < n; ++i) { const float m = b.row(0, 0)[i], t = m / (m + .002f); r.v[i] = t * b.row(1, 0)[i] / (m + 1e-8f) + (1 - t) * r.v[i]; }
    }
    for (int i = 0; i < n; ++i) r.v[i] *= kLevelOff * (1.f - std::exp(-in.row(2, 0)[i] / kLevelOff));
    r = blur(r, 1.f, threads);
    for (int i = 0; i < n; ++i) r.v[i] *= in.v[i];
    return r;
}
// Where nothing was measured the answer may waver from block to block, which shows as spots of another colour (net.py calm). Colours spread
// between blocks whose clipped pixels hold the same values, never between things the sensor tells apart. Four rounds, reaching 1, 2, 4 and 8
// blocks far. x: the network's inputs, r: the answer, whose two colours change.
void calm(const Map& x, Map& r, int threads) {
    constexpr float kTap[5] = {1, 4, 6, 4, 1}, kValue = 2 / .12f, kShare = 1 / .1f;      // how alike: clipped values (stored halved), clipped share
    const int h = r.h, w = r.w;
    std::vector<float> key(size_t(h) * w * 8);                 // six values, how much is clipped, spare
    for (int y = 0; y < h; ++y) for (int i = 0; i < w; ++i) {
        float* k = &key[(size_t(y) * w + i) * 8];
        for (int c = 0; c < 3; ++c) k[c] = x.row(5 + c, y)[i] * kValue, k[3 + c] = x.row(8 + c, y)[i] * kShare;
        k[6] = x.row(4, y)[i] + 1e-4f;
    }
    Map a(2, h, w), b(2, h, w);
    std::copy(r.v.begin(), r.v.begin() + ptrdiff_t(a.v.size()), a.v.begin());
    for (int d = 1; d <= 8 && std::min(h, w) > 2 * d; d *= 2) {
        parallel(h, threads, [&](int y) {
            for (int i = 0; i < w; ++i) {
                const float* me = &key[(size_t(y) * w + i) * 8];
                float hot = 0;                                 // nothing clipped here or next to it: no pixel reads this block
                for (int j = std::max(y - 1, 0); j <= std::min(y + 1, h - 1); ++j) for (int k = std::max(i - 1, 0); k <= std::min(i + 1, w - 1); ++k) hot = std::max(hot, x.row(4, j)[k]);
                if (hot <= 0) { b.row(0, y)[i] = a.row(0, y)[i], b.row(1, y)[i] = a.row(1, y)[i]; continue; }
                float sum = 0, s0 = 0, s1 = 0;
                for (int j = -2; j <= 2; ++j) {
                    const int yy = std::clamp(y + j * d, 0, h - 1);
                    const float *c0 = a.row(0, yy), *c1 = a.row(1, yy);
                    for (int k = -2; k <= 2; ++k) {
                        const int xx = std::clamp(i + k * d, 0, w - 1);
                        const float* you = &key[(size_t(yy) * w + xx) * 8];
                        float far = 0;
                        for (int c = 0; c < 6; ++c) { const float t = you[c] - me[c]; far += t * t; }
                        if (far > 40) continue;                // weight below 2e-9
                        const float g = kTap[j + 2] * kTap[k + 2] * std::exp(-.5f * far) * you[6];
                        sum += g, s0 += g * c0[xx], s1 += g * c1[xx];
                    }
                }
                b.row(0, y)[i] = s0 / sum, b.row(1, y)[i] = s1 / sum;
            }
        });
        std::swap(a.v, b.v);
    }
    std::copy(a.v.begin(), a.v.end(), r.v.begin());
}
// The network and what it votes on: the donors at every distance, white and the plain rule -> colour of the clipped pixels (net.py colour):
// log R - G, log B - G, slope, dome.
Map answer(const Net& net, Map& f, const Map& donors, const Map& plain, int threads) {
    const Map near = neighbours(plain, threads);
    std::copy(near.v.begin(), near.v.end(), f.row(kSeen, 0));
    const Map o = net.run(f, threads);
    const int h = o.h, w = o.w;
    const Map in = inside(donors.row(4, 0), h, w, threads);
    std::vector<Map> level;
    Map p(4, h, w);
    std::copy(donors.v.begin(), donors.v.begin() + ptrdiff_t(p.v.size()), p.v.begin());
    float all[4] = {};
    for (int k = 0; k < 4; ++k) { double s = 0; for (int i = 0; i < h * w; ++i) s += donors.row(k, 0)[i]; all[k] = float(s / (h * w)); }
    for (int j = 0; j < kLevels; ++j) {
        level.push_back(j ? Net::resize(soften(p), h, w, threads) : p);
        Map q(4, (p.h + 1) / 2, (p.w + 1) / 2);
        for (int k = 0; k < 4; ++k) for (int y = 0; y < q.h; ++y) for (int x = 0; x < q.w; ++x) {
            float s = 0; int n = 0;
            for (int a = 2 * y; a < std::min(2 * y + 2, p.h); ++a) for (int b = 2 * x; b < std::min(2 * x + 2, p.w); ++b) s += p.row(k, a)[b], ++n;
            q.row(k, y)[x] = s / n;
        }
        p = std::move(q);
    }
    Map r(4, h, w);
    parallel(h, threads, [&](int y) {
        for (int x = 0; x < w; ++x) {
            float c[2];
            for (int k = 0; k < 2; ++k) {
                float num = 0, den = 0;
                for (int j = 0; j <= kLevels; ++j) {
                    const float q = j < kLevels ? level[j].row(2 * k, y)[x] : all[2 * k], v = j < kLevels ? level[j].row(2 * k + 1, y)[x] : all[2 * k + 1];
                    const float a = std::exp(std::clamp(o.row(k * kVotes + j, y)[x], -8.f, 8.f)) * q / (q + 3e-3f);
                    num += a * v / (q + 1e-8f), den += a;
                }
                const float rule = std::exp(std::clamp(o.row(k * kVotes + kRule, y)[x], -8.f, 8.f));
                c[k] = (num + rule * near.row(k, y)[x]) / (den + rule + .1f * std::exp(std::clamp(o.row(k * kVotes + kWhite, y)[x], -8.f, 8.f)));
            }
            const float gm = c[0] + .3f * std::tanh(o.row(2 * kVotes, y)[x]), wc = c[1] + .5f * std::tanh(o.row(2 * kVotes + 1, y)[x]);
            r.row(0, y)[x] = .5f * wc - gm, r.row(1, y)[x] = -.5f * wc - gm;
            r.row(2, y)[x] = o.row(2 * kVotes + 2, y)[x];
            r.row(3, y)[x] = .5f * in.row(1, y)[x] * std::log1p(std::exp(o.row(2 * kVotes + 3, y)[x] - 3.f));
        }
    });
    calm(f, r, threads);
    const Map more = climb(f, r, in, threads);
    for (int i = 0; i < h * w; ++i) r.row(3, 0)[i] += more.v[i];
    return r;
}

struct Field {                                                 // the network's answer at a pixel, bilinear between block centres
    const Map& m; int b;
    void at(float x, float y, float o[4]) const {
        const float fx = std::clamp((x + .5f) / b - .5f, 0.f, float(m.w - 1)), fy = std::clamp((y + .5f) / b - .5f, 0.f, float(m.h - 1));
        const int x0 = int(fx), y0 = int(fy), x1 = std::min(x0 + 1, m.w - 1), y1 = std::min(y0 + 1, m.h - 1);
        const float tx = fx - x0, ty = fy - y0;
        for (int k = 0; k < 4; ++k) {
            const float *a = m.row(k, y0), *c = m.row(k, y1);
            o[k] = (a[x0] * (1 - tx) + a[x1] * tx) * (1 - ty) + (c[x0] * (1 - tx) + c[x1] * tx) * ty;
        }
    }
};
// White-balanced log value that channel c should have (net.py apply). l: log values, s: 1 = this channel survived.
float estimate(int c, const float l[3], const float s[3], const float lwb[3], const float f[4]) {
    const float D[3] = {f[0], 0.f, f[1]};
    const int a = c == 0 ? 1 : 0, b = c == 2 ? 1 : 2;
    float z = (s[a] * (l[a] - D[a]) + s[b] * (l[b] - D[b])) / (s[a] + s[b] + 1e-4f);
    if (c == 1) z += f[2] * s[0] * s[2] * ((l[0] - D[0]) - (l[2] - D[2]));
    const float core = std::max({lwb[0] - D[0], lwb[1] - D[1], lwb[2] - D[2]}) + f[3];
    const float t = 1.f - (1.f - s[a]) * (1.f - s[b]);
    return D[c] + t * z + (1.f - t) * core;
}
float whiteLevel(std::vector<std::vector<float>>& rows, size_t samples) {      // 99.99th percentile, as LK-R reports it
    std::vector<float> all;
    for (auto& r : rows) all.insert(all.end(), r.begin(), r.end());
    const size_t k = std::max<size_t>(16, samples / 10000);
    if (all.size() < k) return 1.f;
    std::nth_element(all.begin(), all.begin() + (k - 1), all.end(), std::greater<float>());
    return std::max(1.f, all[k - 1]);
}
}  // namespace

Result recoverRgb(const Net& net, float* rgb, int W, int H, const float wb[3], float clip, int threads) {
    const Reuse reuse;
    Result r;
    const float inv = 1.f / clip, lwb[3] = {std::log(wb[0]), std::log(wb[1]), std::log(wb[2])};
    const int b = std::max(1, (std::max(W, H) + kGrid - 1) / kGrid), step = std::max(1, b / 8);
    const int block = (b + step - 1) / step * step;
    double t = now();
    Map f, donors, plain;
    const bool any = statistics(f, donors, plain, [&](int x, int y) {
        const float* p = rgb + (size_t(y) * W + x) * 3;
        Pixel q;
        for (int c = 0; c < 3; ++c) q.v[c] = std::min(p[c] * inv, 1.f), q.lost[c] = soft(q.v[c]), q.out[c] = q.v[c] > kNearClip;
        return q;
    }, W, H, block, step, lwb, threads);
    r.msStats = float(now() - t);
    if (!any) return r;
    t = now();
    const Map o = answer(net, f, donors, plain, threads);
    r.msNet = float(now() - t), t = now();
    const Field field{o, block};
    std::vector<std::vector<float>> over(H);
    parallel(H, threads, [&](int y) {
        float* p = rgb + size_t(y) * W * 3;
        for (int x = 0; x < W; ++x, p += 3) {
            if (std::max({p[0], p[1], p[2]}) > kFixLo * clip) {
                float l[3], s[3], q[4];
                for (int c = 0; c < 3; ++c) { const float v = std::min(p[c] * inv, 1.f); s[c] = 1.f - soft(v, kFixLo, kFixHi), l[c] = std::log(std::max(v, kEps)) + lwb[c]; }
                field.at(float(x), float(y), q);
                for (int c = 0; c < 3; ++c) {
                    if (s[c] >= 1.f) continue;
                    const float d = (1.f - s[c]) * (estimate(c, l, s, lwb, q) - l[c]);
                    if (d > 0) p[c] = std::max(p[c], std::exp(l[c] + d - lwb[c]) * clip);
                }
            }
            for (int c = 0; c < 3; ++c) if (p[c] > 1.f) over[y].push_back(p[c]);
        }
    });
    r.white = whiteLevel(over, size_t(W) * H * 3);
    r.msApply = float(now() - t);
    r.changed = true;
    return r;
}

Result recoverBayer(const Net& net, float* cfa, int W, int H, const int cell[4], const float wb[3], float clip, const uint64_t* mask, int threads) {
    const Reuse reuse;
    Result r;
    const float inv = 1.f / clip, lwb[3] = {std::log(wb[0]), std::log(wb[1]), std::log(wb[2])};
    auto bit = [&](int x, int y) { const size_t i = size_t(y) * W + x; return (mask[i >> 6] >> (i & 63)) & 1; };
    // Sensor value, 1 = clip. With a mask the merge knows better than the level what was lost.
    auto value = [&](int x, int y) {
        const float v = cfa[size_t(y) * W + x] * inv;
        return mask ? v : std::min(v, 1.f);                    // an HDR merge has true values above the clip
    };
    auto lost = [&](int x, int y, float v, float lo, float hi) { return mask ? float(bit(x, y)) : soft(v, lo, hi); };
    const int cw = W / 2, chh = H / 2, b = std::max(1, (std::max(cw, chh) + kGrid - 1) / kGrid), step = std::max(1, b / 8), block = (b + step - 1) / step * step;
    double t = now();
    Map f, donors, plain;
    const bool any = statistics(f, donors, plain, [&](int x, int y) {
        float n[3] = {};
        Pixel q{};
        for (int i = 0; i < 4; ++i) {
            const int c = cell[i], xx = 2 * x + (i & 1), yy = 2 * y + (i >> 1);
            const float v = value(xx, yy);
            q.v[c] += v, q.lost[c] = std::max(q.lost[c], lost(xx, yy, v, kLo, kHi)), n[c] += 1;
            q.out[c] |= mask ? bit(xx, yy) != 0 : v > kNearClip;
        }
        for (int c = 0; c < 3; ++c) q.v[c] /= std::max(n[c], 1.f);
        return q;
    }, cw, chh, block, step, lwb, threads);
    r.msStats = float(now() - t);
    if (!any) return r;
    t = now();
    const Map o = answer(net, f, donors, plain, threads);
    r.msNet = float(now() - t), t = now();
    const Field field{o, block * 2};
    std::vector<float> out(size_t(W) * H);
    std::vector<std::vector<float>> over(H);
    parallel(H, threads, [&](int y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(y) * W + x;
            float v = out[i] = cfa[i];
            const float own = value(x, y), m = lost(x, y, own, kFixLo, kFixHi);
            if (m > 0) {
                float sum[3] = {}, cnt[3] = {}, alive[3] = {}, l[3], s[3], q[4];
                for (int yy = std::max(y - 1, 0); yy <= std::min(y + 1, H - 1); ++yy)
                    for (int xx = std::max(x - 1, 0); xx <= std::min(x + 1, W - 1); ++xx) {
                        const int c = cell[(yy & 1) * 2 + (xx & 1)];
                        const float u = value(xx, yy);
                        sum[c] += std::max(u, kEps), cnt[c] += 1, alive[c] += 1.f - lost(xx, yy, u, kFixLo, kFixHi);
                    }
                for (int c = 0; c < 3; ++c) l[c] = std::log(cnt[c] > 0 ? sum[c] / cnt[c] : 1.f) + lwb[c], s[c] = cnt[c] > 0 ? alive[c] / cnt[c] : 0.f;
                const int c = cell[(y & 1) * 2 + (x & 1)];
                field.at(float(x), float(y), q);
                const float mine = std::log(std::max(own, kEps)) + lwb[c], d = m * (estimate(c, l, s, lwb, q) - mine);
                if (d > 0) out[i] = v = std::max(v, std::exp(mine + d - lwb[c]) * clip);
            }
            if (v > 1.f) over[y].push_back(v);
        }
    });
    std::memcpy(cfa, out.data(), out.size() * sizeof(float));
    r.white = whiteLevel(over, size_t(W) * H);
    r.msApply = float(now() - t);
    r.changed = true;
    return r;
}

Guide look(const Net& net, const uint16_t* raw, int stride, int W, int H, const float black[4], float white, const int cell[4], const float wb[3],
           float clip, int threads) {
    const Reuse reuse;
    const float lwb[3] = {std::log(wb[0]), std::log(wb[1]), std::log(wb[2])};
    float gain[4];
    for (int i = 0; i < 4; ++i) gain[i] = 1.f / ((white - black[i]) * clip);
    const int cw = W / 2, chh = H / 2, b = std::max(1, (std::max(cw, chh) + kGrid - 1) / kGrid), step = std::max(1, b / 8), block = (b + step - 1) / step * step;
    Map f, donors, plain;
    const bool any = statistics(f, donors, plain, [&](int x, int y) {
        float n[3] = {};
        Pixel q{};
        for (int i = 0; i < 4; ++i) {
            const float v = std::min((raw[size_t(2 * y + (i >> 1)) * stride + 2 * x + (i & 1)] - black[i]) * gain[i], 1.f);
            const int c = cell[i];
            q.v[c] += v, q.lost[c] = std::max(q.lost[c], soft(v)), q.out[c] |= v > kNearClip, n[c] += 1;
        }
        for (int c = 0; c < 3; ++c) q.v[c] /= std::max(n[c], 1.f);
        return q;
    }, cw, chh, block, step, lwb, threads);
    Guide g;
    g.block = block * 2;
    if (!any) return g;
    const Map o = answer(net, f, donors, plain, threads);
    g.width = o.w, g.height = o.h, g.rgba.resize(size_t(o.w) * o.h * 4);
    for (int k = 0; k < 4; ++k) for (int i = 0; i < o.w * o.h; ++i) g.rgba[size_t(i) * 4 + k] = o.row(k, 0)[i];
    return g;
}
}  // namespace rawlens::highlight
