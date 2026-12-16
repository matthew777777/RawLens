// SPDX-FileCopyrightText: 2026 eszdman (PhotonCamera)
// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// PhotonCamera refineNet (github.com/eszdman/PhotonCamera @ 396bb79, app/src/main/cpp/halide/refineNet/
// observations.cpp, refine_net.cpp, assets/models/refineNet.ncnn.*) without ncnn: the 16 level-0 observations
// per 8-texel tile, the 1x1 -> depthwise 3x3 (+residual) -> 1x1 head (weights inlined from refineNet.ncnn.bin)
// and the gated median / edge-preserving smoothing. u8 guides only (alignburst_f16_l0).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace rawlens::refine_net {
namespace detail {
static const float kW0[256] = {
    -0.395516932f, 0.758787215f, -0.125193492f, -0.080067575f, -0.111481555f, 0.0103053022f, 0.0831342787f, 0.116265334f,
    -0.0220996495f, 0.00970315747f, 0.00768523803f, -0.253576517f, 0.197099954f, -0.855620205f, 0.453441232f, -0.182236508f,
    -0.137954861f, -0.654239297f, 0.00247015408f, -0.052586697f, 0.0363680236f, -0.106871843f, -0.0148162143f, -0.150878921f,
    -0.0233100839f, 0.0138221616f, 0.057585869f, -0.425416559f, 0.208472654f, 0.888205051f, 0.270373195f, -0.369124651f,
    -0.523644507f, 0.164796919f, -0.224522233f, 0.212308928f, -0.0469890237f, -0.223094553f, -0.0563443191f, -0.00537747378f,
    -0.118442237f, 0.0354172699f, -0.137643814f, -0.182610422f, 0.51826334f, -0.058032766f, 0.0149114877f, -0.311326683f,
    -0.623512566f, -0.736231446f, -0.0254400503f, 0.137724027f, -0.179159462f, -0.45321542f, -0.0344366282f, -0.0352313183f,
    -0.00985722989f, 0.0266738925f, 0.0875168368f, -0.154177397f, 0.513842344f, 0.866155326f, 0.291979313f, -0.425530672f,
    -0.445812643f, 0.502664566f, -0.0719339922f, 0.0737337023f, -0.474241138f, 1.13167131f, 0.397483647f, -0.479748219f,
    -0.0215171576f, 0.0208911616f, -0.236034766f, 0.0178067479f, 0.0283022579f, -0.226642683f, -1.57505918f, 0.727109313f,
    0.225157157f, -0.245964348f, -0.0095263226f, 0.154684842f, 0.00238398975f, 0.10601417f, 0.158092991f, -0.117736369f,
    -0.0680409297f, -0.0251289755f, -0.0516899601f, -0.0981773734f, -0.693460882f, 0.553305328f, 0.104618639f, 0.0415993333f,
    -0.00781136053f, 0.362670392f, 0.0466049649f, 0.0979012772f, 0.388131291f, -0.270068139f, -0.0132501656f, -0.150923342f,
    0.00073019712f, -0.00940824486f, 0.100062028f, -0.755088568f, -0.00942607969f, 0.916539788f, -0.720678329f, -0.0672703087f,
    -0.409527302f, -0.247480586f, -0.176918447f, -0.385568708f, -0.0661985278f, 0.169865251f, 0.153013512f, 0.024739841f,
    -0.0950674564f, -0.113108851f, -0.541401923f, 0.0949319154f, 0.247148201f, 0.102043509f, 0.247742265f, 0.0418402441f,
    -0.265276104f, -0.645012975f, -0.00108999608f, 0.1113538f, 0.11811284f, 1.08538592f, 0.0362202823f, 0.274530947f,
    -0.0162980892f, -0.0134293074f, 0.0445315279f, 0.028029833f, 0.178950608f, 0.161114857f, -1.03580236f, 0.555759072f,
    0.289527923f, 0.100719415f, 0.0238187294f, -0.0171755552f, -1.0329845f, 0.951728582f, -0.173472583f, -0.0444849283f,
    -0.0364787877f, 0.00726557896f, -1.01792133f, 0.319557846f, -0.00973696634f, 0.0297129191f, -0.110735901f, 0.952648044f,
    -0.117419198f, -0.930818617f, -0.130917415f, -0.205450788f, 0.0201957319f, 0.140193284f, 0.235579327f, 0.157162696f,
    -0.0309631824f, -0.0191085804f, -0.0538708605f, -0.401837587f, -0.101434201f, 0.569900513f, 0.36481145f, 0.0206479151f,
    -0.0914633349f, 0.634730637f, 0.038742777f, -0.0245905146f, 0.053206265f, -0.283941001f, 0.0135592232f, 0.0921076089f,
    -0.0331856497f, 0.00238933018f, 0.0523074903f, -0.186701566f, 0.0667370856f, -0.811477304f, 0.285512984f, -0.411407292f,
    0.0527195334f, -0.187881649f, 0.0602877587f, 0.11674197f, 0.199006647f, 0.373981029f, -0.328845829f, 0.382885158f,
    -0.0567443036f, 0.00938626565f, -0.398670614f, 0.122243404f, -0.510302782f, 0.0464041717f, -0.165804476f, 0.427084804f,
    0.927570522f, -0.0149876419f, -0.0350202583f, 0.0255086832f, -0.0701985881f, 0.188844755f, 0.0513325743f, -0.00509833172f,
    -0.0193837415f, 0.00591096748f, -0.00226590852f, -0.0895645618f, -1.11400938f, 0.0378760956f, 0.0111513194f, -0.0208843667f,
    0.580253363f, 0.0690102503f, -0.0734437034f, -0.0492772125f, 0.116969116f, -0.324098796f, 0.290992767f, -0.0210945848f,
    0.012811536f, 0.00863736216f, 0.00653348304f, -0.326639265f, -0.850625813f, -0.0627995729f, 0.130021155f, 0.0606042109f,
    0.550156593f, 0.343745977f, 0.0642882437f, 0.0899133682f, 0.0286797062f, 0.0411180332f, -0.245855451f, 0.110970564f,
    0.0610302351f, 0.00660709618f, 0.190606177f, -0.174631655f, 0.196029633f, -0.46319893f, 0.135621488f, 0.181882679f,
};
static const float kB0[16] = {
    0.328427285f, 0.031530764f, -0.301012933f, 0.30995819f, 0.232876226f, 0.152000517f, 0.058386676f, -0.388913542f,
    0.363261938f, 0.113795795f, 0.281653076f, -0.0342660137f, -0.190581694f, 0.152281001f, -0.136897326f, 0.235726312f,
};
static const float kWd[144] = {
    -0.231192455f, -0.466160417f, -0.12736094f, -0.198122531f, 0.348644584f, -0.255119503f, -0.42840457f, -0.594399929f,
    -0.11881458f, -0.0465369634f, 0.96683991f, -0.22719866f, 0.310499996f, -0.114792213f, 0.141861647f, 0.023295816f,
    1.0460459f, 0.00856245775f, -0.018450046f, 0.297515064f, 0.340548366f, 1.0114584f, -0.20152685f, 1.11362207f,
    0.0446756817f, 0.108441129f, 0.102755159f, -0.496574312f, -0.589713216f, -0.268266201f, -0.34028244f, 0.113757744f,
    -0.447284013f, -0.415636122f, -0.62003994f, -0.325385392f, -0.723050117f, -0.0163688064f, -0.546894193f, 0.144230604f,
    0.663701653f, 0.322046965f, -0.833275676f, -0.229587898f, -0.358794063f, -0.132328525f, 0.555744648f, -0.0412627831f,
    0.248646915f, 0.468392432f, 0.127647072f, 0.0364754945f, 0.52391696f, -0.194835126f, -0.0197521541f, 0.189145818f,
    0.0389716737f, 0.135163918f, -0.440435588f, 0.110103659f, -0.0960194319f, 0.157940179f, 0.00895196572f, 0.925967455f,
    0.985518634f, 0.90032202f, 1.0811336f, 1.33351219f, 1.04747438f, 0.561479151f, 0.819724917f, 1.23401082f,
    -1.32236457f, -0.0258911289f, -0.449790627f, -0.266488254f, 1.12339401f, 0.406698972f, -1.04411137f, -0.0544654801f,
    -0.276420325f, 0.21470052f, 0.417315811f, 0.0839786828f, 0.504321933f, 1.4461683f, 0.416417569f, 0.141659215f,
    0.279548824f, 0.1541401f, -0.513803601f, -0.362313747f, -0.534681618f, 0.576340914f, 0.389270544f, 0.536764085f,
    -0.164287433f, -0.137806281f, -0.177024171f, 0.193035349f, 1.17336631f, 0.0241867248f, 0.205837861f, -0.151404083f,
    0.0792328194f, -0.0220327396f, 0.947289824f, -0.149984568f, -0.0761432201f, 0.309348553f, -0.283474445f, 0.514446139f,
    0.0330336541f, -0.0474401414f, 0.0696408227f, 0.177665889f, -0.136514783f, -0.0777754709f, 0.0538446605f, -0.138187945f,
    -0.704838216f, 1.18986535f, -0.72387737f, -0.077264227f, 0.0532910861f, -0.161858186f, 0.0821719542f, 0.0447327606f,
    -0.21006681f, 1.02274799f, 0.362947524f, 0.716521919f, 0.0336040668f, 0.0471008942f, -0.131663963f, 0.0498491861f,
    0.0400792845f, 0.0262559f, 0.143851787f, 0.169819921f, 0.144965917f, 0.0335346125f, 0.0339136384f, -0.0225203596f,
};
static const float kBd[16] = {
    -0.16898264f, 0.255981445f, 0.268605232f, -0.290131509f, 0.104134411f, -0.2433054f, -0.204770669f, -0.288533866f,
    0.200663626f, -0.0728729963f, -0.397959352f, 0.256852508f, -0.272940278f, 0.190117285f, 0.259365559f, 0.00196611951f,
};
static const float kW1[48] = {
    0.190514281f, -0.0465818532f, -0.235173389f, 0.113292433f, 0.0179294702f, 0.0688231662f, -0.00188864674f, -0.231415004f,
    0.0702709407f, 0.013912254f, -0.0329279564f, -0.000490439648f, -0.0395765454f, -0.349064797f, 0.180181608f, -0.171344787f,
    -0.364649594f, -0.156646788f, 0.0818989426f, 0.245717093f, -0.0418348573f, -0.0607093275f, -0.0420659371f, -0.176012442f,
    0.0298780035f, 0.0440851264f, 0.311321437f, 0.201083064f, 0.058679074f, 0.0023633847f, 0.00489322422f, -0.0209832843f,
    0.202885985f, 0.302829504f, 0.236213773f, 0.747537374f, -0.97339958f, 0.454905033f, -0.785953939f, -0.531590521f,
    -0.926223576f, -1.10787833f, -0.405745894f, 0.318939209f, -0.671035945f, -0.145469651f, 0.237484038f, -0.0712465122f,
};
static const float kB1[3] = {
    0.0461956561f, -0.0268932208f, 0.274271429f,
};

template <typename F> void parallel_rows(int n, int threads, F&& body) {
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) { for (int y = 0; y < n; ++y) body(y); return; }
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] { for (int y = t; y < n; y += threads) body(y); });
    for (auto& th : pool) th.join();
}
inline int box_sum(const uint8_t* p, int stride) { return int(p[0]) + p[1] + p[stride] + p[stride + 1]; }
struct Moments {
    int xx = 0, xy = 0, yy = 0, xt = 0, yt = 0, abs_error = 0;
    void add(int gx, int gy, int t) {
        xx += gx * gx; xy += gx * gy; yy += gy * gy; xt += gx * t; yt += gy * t; abs_error += std::abs(t);
    }
    void store(float* out, float scale, int samples, float prior_x, float prior_y) const {
        float trace = xx + yy + 1e-5f * scale * scale;
        float ridge = .018f * trace + .000002f * scale * scale * samples;
        float a = xx + ridge, b = yy + ridge, det = a * b - float(xy) * xy;
        float vx = ridge * prior_x - xt, vy = ridge * prior_y - yt;
        out[0] = std::clamp((b * vx - xy * vy) / det, -2.f, 2.f);
        out[1] = std::clamp((a * vy - xy * vx) / det, -2.f, 2.f);
        out[2] = (xx - yy) / trace;
        out[3] = 2.f * xy / trace;
        out[4] = std::sqrt(trace / samples) * (16 / scale);
        out[5] = abs_error * (16 / (samples * scale));
    }
};
inline int tiles(int extent) { return std::max(1, (extent - 16) / 8 + 1); }
inline float middle(float a, float b, float c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }
inline float median9(const float* a, const float* b, const float* c, int k) {
    float lo[3], mid[3], hi[3];
    const float* rows[] = {a, b, c};
    for (int j = 0; j < 3; ++j) {
        auto p = rows[j] + k;
        float l = std::min(p[-2], p[0]), h = std::max(p[-2], p[0]);
        lo[j] = std::min(l, p[2]);
        mid[j] = std::max(l, std::min(h, p[2]));
        hi[j] = std::max(h, p[2]);
    }
    return middle(std::max({lo[0], lo[1], lo[2]}), middle(mid[0], mid[1], mid[2]), std::min({hi[0], hi[1], hi[2]}));
}
inline float leaky(float v) { return v > 0 ? v : .125f * v; }
}  // namespace detail

// Reference raw/2 u8 guide with its 2x2 box sums (built once per burst).
struct Reference {
    int width = 0, height = 0;
    std::vector<uint16_t> sums;
    Reference(const uint8_t* l0, int w, int h, int stride) : width(w), height(h), sums(size_t(w) * h) {
        for (int y = 0; y < h; ++y) {
            auto a = l0 + size_t(y) * stride;
            auto b = y + 1 < h ? a + stride : a;
            auto row = sums.data() + size_t(y) * w;
            for (int x = 0; x < w - 1; ++x) row[x] = a[x] + a[x + 1] + b[x] + b[x + 1];
            row[w - 1] = 2 * (a[w - 1] + b[w - 1]);
        }
    }
};

// seed: interleaved xy on the raw/4 grid (tiles(w/2) x tiles(h/2)), raw/2 units, median-filtered.
// dense: interleaved xy on the raw/2 grid (tiles(w) x tiles(h)), raw/2 units. alt: raw/2 u8 guide.
inline bool run(const Reference& a, const uint8_t* alt, int altStride, const float* seed, float* dense, int threads = 4) {
    using namespace detail;
    const int nx = tiles(a.width), ny = tiles(a.height);
    const int sx = tiles(a.width / 2), sy = tiles(a.height / 2);
    const size_t step = size_t(nx) * ny;
    for (size_t i = 0; i < 2 * size_t(sx) * sy; ++i)
        if (!std::isfinite(seed[i]) || std::abs(seed[i]) > 4096) return false;
    std::vector<float> feat(16 * step);
    float* anchor = dense;
    const float scale = 255;
    // Observations (observations.cpp measure<uint8_t>).
    parallel_rows(ny, threads, [&](int j) {
        float v = std::clamp((16 * j - 15.f) / 32, 0.f, float(sy - 1));
        int y0 = int(v), y1 = std::min(y0 + 1, sy - 1);
        for (int i = 0; i < nx; ++i) {
            float u = std::clamp((16 * i - 15.f) / 32, 0.f, float(sx - 1));
            int x0 = int(u), x1 = std::min(x0 + 1, sx - 1);
            float s[2];
            for (int c = 0; c < 2; ++c) {
                auto at = [&](int x, int y) { return seed[2 * (y * sx + x) + c]; };
                float top = at(x0, y0) + (u - x0) * (at(x1, y0) - at(x0, y0));
                float bot = at(x0, y1) + (u - x0) * (at(x1, y1) - at(x0, y1));
                s[c] = top + (v - y0) * (bot - top);
            }
            int ix = int(std::floor(s[0] + .5f)), iy = int(std::floor(s[1] + .5f));
            int x = i * 8, y = j * 8;
            int bx = std::clamp(x + ix, 0, a.width - 16), by = std::clamp(y + iy, 0, a.height - 16);
            const uint16_t* r = a.sums.data() + size_t(y) * a.width + x + 4;
            const uint8_t* t = alt + size_t(by) * altStride + bx + 4;
            int costs[9] = {};
            for (int py : {4, 11}) {
                auto refrow = r + py * a.width;
                for (int dy = -1; dy <= 1; ++dy) {
                    auto altrow = t + (py + dy) * altStride;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int sad = 0;
                        for (int k = 0; k < 8; ++k) sad += std::abs(int(refrow[k]) - box_sum(altrow + dx + k, altStride));
                        costs[3 * (dy + 1) + dx + 1] += sad;
                    }
                }
            }
            int win = 4;
            float best = costs[4];
            for (int k = 0; k < 9; ++k) {
                float score = costs[k] + .008f * scale * (std::abs(k % 3 - 1) + std::abs(k / 3 - 1));
                if (score < best) { best = score; win = k; }
            }
            int dx = win % 3 - 1, dy = win / 3 - 1;
            t += dy * altStride + dx;
            Moments outer, inner;
            for (int py : {2, 4, 6, 8, 10, 12}) {
                auto ar = r + py * a.width;
                auto br = t + py * altStride;
                for (int k = 0; k < 8; ++k) {
                    const int sa = a.width, sb = altStride;
                    auto ra = ar + k;
                    auto rb = br + k;
                    int gx = (int(ra[1]) - ra[-1] + box_sum(rb + 1, sb) - box_sum(rb - 1, sb)) / 4;
                    int gy = (int(ra[sa]) - ra[-sa] + box_sum(rb + sb, sb) - box_sum(rb - sb, sb)) / 4;
                    int residual = box_sum(rb, sb) - ra[0];
                    outer.add(gx, gy, residual);
                    if (py >= 4 && py <= 10 && k >= 2 && k < 6) inner.add(gx, gy, residual);
                }
            }
            size_t n = size_t(j) * nx + i;
            float f[16];
            anchor[2 * n] = ix + dx;
            anchor[2 * n + 1] = iy + dy;
            f[12] = s[0] - anchor[2 * n];
            f[13] = s[1] - anchor[2 * n + 1];
            outer.store(f, scale * 4, 48, f[12], f[13]);
            inner.store(f + 6, scale * 4, 16, f[12], f[13]);
            f[14] = (costs[4] - costs[win]) / (4 * scale);
            f[15] = costs[win] / (4 * scale);
            for (int c = 0; c < 16; ++c) feat[c * step + n] = f[c];
        }
    });
    // Head: conv1x1(16->16)+leaky, dw3x3(+leaky) residual, conv1x1(16->3).
    std::vector<float> hid(16 * step), out(3 * step);
    parallel_rows(ny, threads, [&](int y) {
        for (int x = 0; x < nx; ++x) {
            size_t n = size_t(y) * nx + x;
            for (int o = 0; o < 16; ++o) {
                float acc = kB0[o];
                for (int c = 0; c < 16; ++c) acc += kW0[o * 16 + c] * feat[c * step + n];
                hid[o * step + n] = leaky(acc);
            }
        }
    });
    parallel_rows(ny, threads, [&](int y) {
        for (int x = 0; x < nx; ++x) {
            size_t n = size_t(y) * nx + x;
            float h2[16];
            for (int o = 0; o < 16; ++o) {
                float acc = kBd[o];
                for (int ky = -1; ky <= 1; ++ky) {
                    int yy = y + ky;
                    if (yy < 0 || yy >= ny) continue;
                    for (int kx = -1; kx <= 1; ++kx) {
                        int xx = x + kx;
                        if (xx < 0 || xx >= nx) continue;
                        acc += kWd[o * 9 + (ky + 1) * 3 + kx + 1] * hid[o * step + size_t(yy) * nx + xx];
                    }
                }
                h2[o] = hid[o * step + n] + leaky(acc);
            }
            for (int o = 0; o < 3; ++o) {
                float acc = kB1[o];
                for (int c = 0; c < 16; ++c) acc += kW1[o * 16 + c] * h2[c];
                out[o * step + n] = acc;
            }
        }
    });
    // apply_head: field = anchor + measured + clamp(delta), gated 3x3 median, edge-preserving average.
    const int w = nx, h = ny, stride = 2 * (w + 2);
    std::vector<float> local(size_t(h) * stride);
    float* field = dense;
    const float *mx = feat.data() + 12 * step, *my = feat.data() + 13 * step;
    const float *ddx = out.data(), *ddy = out.data() + step, *gate = out.data() + 2 * step;
    parallel_rows(h, threads, [&](int y) {
        float* row = local.data() + size_t(stride) * y + 2;
        for (int x = 0; x < w; ++x) {
            size_t i = size_t(y) * w + x;
            row[2 * x] = field[2 * i] + mx[i] + std::clamp(ddx[i], -4.f, 4.f);
            row[2 * x + 1] = field[2 * i + 1] + my[i] + std::clamp(ddy[i], -4.f, 4.f);
        }
        row[-2] = row[0]; row[-1] = row[1];
        row[2 * w] = row[2 * w - 2]; row[2 * w + 1] = row[2 * w - 1];
    });
    parallel_rows(h, threads, [&](int y) {
        auto b = local.data() + size_t(y) * stride + 2;
        auto a = y > 0 ? b - stride : b;
        auto c = y + 1 < h ? b + stride : b;
        for (int k = 0; k < 2 * w; ++k) {
            float smoothed = median9(a, b, c, k);
            field[size_t(y) * 2 * w + k] = smoothed + std::clamp(gate[size_t(y) * w + k / 2], 0.f, 1.f) * (b[k] - smoothed);
        }
    });
    parallel_rows(h, threads, [&](int y) {
        float* dest = local.data() + size_t(y) * stride + 2;
        std::copy_n(field + 2 * size_t(y) * w, 2 * w, dest);
        std::copy_n(dest, 2, dest - 2);
        std::copy_n(dest + 2 * w - 2, 2, dest + 2 * w);
    });
    parallel_rows(h, threads, [&](int y) {
        auto row = local.data() + size_t(y) * stride + 2;
        const float* rows[] = {y ? row - stride : row, row, y + 1 < h ? row + stride : row};
        for (int x = 0; x < w; ++x) {
            float u = row[2 * x], v = row[2 * x + 1], du = 0, dv = 0, sum = 1;
            for (int j = 0; j < 3; ++j)
                for (int i = -1; i <= 1; ++i) {
                    if (j == 1 && i == 0) continue;
                    const float* nb = rows[j] + 2 * (x + i);
                    float dx = nb[0] - u, dy = nb[1] - v;
                    float wgt = std::max(0.f, 1 - (dx * dx + dy * dy) * (1.f / (.32f * .32f)));
                    du += wgt * dx; dv += wgt * dy; sum += wgt;
                }
            field[2 * (size_t(y) * w + x)] = u + du / sum;
            field[2 * (size_t(y) * w + x) + 1] = v + dv / sum;
        }
    });
    return true;
}
}  // namespace rawlens::refine_net
