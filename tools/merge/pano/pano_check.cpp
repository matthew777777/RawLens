// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Desktop check of the app's panorama stitcher on synthetic scenes with a known camera path.
//   run.sh [size]            all cases, PASS / FAIL per case; pictures as PPM in $PANO_OUT
#include "../../../app/src/main/cpp/pano/pano.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace pano;

static double dot3(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static double hash3(int x, int y, int z) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)z * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u; h ^= h >> 16; return h / 4294967295.0;
}
static double noise(double x, double y, double z) {
    const int xi = (int)std::floor(x), yi = (int)std::floor(y), zi = (int)std::floor(z);
    double fx = x - xi, fy = y - yi, fz = z - zi, r = 0;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
    for (int k = 0; k < 8; k++) r += hash3(xi + (k & 1), yi + (k >> 1 & 1), zi + (k >> 2)) * (k & 1 ? fx : 1 - fx) * (k & 2 ? fy : 1 - fy) * (k & 4 ? fz : 1 - fz);
    return r;
}
/** Colour of a world point: soft areas, hard edges, fine detail. World: x right, y down, z forward, metres. */
static void paint(double x, double y, double z, double* c) {
    const double big = noise(x * .6, y * .6, z * .6), mid = noise(x * 4 + 9, y * 4, z * 4), fine = noise(x * 24, y * 24 + 5, z * 24);
    const double block = std::fmod(std::fabs(std::floor(x * 1.3) + std::floor(y * 1.3 + 100) + std::floor(z * 1.3)), 2) ? 1 : .45;
    const double l = (.04 + .5 * big * big) * block * (.55 + .6 * mid) * (.75 + .5 * fine);
    c[0] = l * (.5 + .5 * noise(x + 40, y, z)); c[1] = l; c[2] = l * (.4 + .6 * noise(x, y + 70, z));
}
/** First hit: optional pole near the camera, else a round room of 8 m. */
static void scene(const Vec3& o, const Vec3& d, bool pole, double* c) {
    if (pole) {
        const double px = .5, pz = 2, rad = .08, ox = o[0] - px, oz = o[2] - pz;
        const double a = d[0] * d[0] + d[2] * d[2], b = ox * d[0] + oz * d[2], q = b * b - a * (ox * ox + oz * oz - rad * rad);
        if (q > 0) { const double t = (-b - std::sqrt(q)) / a; if (t > 0) { paint(o[0] + t * d[0] + 50, o[1] + t * d[1], o[2] + t * d[2], c); c[0] = c[0] * .5 + .15; return; } }
    }
    const double a = dot3(d, d), b = dot3(o, d), q = b * b - a * (dot3(o, o) - 64), t = (-b + std::sqrt(q)) / a;
    paint(o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2], c);
}

/** Beach: smooth sky with faint drifting clouds, level horizon, waves that are new in every shot, some sand on the right. */
static void beach(const Vec3& d, double t, double* c, bool clouds = true) {
    const double az = std::atan2(d[0], d[2]), el = std::asin(-d[1] / std::sqrt(dot3(d, d)));
    if (el > 0) {
        const double sun = std::exp(-(az - 1.2) * (az - 1.2)), h = std::exp(-el * 4);
        const double q = std::max(0.0, noise(az * 3 + .003 * t, el * 14, 3) * noise(az * 11 + .003 * t, el * 40, 8) - .42) * std::exp(-(el - .25) * (el - .25) * 30) * (.3 + sun);
        if (!clouds) { c[0] = .035 + .10 * h + .10 * sun; c[1] = .09 + .16 * h + .14 * sun; c[2] = .16 + .14 * h + .12 * sun; return; }
        c[0] = .035 + .10 * h + .10 * sun + q; c[1] = .09 + .16 * h + .14 * sun + q; c[2] = .16 + .14 * h + .12 * sun + q;
        return;
    }
    const double far = 1.6 / std::tan(std::max(1e-3, -el)), x = far * std::sin(az), z = far * std::cos(az);   // metres on the ground
    if (x > 1.2 + .5 * noise(z * .3, 1, 1) + z * .25) {                                                        // sand: does not move
        const double g = .30 * (.7 + .3 * noise(x * 6, z * 6, 2)) * (.6 + .5 * noise(x * 40, z * 40, 5));
        c[0] = g; c[1] = g * .85; c[2] = g * .65; return;
    }
    const double w = noise(x * .25, z * 1.1 + 1.3 * t, 1.7 * t), v = noise(x * 1.4 + t, z * 6 + 5 * t, 3.1 * t);
    const double foam = std::max(0.0, w * v - .45) * 3 * std::exp(-far / 40), l = .05 + .05 * w + .04 * v + foam;
    c[0] = l * .45 + foam * .4; c[1] = l; c[2] = l * 1.05;
}

static Mat3 mm(const Mat3& a, const Mat3& b) { Mat3 r{}; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j]; return r; }
static Mat3 rot(int axis, double deg) {
    const double c = std::cos(deg * M_PI / 180), s = std::sin(deg * M_PI / 180);
    if (axis == 0) return {1, 0, 0, 0, c, -s, 0, s, c};
    if (axis == 1) return {c, 0, s, 0, 1, 0, -s, 0, c};
    return {c, -s, 0, s, c, 0, 0, 0, 1};
}

struct Case { const char* name; bool portrait, vertical; int shots; double step, pitch, arm; bool pole; double drift; bool reverse; double maxLocal; double minPsnr; bool sea = false; };

int main(int argc, char** argv) {
    const int W = argc > 1 ? atoi(argv[1]) : 1632, H = W * 3 / 4;
    const char* only = argc > 2 ? argv[2] : nullptr;
    const char* outDir = getenv("PANO_OUT");
    const double f = W * 2829.0 / 4080, k1 = .018, k2 = -.006;
    // drift = gyro error per step in degrees; arm = turning radius in metres
    const Case cases[] = {
        {"portrait-horizontal", true, false, 5, 34, 0, 0, false, 1.0, false, .3, 34},
        {"landscape-horizontal", false, false, 4, 42, 4, 0, false, 1.0, false, .3, 34},
        {"portrait-vertical", true, true, 3, 40, 0, 0, false, 1.0, false, .3, 34},
        {"landscape-vertical", false, true, 3, 32, 0, 0, false, 1.0, true, .3, 34},
        {"right-to-left", true, false, 4, 33, -8, 0, false, 1.5, true, .3, 34},
        {"two-shots-flat", true, false, 2, 30, 0, 0, false, 1.0, false, .3, 34},
        {"full-turn", true, false, 10, 36, 0, 0, false, .7, false, .3, 34},
        {"small-parallax", true, false, 5, 32, 0, .03, false, 1.0, false, .6, 0},
        {"arm-parallax-pole", true, false, 4, 30, 0, .2, true, 1.0, false, 3, 0},
        // The gyro of a real phone was 0.5 degrees off after a minute; the pictures are what cannot be trusted here.
        {"beach", true, false, 4, 34, -8, 0, false, .25, false, 0, 0, true},
        {"beach-up", true, false, 4, 34, 12, 0, false, .25, true, 0, 0, true},
        {"beach-landscape", false, false, 4, 42, 5, 0, false, .25, false, 0, 0, true},
    };
    int failed = 0;
    for (const Case& c : cases) {
        if (only && strcmp(only, c.name)) continue;
        std::mt19937 rng(7), rngUp(11); std::normal_distribution<double> gauss(0, 1);
        std::vector<std::vector<uint16_t>> px(c.shots, std::vector<uint16_t>((size_t)W * H * 4));
        std::vector<Mat3> truth(c.shots), prior(c.shots);
        std::vector<Frame> frames(c.shots);
        Mat3 err = rot(0, 0);
        for (int i = 0; i < c.shots; i++) {
            const double a = (i - (c.shots - 1) / 2.0) * c.step * (c.reverse ? -1 : 1);
            // stored image: landscape = upright, portrait = turned a quarter (sensor mounted at 90)
            Mat3 r = c.vertical ? rot(0, a) : mm(rot(1, a), rot(0, c.pitch));
            r = mm(r, rot(0, 1.2 * gauss(rng))); r = mm(r, rot(2, 1.0 * gauss(rng) + (c.portrait ? 90 : 0)));
            truth[i] = r;
            if (i) for (int k = 0; k < 3; k++) err = mm(err, rot(k, c.drift * gauss(rng)));
            prior[i] = mm(r, err);
            const double sx = 2 * gauss(rng) * W / 4080, sy = 2 * gauss(rng) * W / 4080;
            const Vec3 eye{c.arm * r[2], c.arm * r[5], c.arm * r[8]};
            const unsigned seed = rng();
            parallelFor(H, 0, [&](int y) {
                std::mt19937 g(seed + y); std::normal_distribution<double> n(0, 1);
                for (int x = 0; x < W; x++) {
                    const double qx = (x - (W - 1) / 2.0 - sx) / f, qy = (y - (H - 1) / 2.0 - sy) / f;
                    double p = qx, q = qy;
                    for (int t = 0; t < 8; t++) { const double r2 = p * p + q * q, d = 1 + r2 * (k1 + r2 * k2); p = qx / d; q = qy / d; }
                    const double L = 1 / std::sqrt(p * p + q * q + 1); const Vec3 v{p * L, q * L, L};
                    const Vec3 w{r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2], r[6] * v[0] + r[7] * v[1] + r[8] * v[2]};
                    double col[3]; if (c.sea) beach(w, i * 5.0, col); else scene(eye, w, c.pole, col);
                    const double r2 = (qx * qx + qy * qy) / .39, vig = 1 - .05 * r2 * r2;                 // 5 % left in the corners
                    if (c.sea) col[0] *= 1 + .05 * qx + .05 * qy;                                     // red shading a little off, as on a phone
                    for (int k = 0; k < 3; k++) px[i][((size_t)y * W + x) * 4 + k] = floatToHalf((float)(col[k] * vig + n(g) * std::sqrt(1e-6 + 4e-5 * col[k])));
                }
            });
            frames[i].rgba = px[i].data(); frames[i].toWorld = prior[i];
            // accelerometer: 0.3 degrees off per shot
            const Mat3 seen = mm(r, mm(rot(0, .3 * gauss(rngUp)), rot(2, .3 * gauss(rngUp))));
            frames[i].up = {-seen[3], -seen[4], -seen[5]};
        }
        Options o; o.width = W; o.height = H; o.focalPx = f * 1.012; o.up = {0, -1, 0}; o.pictureUp = {0, -1, 0};
        const auto t0 = std::chrono::steady_clock::now();
        Stitcher s(frames, o);
        const bool ok = s.solve();
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) { printf("FAIL %-22s %s\n", c.name, s.error().c_str()); failed++; continue; }
        const Report& r = s.report();
        std::vector<uint16_t> out((size_t)r.width * r.height * 3);
        s.render(0, r.height, out.data());
        const auto t2 = std::chrono::steady_clock::now();
        double worst = 0;
        for (int i = 1; i < c.shots; i++) {
            Mat3 rel{}; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int k = 0; k < 3; k++) rel[a * 3 + b] += truth[0][k * 3 + a] * truth[i][k * 3 + b];
            double tr = 0; for (int k = 0; k < 9; k++) tr += rel[k] * r.rotations[i][k];
            worst = std::max(worst, std::acos(std::min(1.0, (tr - 1) / 2)) * 180 / M_PI);
        }
        // Picture against the true scene seen from the turning point; one gain for vignetting.
        double se = 0, sg = 0, st = 0; long cnt = 0;
        auto at = [&](int x, int y, double* t) {
            const Vec3 q = s.rayAt(x, y); const Mat3& R = truth[0];
            const Vec3 v{R[0] * q[0] + R[1] * q[1] + R[2] * q[2], R[3] * q[0] + R[4] * q[1] + R[5] * q[2], R[6] * q[0] + R[7] * q[1] + R[8] * q[2]};
            if (c.sea) beach(v, 0, t); else scene({0, 0, 0}, v, false, t);
        };
        for (int pass = 0; pass < 2; pass++) for (int y = 5; y < r.height; y += 7) for (int x = 5; x < r.width; x += 7) {
            double t[3]; at(x, y, t);
            const double g = halfToFloat(out[((size_t)y * r.width + x) * 3 + 1]);
            if (!pass) { sg += g; st += t[1]; } else { const double e = std::sqrt(std::max(0.0, g * st / sg)) - std::sqrt(t[1]); se += e * e; cnt++; }
        }
        // Up check: gravity must point down in the picture.
        const Vec3 qa = s.rayAt(r.width / 2, r.height * .3), qb = s.rayAt(r.width / 2, r.height * .7); const Mat3& R = truth[0];
        const bool upright = R[3] * qb[0] + R[4] * qb[1] + R[5] * qb[2] > R[3] * qa[0] + R[4] * qa[1] + R[5] * qa[2];
        const Vec3 la = s.rayAt(r.width * .3, r.height / 2), lb = s.rayAt(r.width * .7, r.height / 2); const int mid = r.height / 2; (void)mid;
        auto wx = [&](const Vec3& q) { return std::array<double, 2>{R[0] * q[0] + R[1] * q[1] + R[2] * q[2], R[6] * q[0] + R[7] * q[1] + R[8] * q[2]}; };
        const auto a = wx(la), b = wx(lb); const bool mirrored = a[1] * b[0] - a[0] * b[1] < 0 && c.shots < 8;
        // Beach: the horizon must be a straight level line, and most of a shot's height must survive the crop.
        double horizon = 0, tall = (double)r.height / (c.portrait != c.vertical ? W : H);
        if (c.sea) {
            double lo = 1e9, hi = -1e9;
            for (int k = 0; k <= 20; k++) {
                const int x = 8 + (r.width / 2 - 17) * k / 20; /* over water */ int best = -1; double most = 0;
                auto level = [&](int y) { double t = 0; for (int q = -4; q <= 4; q++) t += halfToFloat(out[((size_t)y * r.width + x + q) * 3 + 2]); return t; };
                std::vector<double> g(r.height, 0);
                for (int y = 6; y < r.height - 6; y++) {
                    const Vec3 q = s.rayAt(x, y);
                    if (std::fabs(R[3] * q[0] + R[4] * q[1] + R[5] * q[2]) < .05) most = std::max(most, g[y] = std::log(level(y - 3) / level(y + 3)));
                }
                for (int y = 6; y < r.height - 6 && best < 0; y++) if (g[y] > .4 * most && g[y] >= g[y + 1]) best = y;      // the topmost step; foam is below it
                if (best >= 0) { lo = std::min(lo, (double)best); hi = std::max(hi, (double)best); } else hi = 1e9;
            }
            horizon = (hi - lo) / W * 1632;
        }
        // Sky: steepest change of red against green within 24 pixels that the scene does not have.
        double tint = 0; int tintAt = 0;
        if (c.sea) for (int x = 20; x < r.width - 20; x += 4) {
            std::vector<double> d;
            for (int y = r.height / 40; y < r.height / 8; y++) {
                double p[3], q[3]; bool clear = true;
                for (int e : {-12, 12}) {
                    const Vec3 z = s.rayAt(x + e, y), v{R[0] * z[0] + R[1] * z[1] + R[2] * z[2], R[3] * z[0] + R[4] * z[1] + R[5] * z[2], R[6] * z[0] + R[7] * z[1] + R[8] * z[2]};
                    double *none = e < 0 ? p : q; beach(v, 0, none, false);
                    for (double t = 0; t <= 5.0 * c.shots; t += 2.5) { double w[3]; beach(v, t, w); clear = clear && w[0] < none[0] * 1.01; }
                }
                if (!clear) continue;
                auto v = [&](int X, int c) { double t = 0; for (int e = -7; e <= 7; e++) t += halfToFloat(out[((size_t)y * r.width + X + e) * 3 + c]); return t; };
                d.push_back(std::log(v(x + 12, 0) / v(x + 12, 1) * v(x - 12, 1) / v(x - 12, 0)) - std::log(q[0] / q[1] * p[1] / p[0]));
            }
            if (d.size() < 15) continue;                                              // clear sky only: a cloud that moved is not a step
            std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
            if (std::fabs(d[d.size() / 2]) > tint) { tint = std::fabs(d[d.size() / 2]); tintAt = x; }
        }
        const double psnr = -10 * std::log10(se / cnt);
        const bool pass = c.sea ? upright && !mirrored && r.vertical == c.vertical && worst < 1.2 && horizon < 12 && tall > .65 && tint < .012 : upright && !mirrored && r.weakPairs == 0 && r.vertical == c.vertical && r.localResidualPx < c.maxLocal * W / 1632 && (c.arm > 0 || (psnr > c.minPsnr && worst < .08));
        failed += !pass;
        printf("%s %-22s %5dx%-5d span %3.0f %s matches %4d  residual %.2f -> %.2f px  rotation error %.3f deg  f %.1f (true %.1f) k1 %.4f  PSNR %.1f dB  up %d mirror %d weak %d  solve %.2f s render %.2f s\n",
            pass ? "PASS" : "FAIL", c.name, r.width, r.height, r.spanDegrees, r.cylinder ? "cyl " : r.wide ? "wide" : "flat", r.matches, r.medianResidualPx, r.localResidualPx, worst, r.focalPx, f, r.k1, psnr, upright, mirrored, r.weakPairs,
            std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
        if (c.sea) printf("     horizon wanders %.1f px of 1632, height kept %.0f %%, edges %d, sky colour step %.2f %% at x %d\n", horizon, tall * 100, r.edges, tint * 100, tintAt);
        fflush(stdout);
        if (outDir) {
            const std::string path = std::string(outDir) + "/" + c.name + ".ppm"; FILE* fp = fopen(path.c_str(), "wb");
            if (fp) { fprintf(fp, "P6\n%d %d\n255\n", r.width, r.height); std::vector<uint8_t> row(out.size());
                for (size_t k = 0; k < out.size(); k++) row[k] = (uint8_t)std::lround(255 * std::min(1.0, std::sqrt(std::max(0.f, halfToFloat(out[k])) * 1.6)));
                fwrite(row.data(), 1, row.size(), fp); fclose(fp); }
        }
    }
    printf(failed ? "%d FAILED\n" : "ALL PASS\n", failed);
    return failed != 0;
}
