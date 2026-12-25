// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Handheld panorama stitcher for linear RGB frames. Portable C++17, no dependencies: the app (pano_jni.cpp)
// and the desktop check (tools/merge/pano) build this same file.
//
// Camera axes: x right, y down (stored image columns / rows), z forward. World = camera axes of frame 0.
#pragma once
#include <array>
#include <functional>
#include <string>
#include <vector>

namespace pano {

using Mat3 = std::array<double, 9>;   // row-major
using Vec3 = std::array<double, 3>;

struct Frame {
    const uint16_t* rgba = nullptr;   // half-float RGBA, w * h * 4, linear, 1 = sensor white
    Mat3 toWorld{};                   // rotation prior (gyro), camera to world
    Vec3 up{0, 0, 0};                 // accelerometer "up" at this shot, camera axes; zero = unknown
};

struct Options {
    int width = 0, height = 0;        // every frame
    double focalPx = 0;               // prior; refined within a few percent
    Vec3 up{0, 0, 0};                 // gravity "up" in world axes; zero = unknown
    Vec3 pictureUp{0, -1, 0};         // up of the picture as the phone was held, world axes
    long maxPixels = 100'000'000;     // the canvas is scaled down to this
    int threads = 0;                  // 0 = all cores
};

struct Report {
    int width = 0, height = 0;        // cropped canvas, upright
    int matches = 0, edges = 0;       // points, and edges measured across
    double medianResidualPx = 0;      // rotation model, sensor pixels
    double localResidualPx = 0;       // median after the local correction
    double focalPx = 0, k1 = 0, k2 = 0;
    double spanDegrees = 0;
    bool cylinder = false, wide = false, vertical = false;   // neither cylinder nor wide: flat
    int weakPairs = 0;                // neighbours joined by the gyro alone: too few picture matches
    std::vector<Mat3> rotations;
};

class Stitcher {
public:
    Stitcher(std::vector<Frame> frames, Options options);
    ~Stitcher();
    /** Aligns, picks seams and lays out the canvas. False = cannot stitch, see error(). */
    bool solve();
    /** Rows [y0, y0 + rows) of the canvas as half-float RGB. */
    void render(int y0, int rows, uint16_t* rgb) const;
    /** World direction of an upright canvas pixel (checks only). */
    Vec3 rayAt(double x, double y) const;
    const Report& report() const;
    const std::string& error() const;
private:
    struct Impl;
    Impl* impl;
};

/** Half RGB canvas to float RGB at another (same or smaller) size, area filter. */
void resizeToFloat(const uint16_t* src, int w, int h, float* dst, int dw, int dh, int threads);

void parallelFor(int n, int threads, const std::function<void(int)>& body);
float halfToFloat(uint16_t h);
uint16_t floatToHalf(float f);

}  // namespace pano
