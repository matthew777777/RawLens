// SPDX-License-Identifier: Apache-2.0
// Pixels up to the 7 series write plain sRGB as the colour matrix of their DNGs, with the white balance in it twice, so a
// merge that copies the matrix comes out faded. This puts the camera's real colour in, like PixelColour.kt in the app.
#pragma once

#include <array>
#include <cmath>
#include <cstring>

namespace srp {

using Mat3 = std::array<double, 9>;  // row by row

inline Mat3 Mul3(const Mat3& a, const Mat3& b) {
  Mat3 o{};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) o[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
  return o;
}

inline Mat3 Inv3(const Mat3& m) {
  const double d = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
  return {(m[4] * m[8] - m[5] * m[7]) / d, (m[2] * m[7] - m[1] * m[8]) / d, (m[1] * m[5] - m[2] * m[4]) / d,
          (m[5] * m[6] - m[3] * m[8]) / d, (m[0] * m[8] - m[2] * m[6]) / d, (m[2] * m[3] - m[0] * m[5]) / d,
          (m[3] * m[7] - m[4] * m[6]) / d, (m[1] * m[6] - m[0] * m[7]) / d, (m[0] * m[4] - m[1] * m[3]) / d};
}

// Replaces cm (ColorMatrix1) when the file is from a Pixel and its ForwardMatrix1 is plain sRGB. calibration: CameraCalibration1,
// which holds how this phone's sensor sees white; null when the file has none. True when cm was replaced.
inline bool RepairPixelColour(const char* model, const double* forward, const double* calibration, int illuminant, double* cm) {
  static const Mat3 kSrgbD50 = {0.4360747, 0.3850649, 0.1430804, 0.2225045, 0.7168786, 0.0606169, 0.0139322, 0.0971045, 0.7141733};
  if (model == nullptr || std::strncmp(model, "Pixel", 5) != 0) return false;
  for (int i = 0; i < 9; ++i)
    if (!(std::fabs(forward[i] - kSrgbD50[i]) <= 0.01)) return false;
  const bool lamp = illuminant == 17 || illuminant == 3 || illuminant == 24;
  if (!lamp && illuminant != 21 && illuminant != 1) return false;
  const std::array<double, 3> white = lamp ? std::array<double, 3>{1.09850, 1.0, 0.35585} : std::array<double, 3>{0.95047, 1.0, 1.08883};
  // The 12 MP Sony IMX363 of the Pixel 3 to 6a, and the main camera of the newer ones. The values are those of PixelColour.kt.
  bool imx363 = false;
  for (const char* m : {"Pixel 3", "Pixel 3 XL", "Pixel 3a", "Pixel 3a XL", "Pixel 4", "Pixel 4 XL", "Pixel 4a", "Pixel 4a (5G)",
                        "Pixel 5", "Pixel 5a", "Pixel 6a"})
    imx363 |= std::strcmp(model, m) == 0;
  const Mat3 real = imx363 ? Mat3{1.461, -0.398, -0.063, -0.147, 1.346, -0.199, 0.045, -0.701, 1.656}
                  : lamp   ? Mat3{1.72, -0.52, -0.20, -0.34, 1.41, -0.07, -0.05, -1.00, 2.05}
                           : Mat3{1.77, -0.76, -0.01, -0.17, 1.18, -0.01, 0.06, -0.85, 1.79};
  std::array<double, 3> neutral{};
  const bool in_calibration = calibration != nullptr && (std::fabs(calibration[0] - 1) > 0.15 || std::fabs(calibration[8] - 1) > 0.15);
  for (int r = 0; r < 3; ++r)
    neutral[r] = in_calibration ? calibration[r * 4] : cm[r * 3] * white[0] + cm[r * 3 + 1] * white[1] + cm[r * 3 + 2] * white[2];
  for (double n : neutral)
    if (!(n > 0.05)) return false;
  // Bradford: colours seen in this light as they look in D50.
  static const Mat3 kBradford = {.8951, .2664, -.1614, -.7502, 1.7135, .0367, .0389, -.0685, 1.0296};
  Mat3 scale{}, balance{};
  for (int r = 0; r < 3; ++r) {
    const double* b = &kBradford[r * 3];
    scale[r * 4] = (b[0] * 0.96422 + b[1] + b[2] * 0.82521) / (b[0] * white[0] + b[1] * white[1] + b[2] * white[2]);
    balance[r * 4] = neutral[r] / neutral[1];
  }
  const Mat3 to_d50 = Mul3(Inv3(kBradford), Mul3(scale, kBradford));
  const Mat3 out = Mul3(balance, Mul3(Inv3(Mul3(kSrgbD50, real)), to_d50));
  for (int i = 0; i < 9; ++i) cm[i] = out[i];
  return true;
}

}  // namespace srp
