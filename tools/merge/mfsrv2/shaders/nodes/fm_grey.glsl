// SPDX-License-Identifier: Apache-2.0
// D59 at full resolution: the alignment grey of python/mfsrv2/grey.py fir_lowpass (11-tap half-band, mirrored at the image border).
const float HB[6] = float[6](0.5, 0.299140906, 0.0, -0.0534363761, 0.0, 0.0042954701);
const float FIR_NOISE_GAIN = 0.18898005;                            // variance of the grey per unit raw variance
int mirrorFir(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i); }
