// SPDX-License-Identifier: GPL-3.0-or-later
// 8-point transform in one lane's registers, two channels at a time (or whatever CHANNELS says), and the merge window.
//
// Running spectrum: upstream keeps X (four channels, complex) and outputs the real part of its inverse, which is the
// inverse of the Hermitian part H(k) = (X(k) + conj X(-k)) / 2. H01 + i H23 carries all four channels in one RGBA32F
// texel per bin (half the memory and traffic); its inverse is channels 0,1 + i * channels 2,3.
const float EIGHTH = 0.78539816339744831;  // pi / 4

// Forward 8-point transform in place, decimation in frequency; outputs in natural order.
#ifndef CHANNELS
#define CHANNELS vec2
#endif
void fft8(inout CHANNELS r[8], inout CHANNELS i[8]) {
    const float R = 0.70710678118654752;
    CHANNELS ar = r[0] + r[4], ai = i[0] + i[4], br = r[2] + r[6], bi = i[2] + i[6];
    CHANNELS cr = r[1] + r[5], ci = i[1] + i[5], dr = r[3] + r[7], di = i[3] + i[7];
    CHANNELS er = r[0] - r[4], ei = i[0] - i[4], fr = r[2] - r[6], fi = i[2] - i[6];
    CHANNELS gr = r[1] - r[5], gi = i[1] - i[5], hr = r[3] - r[7], hi = i[3] - i[7];
    CHANNELS pr = ar + br, pi = ai + bi, qr = cr + dr, qi = ci + di;
    r[0] = pr + qr; i[0] = pi + qi; r[4] = pr - qr; i[4] = pi - qi;
    pr = ar - br; pi = ai - bi; qr = cr - dr; qi = ci - di;           // times -i
    r[2] = pr + qi; i[2] = pi - qr; r[6] = pr - qi; i[6] = pi + qr;
    pr = er + fi; pi = ei - fr; qr = gr + hi; qi = gi - hr;           // times (1 - i) / sqrt 2
    CHANNELS tr = R * (qr + qi), ti = R * (qi - qr);
    r[1] = pr + tr; i[1] = pi + ti; r[5] = pr - tr; i[5] = pi - ti;
    pr = er - fi; pi = ei + fr; qr = gr - hi; qi = gi + hr;           // times (-1 - i) / sqrt 2
    tr = R * (qi - qr); ti = -R * (qr + qi);
    r[3] = pr + tr; i[3] = pi + ti; r[7] = pr - tr; i[7] = pi - ti;
}
const float WINDOW[8] = float[8](0.038060234, 0.30865828, 0.69134172, 0.96193977, 0.96193977, 0.69134172, 0.30865828, 0.038060234);
