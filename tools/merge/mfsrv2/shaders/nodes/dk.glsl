// SPDX-License-Identifier: Apache-2.0
// D122 sharpening of KernelNet (train/pkn.py sharpen) on a strip: Y' = Y + sum lam_k (I - B)^k Y, lam_k >= 0, kept in the 3x3 range of Y +- one noise
// std; the change is added in the colour of a neutral surface (white), so neutral edges stay neutral.
layout(push_constant) uniform P {
    int W, H, y0, rows;           // output image and strip (output pixels)
    int s, dir, QW, qrows;        // scale, blur direction (dk_final: first own row), quads per row, quad rows of the strip
    float sigma, a, b, lamMax;
    float c0, c1, c2, wr0;        // base + slope (mean snr feature - 1) per lam; weights of the frames merged
    float wr1, wr2, whR, whB;     // white: neutral camera colour / its brightness, red and blue (green: whG)
    float whG;
} pc;
int rowL(int t) { return clamp(clamp(t + pc.y0, 0, pc.H - 1) - pc.y0, 0, pc.rows - 1); }      // replicated at the image
