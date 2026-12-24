// SPDX-License-Identifier: Apache-2.0
float rawAt(int x, int y) {                              // reference RAW, normalised; strip coordinates, clamped keeping the colour
    x = x < 0 ? x + 2 : x >= pc.W ? x - 2 : x, y = y < 0 ? y + 2 : y >= pc.rows ? y - 2 : y;
    int i = y * pc.W + x;
    return (float((raw[i >> 1] >> ((i & 1) * 16)) & 0xffffu) - pc.black) / (pc.white - pc.black);
}
