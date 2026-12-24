// SPDX-License-Identifier: Apache-2.0
// D92 scene-change gate (python/mfsrv2/scene_gate.py) on a strip of output rows y0 .. y0 + rows (1x only; y0 even, rows even).
// D92b layout: sg_h (even columns), sg_v (even grid: amplitudes + features), sg_pool (pool 2), sg_in / sg_body / sg_out (network grid),
// sg_apply (full resolution; up_even of the gate and of the amplitudes).
layout(push_constant) uniform P {
    int W, H, y0, rows, layer, frames, pool, pad1;      // D92b: pool = network grid / even grid (1 or 2); y0, rows multiples of 2 pool
    float a, b, black, white;                            // green noise model; reference RAW levels (scalar black, as the Python)
} pc;
const float SG_SIG = 1.5;                                // scene_gate.SIG
const int SG_R = 6;                                      // scipy gaussian_filter radius int(4 sigma + 0.5)
const int SG_IN = 14, SG_HID = 12, SG_HEADS = 4;         // weights layout, see scene_gate.export_bin
const int W_MU = 0, W_SD = 14, W_IN = 28, W_INB = 196, W_BODY = 208, W_BODY_STEP = 1308, W_OUT = 5440, W_OUTB = 5488;
int reflectI(int i, int n) { return i < 0 ? -i - 1 : (i >= n ? 2 * n - i - 1 : i); }      // scipy "reflect"
int absRow(int t) { return reflectI(t + pc.y0, pc.H); }                                    // image row of strip row t (mirrored)
int rowOf(int t) { return clamp(absRow(t) - pc.y0, 0, pc.rows - 1); }                     // texture row of strip row t
float sgn(int v) { return (v & 1) != 0 ? -1.0 : 1.0; }
float lum(vec3 c) { return 0.25 * c.r + 0.5 * c.g + 0.25 * c.b; }
float gw(int k) { return exp(-0.5 * float(k * k) / (SG_SIG * SG_SIG)); }
float gnorm() { float n = 0.0; for (int k = -SG_R; k <= SG_R; ++k) n += gw(k); return n; }
// even grid (sample at pixel 2 i): QW x QH in the image, QR rows in the strip; network grid: pool x coarser
int QW() { return pc.W / 2; }
int QH() { return pc.H / 2; }
int QR() { return pc.rows / 2; }
int NW() { return (QW() + pc.pool - 1) / pc.pool; }                        // rounded up: the last block repeats the edge
int NH() { return (QH() + pc.pool - 1) / pc.pool; }
int NR() { return (QR() + pc.pool - 1) / pc.pool; }
int NY0() { return pc.y0 / (2 * pc.pool); }
// scene_gate.up_even along one axis: samples at f i, n of them; x the full-resolution coordinate
void upEven(int x, int f, int n, out int i0, out int i1, out float fr) {
    i0 = min(x / f, n - 1), i1 = min(i0 + 1, n - 1);
    fr = i0 + 1 <= n - 1 ? float(x - f * i0) / float(f) : 0.0;
}
