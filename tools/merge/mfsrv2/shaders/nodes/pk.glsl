// SPDX-License-Identifier: Apache-2.0
// D122 KernelNet passes (gen_pk.py, src/main/cpp/tools/pk_vk.hpp). in / out: the level read and the level written; Y0 = first global row of a strip.
layout(push_constant) uniform P {
    int inW, inH, inY0, inRows;     // inH: rows of the whole level (zero padding there, as torch); inRows: rows the texture holds
    int outW, outRows, outY0, stride;
    int residual, keep0, keep1, pad;   // pk_out: share of the change x 1000, log of the widest kernel x 1000; keep: global rows of M and U this strip owns
} pk;
bool tap(ivec2 o, int dx, int dy, out ivec2 u) {
    int gy = (o.y + pk.outY0) * pk.stride + dy;
    u = ivec2(o.x * pk.stride + dx, clamp(gy - pk.inY0, 0, pk.inRows - 1));
    return u.x >= 0 && u.x < pk.inW && gy >= 0 && gy < pk.inH;
}
