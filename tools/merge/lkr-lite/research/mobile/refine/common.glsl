// SPDX-License-Identifier: Apache-2.0
layout(push_constant) uniform Params {
    int w, h, mode;
    float radius;
    int step;
} pc;

int reflect101(int x, int length) {
    int period = 2 * (length - 1);
    int t = abs(x) % period;
    return min(t, period - t);
}

ivec2 reflected(ivec2 p, ivec2 size) {
    return ivec2(reflect101(p.x, size.x), reflect101(p.y, size.y));
}
