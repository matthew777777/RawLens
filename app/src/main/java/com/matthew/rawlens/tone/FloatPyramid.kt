// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/** Small float-plane helpers on a w x h grid (clamped borders). */
internal object FloatPyramid {
    fun blur(src: FloatArray, w: Int, h: Int, sigma: Float): FloatArray {
        val rad = kotlin.math.ceil(3 * sigma).toInt()
        val k = FloatArray(2 * rad + 1) { exp(-((it - rad) * (it - rad)) / (2.0 * sigma * sigma)).toFloat() }
        val ks = k.sum(); for (i in k.indices) k[i] /= ks
        val tmp = FloatArray(w * h)
        val out = FloatArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            var a = 0f
            for (j in -rad..rad) a += k[j + rad] * src[y * w + (x + j).coerceIn(0, w - 1)]
            tmp[y * w + x] = a
        }
        for (y in 0 until h) for (x in 0 until w) {
            var a = 0f
            for (j in -rad..rad) a += k[j + rad] * tmp[(y + j).coerceIn(0, h - 1) * w + x]
            out[y * w + x] = a
        }
        return out
    }

    private fun dims(w: Int, h: Int, levels: Int): List<Pair<Int, Int>> {
        val d = ArrayList<Pair<Int, Int>>()
        var cw = w; var ch = h
        d += cw to ch
        repeat(levels) { cw = (cw + 1) / 2; ch = (ch + 1) / 2; d += cw to ch }
        return d
    }

    private fun down(src: FloatArray, w: Int, h: Int): FloatArray {
        val b = blur(src, w, h, 1f)
        val nw = (w + 1) / 2; val nh = (h + 1) / 2
        return FloatArray(nw * nh) { b[(it / nw) * 2 * w + (it % nw) * 2] }
    }

    /** Bilinear, corners aligned. */
    fun up(src: FloatArray, sw: Int, sh: Int, dw: Int, dh: Int): FloatArray {
        val out = FloatArray(dw * dh)
        val sx = if (dw > 1) (sw - 1).toFloat() / (dw - 1) else 0f
        val sy = if (dh > 1) (sh - 1).toFloat() / (dh - 1) else 0f
        for (y in 0 until dh) {
            val gy = y * sy; val iy = min(gy.toInt(), max(sh - 2, 0)); val fy = if (sh > 1) gy - iy else 0f
            val iy1 = min(iy + 1, sh - 1)
            for (x in 0 until dw) {
                val gx = x * sx; val ix = min(gx.toInt(), max(sw - 2, 0)); val fx = if (sw > 1) gx - ix else 0f
                val ix1 = min(ix + 1, sw - 1)
                out[y * dw + x] = (src[iy * sw + ix] * (1 - fx) + src[iy * sw + ix1] * fx) * (1 - fy) +
                    (src[iy1 * sw + ix] * (1 - fx) + src[iy1 * sw + ix1] * fx) * fy
            }
        }
        return out
    }

    fun gaussian(src: FloatArray, w: Int, h: Int, levels: Int): Array<FloatArray> {
        val d = dims(w, h, levels)
        val g = arrayOfNulls<FloatArray>(levels + 1)
        g[0] = src
        for (l in 1..levels) g[l] = down(g[l - 1]!!, d[l - 1].first, d[l - 1].second)
        return Array(levels + 1) { g[it]!! }
    }

    fun laplacian(src: FloatArray, w: Int, h: Int, levels: Int): Array<FloatArray> {
        val d = dims(w, h, levels)
        val g = gaussian(src, w, h, levels)
        return Array(levels + 1) { l ->
            if (l == levels) g[l] else {
                val u = up(g[l + 1], d[l + 1].first, d[l + 1].second, d[l].first, d[l].second)
                FloatArray(g[l].size) { g[l][it] - u[it] }
            }
        }
    }

    fun collapse(pyr: Array<FloatArray>, w: Int, h: Int, levels: Int): FloatArray {
        val d = dims(w, h, levels)
        var cur = pyr[levels]
        for (l in levels - 1 downTo 0) {
            val u = up(cur, d[l + 1].first, d[l + 1].second, d[l].first, d[l].second)
            cur = FloatArray(u.size) { u[it] + pyr[l][it] }
        }
        return cur
    }

    /** Mean over a (2r+1)^2 window, clamped borders (running sums). */
    fun box(src: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val tmp = FloatArray(w * h)
        val out = FloatArray(w * h)
        val n = (2 * r + 1).toFloat()
        for (y in 0 until h) {
            var acc = 0f
            for (j in -r..r) acc += src[y * w + j.coerceIn(0, w - 1)]
            for (x in 0 until w) {
                tmp[y * w + x] = acc / n
                acc += src[y * w + (x + r + 1).coerceAtMost(w - 1)] - src[y * w + (x - r).coerceAtLeast(0)]
            }
        }
        for (x in 0 until w) {
            var acc = 0f
            for (j in -r..r) acc += tmp[j.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) {
                out[y * w + x] = acc / n
                acc += tmp[(y + r + 1).coerceAtMost(h - 1) * w + x] - tmp[(y - r).coerceAtLeast(0) * w + x]
            }
        }
        return out
    }
}
