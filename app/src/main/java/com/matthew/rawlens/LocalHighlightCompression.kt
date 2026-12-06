// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Local highlight compression for merged HDR JPEGs (HDR+-style exposure fusion, luma gain only).
 *
 * A bracket merge carries radiance far above the display white (a bulb: ~60x). Exposure is metered
 * as for a normal merge (HDR never darkens the picture), so the global tone curve alone would
 * squeeze that range into the last few code values: a white blob. This pass darkens only the
 * regions that would blow out, locally:
 *
 *  1. Brightness P = max(ACEScg) x 2^exposure (1 = the user's display white), on a 1/4 grid.
 *  2. s = how far the 99.99th percentile exceeds [white]; under 1/4 EV nothing is done.
 *  3. The scene and darker copies (-s, or -s/2 and -s) are fused in a Laplacian pyramid. Weights
 *     penalise over-exposure only and the darker copies carry a low prior, so they win only where
 *     the scene is blown (symmetric Mertens weights darkened 95 % of a test frame).
 *  4. The fused result becomes a log gain (<= 0, >= -s) that fades in from 1 EV under the soft
 *     headroom to the soft headroom: everything darker is untouched.
 *  5. Edge-aware (guided) upsampling to full resolution; RGB is scaled together (chroma kept). A
 *     pixel under the knee start (1 EV below the soft headroom) is never touched and none is darkened
 *     below it: the guided upsampling alone darkened 13 k pixels around the bulb by up to 1.4 EV.
 *
 * Tuned 2026-12-03 on the phone lamp bracket (bulb glass + filament visible, 0.23 % of pixels
 * touched), synthetic bracketed sky scenes (0.6-3 %, skies not flattened) and real normal bursts
 * (133623 / 33TJ / Samsung: 0-0.16 %, at most -0.3 EV).
 */
internal object LocalHighlightCompression {
    data class Result(val excessEv: Double, val minGainEv: Double, val touched: Double)

    private const val SUB = 4
    /** Stand-in display response for the fusion weights only (scene 1.0 -> 0.8); not the output curve. */
    private const val DISPLAY_K = 1.6
    /** Shadow floor (5 % of display white): pyramid residue there must not become large log ratios. */
    private const val FLOOR = 0.05

    private fun disp(y: Double) = 1.0 - exp(-DISPLAY_K * y)
    private fun undisp(f: Double) = -ln(1.0 - f.coerceIn(1e-4, 1 - 1e-4)) / DISPLAY_K
    private fun log2(v: Double) = ln(v) / ln(2.0)

    /**
     * Compresses [rgb] (interleaved camera-linear float RGB, native order, [width] x [height]) in
     * place. [exposureEv] = the develop exposure, in scene-linear ACEScg EV; [softHeadroom] and
     * [white] = the user's highlight soft headroom and headroom. Null = nothing to compress.
     */
    fun apply(
        rgb: ByteBuffer, width: Int, height: Int, cameraToAcescg: DoubleArray,
        exposureEv: Double, softHeadroom: Double, white: Double
    ): Result? {
        require(cameraToAcescg.size == 9)
        val f = rgb.duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer()
        return run(Float3(f), width, height, cameraToAcescg, exposureEv, softHeadroom, white)
    }

    /**
     * Same pass on a scene-linear ACEScg RGBA16F readback (exposure already applied: the
     * single-frame / any-DNG "clipping protection" tail). Alpha is left untouched.
     */
    fun applyHalfRgba(rgba: ByteBuffer, width: Int, height: Int, softHeadroom: Double, white: Double): Result? {
        val h = rgba.duplicate().order(ByteOrder.nativeOrder()).asShortBuffer()
        return run(Half4(h), width, height, doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), 0.0, softHeadroom, white)
    }

    /** Pixel access: channel c of pixel index p (not a byte/element offset). */
    private interface Px { fun get(p: Int, c: Int): Float; fun scale(p: Int, k: Float) }
    private class Float3(val f: java.nio.FloatBuffer) : Px {
        override fun get(p: Int, c: Int) = f.get(p * 3 + c)
        override fun scale(p: Int, k: Float) { val i = p * 3; f.put(i, f.get(i) * k); f.put(i + 1, f.get(i + 1) * k); f.put(i + 2, f.get(i + 2) * k) }
    }
    private class Half4(val h: java.nio.ShortBuffer) : Px {
        override fun get(p: Int, c: Int) = android.util.Half.toFloat(h.get(p * 4 + c))
        override fun scale(p: Int, k: Float) {
            val i = p * 4
            for (c in 0 until 3) h.put(i + c, android.util.Half.toHalf(android.util.Half.toFloat(h.get(i + c)) * k))
        }
    }

    private fun run(
        f: Px, width: Int, height: Int, cameraToAcescg: DoubleArray,
        exposureEv: Double, softHeadroom: Double, white: Double
    ): Result? {
        if (width < SUB * 16 || height < SUB * 16 || !exposureEv.isFinite()) return null
        val m = FloatArray(9) { cameraToAcescg[it].toFloat() }
        val gainExp = 2.0.pow(exposureEv).toFloat()
        val lw = width / SUB
        val lh = height / SUB
        val ps = FloatArray(lw * lh)
        // log2 histogram of P on every second pixel (99.99th percentile), [-16, 16) in 1/64 EV bins
        val bins = 2048
        val hists = java.util.concurrent.ConcurrentLinkedQueue<IntArray>()
        fun peak(i: Int): Float {
            val r = f.get(i, 0); val g = f.get(i, 1); val b = f.get(i, 2)
            val a0 = m[0] * r + m[1] * g + m[2] * b
            val a1 = m[3] * r + m[4] * g + m[5] * b
            val a2 = m[6] * r + m[7] * g + m[8] * b
            val p = max(a0, max(a1, a2)) * gainExp
            return if (p.isFinite() && p > 0f) p else 0f
        }
        ShardWorkers.forEachShard(lh) { y0, y1 ->
            val h = IntArray(bins)
            for (ly in y0 until y1) for (lx in 0 until lw) {
                var sum = 0f
                for (dy in 0 until SUB) {
                    val y = ly * SUB + dy
                    for (dx in 0 until SUB) {
                        val x = lx * SUB + dx
                        val p = peak(y * width + x)
                        sum += p
                        if ((dx or dy) and 1 == 0 && p > 0f) {
                            val bin = ((log2(p.toDouble()) + 16.0) * 64.0).toInt()
                            h[bin.coerceIn(0, bins - 1)]++
                        }
                    }
                }
                ps[ly * lw + lx] = sum / (SUB * SUB)
            }
            hists += h
        }
        val hist = IntArray(bins).also { t -> hists.forEach { h -> for (i in 0 until bins) t[i] += h[i] } }
        val total = hist.sum().toLong()
        if (total == 0L) return null
        var acc = 0L
        var hiBin = bins - 1
        val want = (total * 0.9999).toLong()
        for (i in 0 until bins) { acc += hist[i]; if (acc >= want) { hiBin = i; break } }
        val hi = 2.0.pow((hiBin + 0.5) / 64.0 - 16.0)
        val s = max(0.0, log2(hi / white))
        if (s < 0.25) return null

        // ---- fusion on the 1/4 grid ----
        val n = lw * lh
        val factors = if (s <= 4.0) doubleArrayOf(1.0, 2.0.pow(-s)) else doubleArrayOf(1.0, 2.0.pow(-s / 2), 2.0.pow(-s))
        val levels = max(1, (log2(min(lw, lh).toDouble())).toInt() - 4)
        var fused: Array<FloatArray>? = null
        val wsum = FloatArray(n)
        val fs = Array(factors.size) { k -> FloatArray(n) { disp(ps[it] * factors[k]).toFloat() } }
        val ws = Array(factors.size) { k ->
            val prior = if (k == 0) 1.0 else 0.2
            FloatArray(n) {
                val o = max(fs[k][it] - 0.8f, 0f).toDouble()
                (prior * exp(-o * o / (2 * 0.06 * 0.06)) + 1e-6).toFloat()
            }
        }
        for (i in 0 until n) { var t = 0f; for (k in factors.indices) t += ws[k][i]; wsum[i] = t }
        for (k in factors.indices) {
            for (i in 0 until n) ws[k][i] /= wsum[i]
            val lap = Pyramid.laplacian(fs[k], lw, lh, levels)
            val gau = Pyramid.gaussian(ws[k], lw, lh, levels)
            val part = Array(levels + 1) { l -> FloatArray(lap[l].size) { lap[l][it] * gau[l][it] } }
            fused = fused?.let { a -> Array(levels + 1) { l -> FloatArray(a[l].size) { a[l][it] + part[l][it] } } } ?: part
        }
        val out = Pyramid.collapse(fused!!, lw, lh, levels)
        // ---- log gain on the grid, faded in from 1 EV under the soft headroom ----
        val pb = Pyramid.blur(ps, lw, lh, 1.5f)
        val k0 = log2(softHeadroom / 2)
        val lg = FloatArray(n)
        val guide = FloatArray(n)
        for (i in 0 until n) {
            val p = ps[i].toDouble()
            guide[i] = log2(p + FLOOR).toFloat()
            val t = ((log2(max(pb[i].toDouble(), 1e-6)) - k0) / 1.0).coerceIn(0.0, 1.0)
            val mask = t * t * (3 - 2 * t)
            if (mask <= 0.0) continue
            val target = undisp(out[i].toDouble())
            lg[i] = ((log2(target + FLOOR) - log2(p + FLOOR)).coerceIn(-s, 0.0) * mask).toFloat()
        }
        // ---- guided filter (guide = log brightness), then full resolution ----
        val r = 2
        val eps = 0.05f
        val mI = Pyramid.box(guide, lw, lh, r)
        val mP = Pyramid.box(lg, lw, lh, r)
        val mIP = Pyramid.box(FloatArray(n) { guide[it] * lg[it] }, lw, lh, r)
        val mII = Pyramid.box(FloatArray(n) { guide[it] * guide[it] }, lw, lh, r)
        val a = FloatArray(n) { (mIP[it] - mI[it] * mP[it]) / (mII[it] - mI[it] * mI[it] + eps) }
        val b = FloatArray(n) { mP[it] - a[it] * mI[it] }
        val aa = Pyramid.box(a, lw, lh, r)
        val bb = Pyramid.box(b, lw, lh, r)
        val sF = s.toFloat()
        val kneeF = (softHeadroom / 2).toFloat()
        val touched = java.util.concurrent.atomic.AtomicLong()
        val minGain = java.util.concurrent.atomic.AtomicInteger(java.lang.Float.floatToIntBits(0f))
        ShardWorkers.forEachShard(height) { y0, y1 ->
            var cnt = 0L
            var lo = 0f
            for (y in y0 until y1) {
                val gy = ((y + 0.5f) / SUB - 0.5f).coerceIn(0f, (lh - 1).toFloat())
                val iy = min(gy.toInt(), lh - 2).coerceAtLeast(0)
                val fy = gy - iy
                for (x in 0 until width) {
                    val gx = ((x + 0.5f) / SUB - 0.5f).coerceIn(0f, (lw - 1).toFloat())
                    val ix = min(gx.toInt(), lw - 2).coerceAtLeast(0)
                    val fx = gx - ix
                    val i00 = iy * lw + ix
                    val av = (aa[i00] * (1 - fx) + aa[i00 + 1] * fx) * (1 - fy) + (aa[i00 + lw] * (1 - fx) + aa[i00 + lw + 1] * fx) * fy
                    val bv = (bb[i00] * (1 - fx) + bb[i00 + 1] * fx) * (1 - fy) + (bb[i00 + lw] * (1 - fx) + bb[i00 + lw + 1] * fx) * fy
                    if (av == 0f && bv >= 0f) continue
                    val i = y * width + x
                    val p = peak(i)
                    if (p <= kneeF) continue                      // below the knee start: never touched (no halos)
                    val l = (log2(p.toDouble() + FLOOR)).toFloat()
                    // never darker than the knee start: brighter pixels cannot drop under darker neighbours
                    val floor = (log2(kneeF.toDouble()) - log2(p.toDouble())).toFloat()
                    val g = max(av * l + bv, floor).coerceIn(-sF, 0f)
                    if (g >= 0f) continue
                    if (g < -0.1f) cnt++
                    if (g < lo) lo = g
                    val k = 2.0.pow(g.toDouble()).toFloat()
                    f.scale(i, k)
                }
            }
            touched.addAndGet(cnt)
            while (true) {
                val cur = minGain.get()
                if (lo >= java.lang.Float.intBitsToFloat(cur) || minGain.compareAndSet(cur, java.lang.Float.floatToIntBits(lo))) break
            }
        }
        return Result(s, java.lang.Float.intBitsToFloat(minGain.get()).toDouble(),
            touched.get().toDouble() / (width.toLong() * height))
    }

    /** Small float-plane helpers on a w x h grid (clamped borders). */
    internal object Pyramid {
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
}
