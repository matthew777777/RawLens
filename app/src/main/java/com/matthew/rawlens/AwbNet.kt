// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import java.util.Calendar
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Learned auto white balance for frames whose HAL gives none (tools/models/awb-net).
 *
 * The idea follows time-aware AWB (Afifi et al., ICCV 2025): a tiny network on
 * log-chroma histograms plus capture metadata (EV100, local time of day and
 * year). Code, training data and weights are our own: labels are the user's
 * darktable white balance, measured by darktable itself, plus relighting.
 *
 * Canonical space: camera RGB -> XYZ (inverse daylight ColorMatrix) -> linear
 * sRGB, scaled so a D65 light is (1, 1, 1) for every sensor. Inputs:
 *  - 64-cell (long side) grid of 2x2-quad means; a cell with any site above
 *    [CLIP] is clipped;
 *  - channel 0: cell chroma histogram, channel 1: gradient chroma (gray-edge),
 *    32x32 bins of u = ln G/R, v = ln G/B, area-normalised then square-rooted;
 *  - meta (12): EV100/10, hour and day of year (sin/cos), flash, the camera's
 *    own AWB (unused here: this path runs only without one), each with a flag.
 * Output: light (u, v) as an offset from the histogram mean, plus log variance.
 * Keep in step with tools/models/awb-net/features.py, model.py, dng_io.cells_from_mosaic.
 */
internal object AwbNet {
    private const val BINS = 32
    private const val U_LO = -1.5
    private const val U_HI = 0.7
    private const val V_LO = -0.8
    private const val V_HI = 2.8
    private const val NOISE_KNEE = 2e-3
    private const val GRID = 64
    private const val CLIP = 0.95
    private const val N_META = 12
    /** Quads sampled per block side on full-resolution frames (evenly strided). */
    private const val MAX_QUADS = 6

    /** Settings > Learned white balance; off = the hand-tuned posterior. */
    @Volatile var enabled = true
    const val KEY_ENABLED = "learned_white_balance"

    // XYZ (D65 white) -> linear sRGB
    private val S = doubleArrayOf(
        3.2404542, -1.5371385, -0.4985314,
        -0.9692660, 1.8760108, 0.0415560,
        0.0556434, -0.2040259, 1.0572252)
    private val D65 = Vec3(0.95047, 1.0, 1.08883)

    private class Weights(private val f: FloatArray) {
        var o = 0
        fun take(n: Int) = f.copyOfRange(o, o + n).also { o += n }
        val c1w = take(8 * 2 * 9); val c1b = take(8)
        val c2w = take(16 * 8 * 9); val c2b = take(16)
        val c3w = take(16 * 16 * 9); val c3b = take(16)
        val d1w = take(24 * (256 + N_META)); val d1b = take(24)
        val d2w = take(3 * 24); val d2b = take(3)
        init { require(o == f.size) { "AWB weights size ${f.size}, used $o" } }
    }

    private val weights: Weights by lazy {
        val bytes = Base64.getDecoder().decode(AwbNetWeights.BASE64)
        require(String(bytes, 0, 4) == "AWB1")
        val buf = ByteBuffer.wrap(bytes, 4, bytes.size - 4).order(ByteOrder.LITTLE_ENDIAN)
        Weights(FloatArray((bytes.size - 4) / 4) { buf.float })
    }

    /** Row-major camera -> canonical, rows scaled so the camera's D65 neutral maps to (1, 1, 1). */
    internal fun cameraToCanonical(xyzToCamera: Matrix3): Matrix3? {
        val inv = xyzToCamera.inverseOrNull() ?: return null
        val m = Matrix3(S) * inv
        val g = m * (xyzToCamera * D65)
        if (!g.isFinite() || g.x <= 0 || g.y <= 0 || g.z <= 0) return null
        val v = m.values()
        val d = doubleArrayOf(g.x, g.y, g.z)
        return Matrix3(DoubleArray(9) { v[it] / d[it / 3] })
    }

    class Cells(val gx: Int, val gy: Int, val rgb: DoubleArray, val clipped: BooleanArray)

    /**
     * Cell grid of a RAW16 plane (Camera2 CFA code, black per 2x2 position),
     * as dng_io.cells_from_mosaic with max_quads = [maxQuads].
     */
    fun cells(buffer: ByteBuffer, rowStride: Int, width: Int, height: Int, cfa: Int,
              black: FloatArray, white: Float, maxQuads: Int = MAX_QUADS): Cells? {
        val pattern = runCatching { BayerPattern.fromCamera2(cfa) }.getOrNull() ?: return null
        val color = IntArray(4) { pattern.colorOrdinalAt(it and 1, it shr 1) }
        val hh = height / 2
        val ww = width / 2
        if (hh < 8 || ww < 8) return null
        val gx: Int
        val gy: Int
        if (ww >= hh) { gx = GRID; gy = max(8, round(gx.toDouble() * hh / ww).toInt()) }
        else { gy = GRID; gx = max(8, round(GRID.toDouble() * ww / hh).toInt()) }
        val by = hh / gy
        val bx = ww / gx
        if (by < 1 || bx < 1) return null
        val sy = max(1, by / maxQuads)
        val sx = max(1, bx / maxQuads)
        val range = FloatArray(4) { white - black[it] }
        if (range.any { it <= 1f }) return null
        val rgb = DoubleArray(gx * gy * 3)
        val clipped = BooleanArray(gx * gy)
        val lastReadable = buffer.limit() - 2L
        for (cy in 0 until gy) for (cx in 0 until gx) {
            var r = 0.0; var g = 0.0; var b = 0.0; var n = 0
            var clip = false
            var qy = 0
            while (qy < by) {
                var qx = 0
                while (qx < bx) {
                    val y0 = (cy * by + qy) * 2
                    val x0 = (cx * bx + qx) * 2
                    if ((y0 + 1).toLong() * rowStride + (x0 + 1).toLong() * 2 > lastReadable) return null
                    for (i in 0..3) {
                        val off = (y0 + (i shr 1)) * rowStride + (x0 + (i and 1)) * 2
                        val code = buffer.getShort(off).toInt() and 0xffff
                        val v = (code - black[i]).toDouble() / range[i]
                        if (v > CLIP) clip = true
                        when (color[i]) { 0 -> r += v; 1 -> g += v / 2; else -> b += v }
                    }
                    n++
                    qx += sx
                }
                qy += sy
            }
            val k = cy * gx + cx
            rgb[k * 3] = r / n; rgb[k * 3 + 1] = g / n; rgb[k * 3 + 2] = b / n
            clipped[k] = clip
        }
        return Cells(gx, gy, rgb, clipped)
    }

    private fun bin(x: Double, lo: Double, hi: Double): Int {
        if (x < lo || x > hi || !x.isFinite()) return -1
        if (x == hi) return BINS - 1
        return floor((x - lo) / ((hi - lo) / BINS)).toInt().coerceIn(0, BINS - 1)
    }

    private fun addTo(h: DoubleArray, base: Int, r: Double, g: Double, b: Double, w: Double) {
        val iu = bin(ln(g / r), U_LO, U_HI)
        val iv = bin(ln(g / b), V_LO, V_HI)
        if (iu >= 0 && iv >= 0) h[base + iu * BINS + iv] += w
    }

    private fun normaliseSqrt(h: DoubleArray, base: Int) {
        var s = 0.0
        for (i in 0 until BINS * BINS) s += h[base + i]
        for (i in 0 until BINS * BINS) h[base + i] = if (s > 0) sqrt(h[base + i] / s) else 0.0
    }

    /** 2 x 32 x 32 histograms (u rows, v columns) of canonical cells, as features.histograms. */
    fun histograms(c: Cells, toCanonical: Matrix3): DoubleArray {
        val m = toCanonical.values()
        val n = c.gx * c.gy
        val canon = DoubleArray(n * 3)
        val ok = BooleanArray(n)
        for (k in 0 until n) {
            val r = c.rgb[k * 3]; val g = c.rgb[k * 3 + 1]; val b = c.rgb[k * 3 + 2]
            for (row in 0..2) canon[k * 3 + row] = m[row * 3] * r + m[row * 3 + 1] * g + m[row * 3 + 2] * b
            ok[k] = !c.clipped[k] && canon[k * 3] > 0 && canon[k * 3 + 1] > 0 && canon[k * 3 + 2] > 0
        }
        val h = DoubleArray(2 * BINS * BINS)
        for (k in 0 until n) if (ok[k]) {
            val y = canon[k * 3 + 1]
            addTo(h, 0, canon[k * 3], y, canon[k * 3 + 2], y / (y + NOISE_KNEE))
        }
        val base = BINS * BINS
        fun edge(a: Int, b: Int) {
            if (!ok[a] || !ok[b]) return
            val dr = kotlin.math.abs(canon[a * 3] - canon[b * 3])
            val dg = kotlin.math.abs(canon[a * 3 + 1] - canon[b * 3 + 1])
            val db = kotlin.math.abs(canon[a * 3 + 2] - canon[b * 3 + 2])
            if (dr <= 0 || dg <= 0 || db <= 0) return
            addTo(h, base, dr, dg, db, dr + dg + db)
        }
        // Same order as numpy: all horizontal pairs, then all vertical (order only affects float sums).
        for (y in 0 until c.gy) for (x in 0 until c.gx - 1) edge(y * c.gx + x, y * c.gx + x + 1)
        for (y in 0 until c.gy - 1) for (x in 0 until c.gx) edge(y * c.gx + x, (y + 1) * c.gx + x)
        normaliseSqrt(h, 0)
        normaliseSqrt(h, base)
        return h
    }

    fun meta(ev100: Double?, hour: Double?, dayOfYear: Double?, flash: Boolean?): DoubleArray {
        val m = DoubleArray(N_META)
        if (ev100 != null && ev100.isFinite()) { m[0] = ev100 / 10; m[1] = 1.0 }
        if (hour != null && hour.isFinite()) {
            val a = 2 * PI * hour / 24
            m[2] = sin(a); m[3] = cos(a); m[4] = 1.0
        }
        if (dayOfYear != null && dayOfYear.isFinite()) {
            val a = 2 * PI * dayOfYear / 365.25
            m[5] = sin(a); m[6] = cos(a)
        }
        if (flash != null) { m[7] = if (flash) 1.0 else 0.0; m[8] = 1.0 }
        return m
    }

    private fun silu(x: Double) = x / (1 + exp(-x))

    private fun convSiluPool(x: DoubleArray, cin: Int, size: Int, w: FloatArray, b: FloatArray, cout: Int): DoubleArray {
        val conv = DoubleArray(cout * size * size)
        for (o in 0 until cout) for (y in 0 until size) for (xx in 0 until size) {
            var acc = b[o].toDouble()
            for (i in 0 until cin) for (ky in 0..2) {
                val sy = y + ky - 1
                if (sy < 0 || sy >= size) continue
                for (kx in 0..2) {
                    val sx = xx + kx - 1
                    if (sx < 0 || sx >= size) continue
                    acc += w[((o * cin + i) * 3 + ky) * 3 + kx] * x[(i * size + sy) * size + sx]
                }
            }
            conv[(o * size + y) * size + xx] = silu(acc)
        }
        val half = size / 2
        return DoubleArray(cout * half * half) { idx ->
            val o = idx / (half * half)
            val y = (idx / half) % half
            val xx = idx % half
            maxOf(maxOf(conv[(o * size + 2 * y) * size + 2 * xx], conv[(o * size + 2 * y) * size + 2 * xx + 1]),
                maxOf(conv[(o * size + 2 * y + 1) * size + 2 * xx], conv[(o * size + 2 * y + 1) * size + 2 * xx + 1]))
        }
    }

    /** Network output: light (u, v) in canonical log chroma and log variance. */
    fun predict(hist: DoubleArray, meta: DoubleArray): DoubleArray {
        val w = weights
        var x = convSiluPool(hist, 2, 32, w.c1w, w.c1b, 8)
        x = convSiluPool(x, 8, 16, w.c2w, w.c2b, 16)
        x = convSiluPool(x, 16, 8, w.c3w, w.c3b, 16)
        val inp = x + meta
        val hid = DoubleArray(24) { j ->
            var acc = w.d1b[j].toDouble()
            for (i in inp.indices) acc += w.d1w[j * inp.size + i] * inp[i]
            silu(acc)
        }
        val o = DoubleArray(3) { j ->
            var acc = w.d2b[j].toDouble()
            for (i in 0 until 24) acc += w.d2w[j * 24 + i] * hid[i]
            acc
        }
        var s = 0.0; var su = 0.0; var sv = 0.0
        for (iu in 0 until BINS) for (iv in 0 until BINS) {
            val a = hist[iu * BINS + iv] * hist[iu * BINS + iv]
            s += a
            su += a * (U_LO + (iu + 0.5) * (U_HI - U_LO) / BINS)
            sv += a * (V_LO + (iv + 0.5) * (V_HI - V_LO) / BINS)
        }
        s = max(s, 1e-8)
        val f = meta[11]
        return doubleArrayOf(su / s * (1 - f) + meta[9] * f + o[0], sv / s * (1 - f) + meta[10] * f + o[1], o[2])
    }

    /** Camera-space neutral (G = 1) for canonical light (u, v). */
    fun neutral(u: Double, v: Double, toCanonical: Matrix3): DoubleArray? {
        val inv = toCanonical.inverseOrNull() ?: return null
        val n = inv * Vec3(exp(-u), 1.0, exp(-v))
        if (!n.isFinite() || n.x <= 0 || n.y <= 0 || n.z <= 0) return null
        return doubleArrayOf(n.x / n.y, 1.0, n.z / n.y)
    }

    /**
     * Neutral estimate for a RAW16 frame without HAL AWB. [timeMillis] is the
     * capture wall clock (local hour / day of year feed the network).
     */
    fun estimate(buffer: ByteBuffer, rowStride: Int, width: Int, height: Int, cfa: Int, black: FloatArray,
                 white: Float, xyzToCameraD65: Matrix3, ev100: Double?, timeMillis: Long?): RawWhiteBalanceFallback.Estimate? {
        val toCanonical = cameraToCanonical(xyzToCameraD65) ?: return null
        val c = cells(buffer, rowStride, width, height, cfa, black, white) ?: return null
        val hist = histograms(c, toCanonical)
        if (hist.sum() <= 0.0) return null
        val cal = timeMillis?.let { Calendar.getInstance().apply { timeInMillis = it } }
        val hour = cal?.let { it.get(Calendar.HOUR_OF_DAY) + it.get(Calendar.MINUTE) / 60.0 }
        val doy = cal?.get(Calendar.DAY_OF_YEAR)?.toDouble()
        val out = predict(hist, meta(ev100, hour, doy, null))
        val n = neutral(out[0], out[1], toCanonical) ?: return null
        // Tracker measurement variance is 0.02^2 / confidence: match the net's own variance.
        val confidence = (0.02 * 0.02 / exp(out[2].coerceIn(-12.0, 4.0))).coerceIn(0.05, 1.0)
        return RawWhiteBalanceFallback.Estimate(n, confidence)
    }
}
