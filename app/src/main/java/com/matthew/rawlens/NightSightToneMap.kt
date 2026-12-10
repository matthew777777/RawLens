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
import kotlin.math.sqrt

/**
 * Night Sight tone mapping (Liba et al. 2019, Sec. 5), NIGHT mode behind a
 * setting (off by default).
 *
 * HDR+ splits the tonal range into a synthetic short ("highlights") and long
 * ("shadows") exposure and fuses them (Mertens exposure fusion). Night Sight
 * puts extra gain on both as the scene gets darker:
 *
 *   A_s = 2.2^(1 - clamp((log E_v - L_min) / (L_max - L_min)))        (Eq. 15)
 *   A_h = 1 + 0.2 (A_s - 1)(1 - D)                                     (Eq. 16)
 *
 * with L_max / L_min the logs of 200 lux / 0.1 lux (the log base cancels in
 * the ratio) and D the normalised dynamic range of the scene. Also:
 *  - saturation raised "in inverse proportion to the log-lux level of the
 *    scene up to 20%": 1 + 0.2 (1 - t), t the clamped ratio of Eq. 15;
 *  - vignetting "in scenes darker than 5 lux, gradually increasing in darker
 *    scenes": strength ln(5 / E) / ln(5 / 0.1), full at 0.1 lux;
 *  - shadows kept near black: gains are multiplicative and the log gain is
 *    measured over a 1 % display floor, so the darkest regions stay dark.
 *
 * Here the develop exposure is HDR+'s short exposure and the long one is it
 * x [HDRPLUS_LONG_GAIN]; their Mertens weights (well-exposedness, sigma 0.2,
 * on a display stand-in) say which regions are "shadows" and which are
 * "highlights". Night Sight's gains ride on the two: the image x A_h and the
 * image x A_s are fused with those weights in a Laplacian pyramid on a 1/8
 * grid, turned into a log gain in [log A_h, log A_s], refined by a guided
 * filter on the 1/4 log brightness and upsampled edge-aware to full size
 * (fast guided filter, as [LocalHighlightCompression]). Cost: one read of
 * half the rows for the 1/4 grid, one read + write of every row at the end
 * (row bulk access, LUT half decode, polynomial log2 / exp2). Our choices where the paper
 * gives no number: D = log2(p99.9 / p50) of the luminance over 10 stops (the
 * paper's reference "10-bit signal"), the 1 % display floor of the log gain,
 * vignetting up to [VIGNETTE_EV] at the corners (radial r^2).
 */
internal object NightSightToneMap {
    const val L_MAX_LUX = 200.0
    const val L_MIN_LUX = 0.1
    const val SHADOW_PEAK = 2.2
    const val HIGHLIGHT_SHARE = 0.2
    const val SATURATION_PEAK = 0.2
    const val VIGNETTE_LUX = 5.0
    /** Corner darkening at full vignette strength (EV); the paper gives no value. */
    const val VIGNETTE_EV = 1.0
    /** D normaliser: a 10-bit signal (paper Sec. 6.1) spans ~10 stops. */
    const val DR_STOPS = 10.0
    /** Long / short synthetic exposure ratio (open HDR+ reference tone map, compression 3.8). */
    const val HDRPLUS_LONG_GAIN = 3.8
    private const val SUB = 4
    private const val HIST_BINS = 2048
    private const val HIST_MIN_EV = -24.0
    private const val HIST_PER_EV = 64.0
    private const val DISPLAY_K = 1.6
    /** Log gains are measured over this display floor: the darkest regions stay near black. */
    private const val FLOOR = 0.01
    private const val MERTENS_SIGMA = 0.2
    // ACEScg (AP1) luminance
    private const val YR = 0.2722287f
    private const val YG = 0.6740818f
    private const val YB = 0.0536895f

    data class Params(val shadowGain: Double, val highlightGain: Double, val saturation: Double, val vignette: Double, val dynamicRange: Double)
    data class Result(val params: Params, val meanGainEv: Double)

    /** Clamped log-lux position of Eq. 15 (0 at 0.1 lux, 1 at 200 lux). */
    fun luxPosition(lux: Double): Double =
        ((ln(lux) - ln(L_MIN_LUX)) / (ln(L_MAX_LUX) - ln(L_MIN_LUX))).coerceIn(0.0, 1.0)

    fun shadowGain(lux: Double): Double = SHADOW_PEAK.pow(1.0 - luxPosition(lux))

    fun highlightGain(shadowGain: Double, dynamicRange: Double): Double =
        1.0 + HIGHLIGHT_SHARE * (shadowGain - 1.0) * (1.0 - dynamicRange.coerceIn(0.0, 1.0))

    fun saturation(lux: Double): Double = 1.0 + SATURATION_PEAK * (1.0 - luxPosition(lux))

    fun vignetteStrength(lux: Double): Double =
        if (lux >= VIGNETTE_LUX) 0.0 else (ln(VIGNETTE_LUX / lux) / ln(VIGNETTE_LUX / L_MIN_LUX)).coerceIn(0.0, 1.0)

    /** Scene-linear ACEScg RGBA16F readback with the exposure applied (every RAW->JPEG path). */
    fun applyHalfRgba(rgba: ByteBuffer, width: Int, height: Int, lux: Double): Result? {
        val h = rgba.duplicate().order(ByteOrder.nativeOrder()).asShortBuffer()
        return run(HalfRows(h, width), width, height, lux)
    }

    /** Row access: RGB of row y as 3 x width floats (one virtual call per row, not per pixel). */
    internal interface Rows { fun read(y: Int, out: FloatArray); fun write(y: Int, rgb: FloatArray) }

    private class HalfRows(private val h: java.nio.ShortBuffer, private val width: Int) : Rows {
        /** Per thread: the raw row last read (alpha is kept from it) and its index. */
        private class Scratch(val t: ShortArray, var y: Int = -1)
        private val tmp = ThreadLocal.withInitial { Scratch(ShortArray(width * 4)) }
        override fun read(y: Int, out: FloatArray) {
            val sc = tmp.get(); val t = sc.t; sc.y = y
            h.duplicate().also { it.position(y * width * 4) }.get(t, 0, width * 4)
            for (x in 0 until width) {
                out[x * 3] = HALF[t[x * 4].toInt() and 0xffff]
                out[x * 3 + 1] = HALF[t[x * 4 + 1].toInt() and 0xffff]
                out[x * 3 + 2] = HALF[t[x * 4 + 2].toInt() and 0xffff]
            }
        }
        override fun write(y: Int, rgb: FloatArray) {
            val sc = tmp.get(); val t = sc.t
            if (sc.y != y) h.duplicate().also { it.position(y * width * 4) }.get(t, 0, width * 4)
            for (x in 0 until width) {
                t[x * 4] = toHalf(rgb[x * 3]); t[x * 4 + 1] = toHalf(rgb[x * 3 + 1]); t[x * 4 + 2] = toHalf(rgb[x * 3 + 2])
            }
            h.duplicate().also { it.position(y * width * 4) }.put(t, 0, width * 4)
        }
    }

    /** IEEE half -> float for every bit pattern (256 KB, built once). */
    private val HALF: FloatArray by lazy { FloatArray(65536) { halfToFloat(it) } }

    private fun halfToFloat(h: Int): Float {
        val sign = (h ushr 15) and 1
        val exp = (h ushr 10) and 0x1f
        val man = h and 0x3ff
        val v = when (exp) {
            0 -> man * 2.0.pow(-24)
            31 -> if (man == 0) Double.POSITIVE_INFINITY else Double.NaN
            else -> (1.0 + man / 1024.0) * 2.0.pow(exp - 15)
        }
        return (if (sign == 1) -v else v).toFloat()
    }

    /** Float -> half, round to nearest even; NaN stays NaN, overflow goes to infinity. */
    internal fun toHalf(f: Float): Short {
        val bits = java.lang.Float.floatToRawIntBits(f)
        val sign = (bits ushr 16) and 0x8000
        val abs = bits and 0x7fffffff
        // Fast path, normal halves (2^-14 .. 65504): round to nearest even in one add; a
        // mantissa carry rolls into the exponent by itself.
        if (abs in 0x38800000 until 0x477fe000) {
            val r = abs + 0xfff + ((abs ushr 13) and 1)
            return (sign or ((r ushr 13) - (112 shl 10))).toShort()
        }
        val exp = (bits ushr 23) and 0xff
        var man = bits and 0x7fffff
        if (exp == 0xff) return (sign or 0x7c00 or (if (man != 0) 0x200 else 0)).toShort()
        val e = exp - 127 + 15
        if (e >= 31) return (sign or 0x7c00).toShort()
        if (e <= 0) {
            if (e < -10) return sign.toShort()
            man = man or 0x800000
            val shift = 14 - e
            var hm = man ushr shift
            val rem = man and ((1 shl shift) - 1)
            val half = 1 shl (shift - 1)
            if (rem > half || (rem == half && (hm and 1) == 1)) hm++
            return (sign or hm).toShort()
        }
        var hm = man ushr 13
        val rem = man and 0x1fff
        var he = e
        if (rem > 0x1000 || (rem == 0x1000 && (hm and 1) == 1)) {
            hm++
            if (hm == 0x400) { hm = 0; he++; if (he >= 31) return (sign or 0x7c00).toShort() }
        }
        return (sign or (he shl 10) or hm).toShort()
    }

    /** log2 for x > 0 (|error| < 2e-6): exponent bits + a Chebyshev-fitted mantissa polynomial. */
    private fun fastLog2(x: Float): Float {
        val bits = java.lang.Float.floatToRawIntBits(x)
        val e = ((bits ushr 23) and 0xff) - 127
        val m = java.lang.Float.intBitsToFloat((bits and 0x7fffff) or 0x3f800000) - 1f
        val p = m * (1.44269298f + m * (-0.721144092f + m * (0.477496364f + m * (-0.338377198f +
            m * (0.213943212f + m * (-0.0946268097f + m * 0.02001665f))))))
        return e + p
    }

    /** 2^x for |x| < 100 (relative error < 1e-6). */
    private fun fastExp2(x: Float): Float {
        val t = x.toInt()
        val fl = if (x < t) t - 1 else t
        val f = x - fl
        val p = 1f + f * (0.693147568f + f * (0.240207194f + f * (0.0556570544f + f * (0.0091993876f + f * 0.00178836874f))))
        return java.lang.Float.intBitsToFloat(java.lang.Float.floatToRawIntBits(p) + (fl shl 23))
    }

    private fun disp(y: Double) = 1.0 - exp(-DISPLAY_K * y)
    private fun undisp(f: Double) = -ln(1.0 - f.coerceIn(1e-4, 1 - 1e-4)) / DISPLAY_K
    private fun log2(v: Double) = ln(v) / ln(2.0)

    internal fun run(px: Rows, width: Int, height: Int, lux: Double): Result? {
        if (!lux.isFinite() || lux <= 0.0 || width < SUB * 16 || height < SUB * 16) return null
        val aS = shadowGain(lux)
        val sat = saturation(lux)
        val vig = vignetteStrength(lux)
        if (aS <= 1.0001 && sat <= 1.0001 && vig <= 0.0) return null
        val lw = width / SUB
        val lh = height / SUB
        val n = lw * lh
        val ys = FloatArray(n)
        // Block luminance from a 2 x 2 sample of each 4 x 4 block (rows/columns 1 and 3):
        // half the rows are read at all, a quarter of the pixels summed.
        ShardWorkers.forEachShard(lh) { y0, y1 ->
            val row = FloatArray(width * 3)
            for (ly in y0 until y1) {
                for (lx in 0 until lw) ys[ly * lw + lx] = 0f
                for (dy in 1 until SUB step 2) {
                    px.read(ly * SUB + dy, row)
                    for (lx in 0 until lw) {
                        var sum = 0f
                        for (dx in 1 until SUB step 2) {
                            val i = (lx * SUB + dx) * 3
                            sum += max(0f, YR * row[i] + YG * row[i + 1] + YB * row[i + 2])
                        }
                        ys[ly * lw + lx] += sum
                    }
                }
                for (lx in 0 until lw) ys[ly * lw + lx] /= ((SUB / 2) * (SUB / 2)).toFloat()
            }
        }
        // Percentiles from a log2 histogram (1/64 EV bins over [-24, 8) EV), no sort.
        val hist = IntArray(HIST_BINS)
        for (i in 0 until n) {
            val y = ys[i]
            val b = if (y > 0f) ((fastLog2(y) - HIST_MIN_EV) * HIST_PER_EV).toInt().coerceIn(0, HIST_BINS - 1) else 0
            hist[b]++
        }
        fun percentile(q: Double): Double {
            val target = (q * (n - 1)).toLong()
            var c = 0L
            for (b in 0 until HIST_BINS) { c += hist[b]; if (c > target) return 2.0.pow(HIST_MIN_EV + (b + 0.5) / HIST_PER_EV) }
            return 2.0.pow(HIST_MIN_EV + HIST_BINS / HIST_PER_EV)
        }
        val p50 = max(percentile(0.5), 1e-6)
        val p999 = max(percentile(0.999), p50)
        val d = (log2(p999 / p50) / DR_STOPS).coerceIn(0.0, 1.0)
        val aH = highlightGain(aS, d)
        val params = Params(aS, aH, sat, vig, d)
        val loG = log2(aH).toFloat()
        val hiG = log2(aS).toFloat()

        // ---- synthetic exposure fusion (HDR+ / Mertens) on a 1/8 grid ----
        // The fusion only decides a smooth gain; the 1/4 guided filter below puts its edges back.
        val cw = lw / 2
        val ch = lh / 2
        val cn = cw * ch
        val yc = FloatArray(cn) {
            val x = (it % cw) * 2; val y = (it / cw) * 2
            0.25f * (ys[y * lw + x] + ys[y * lw + x + 1] + ys[(y + 1) * lw + x] + ys[(y + 1) * lw + x + 1])
        }
        val gains = doubleArrayOf(aH, aS)
        val levels = max(1, log2(min(cw, ch).toDouble()).toInt() - 3)
        val fs = Array(2) { e -> FloatArray(cn) { disp(yc[it] * gains[e]).toFloat() } }
        // HDR+'s split: weights of the short (the image) and long (x 3.8) synthetic exposures.
        val split = doubleArrayOf(1.0, HDRPLUS_LONG_GAIN)
        val ws = Array(2) { e ->
            FloatArray(cn) {
                val o = disp(yc[it] * split[e]) - 0.5
                (exp(-o * o / (2 * MERTENS_SIGMA * MERTENS_SIGMA)) + 1e-6).toFloat()
            }
        }
        for (i in 0 until cn) { val t = ws[0][i] + ws[1][i]; ws[0][i] /= t; ws[1][i] /= t }
        var fused: Array<FloatArray>? = null
        for (e in 0..1) {
            val lap = LocalHighlightCompression.Pyramid.laplacian(fs[e], cw, ch, levels)
            val gau = LocalHighlightCompression.Pyramid.gaussian(ws[e], cw, ch, levels)
            val part = Array(levels + 1) { l -> FloatArray(lap[l].size) { lap[l][it] * gau[l][it] } }
            fused = fused?.let { f -> Array(levels + 1) { l -> FloatArray(f[l].size) { f[l][it] + part[l][it] } } } ?: part
        }
        val out = LocalHighlightCompression.Pyramid.collapse(fused!!, cw, ch, levels)
        val lgc = FloatArray(cn) {
            (fastLog2((undisp(out[it].toDouble()) + FLOOR).toFloat()) - fastLog2(yc[it] + FLOOR.toFloat())).coerceIn(loG, hiG)
        }
        // Bilinear 1/8 -> 1/4 of the log gain; guide = 1/4 log brightness.
        val lg = FloatArray(n)
        val guide = FloatArray(n)
        val floorF = FLOOR.toFloat()
        for (y in 0 until lh) {
            val gy = ((y + 0.5f) / 2 - 0.5f).coerceIn(0f, (ch - 1).toFloat())
            val iy = min(gy.toInt(), ch - 2).coerceAtLeast(0)
            val fy = gy - iy
            for (x in 0 until lw) {
                val gx = ((x + 0.5f) / 2 - 0.5f).coerceIn(0f, (cw - 1).toFloat())
                val ix = min(gx.toInt(), cw - 2).coerceAtLeast(0)
                val fx = gx - ix
                val i0 = iy * cw + ix
                val top = lgc[i0] + (lgc[i0 + 1] - lgc[i0]) * fx
                val bot = lgc[i0 + cw] + (lgc[i0 + cw + 1] - lgc[i0 + cw]) * fx
                val i = y * lw + x
                lg[i] = top + (bot - top) * fy
                guide[i] = fastLog2(ys[i] + floorF)
            }
        }
        // ---- guided filter (guide = log brightness) to full resolution ----
        val r = 2
        val eps = 0.05f
        val box = LocalHighlightCompression.Pyramid::box
        val mI = box(guide, lw, lh, r)
        val mP = box(lg, lw, lh, r)
        val mIP = box(FloatArray(n) { guide[it] * lg[it] }, lw, lh, r)
        val mII = box(FloatArray(n) { guide[it] * guide[it] }, lw, lh, r)
        val ca = FloatArray(n) { (mIP[it] - mI[it] * mP[it]) / (mII[it] - mI[it] * mI[it] + eps) }
        val cb = FloatArray(n) { mP[it] - ca[it] * mI[it] }
        val aa = box(ca, lw, lh, r)
        val bb = box(cb, lw, lh, r)
        // Vignette 2^(-EV vig r^2) with r^2 = dx^2 + dy^2: separable exponent tables.
        val cx = (width - 1) / 2.0
        val cy = (height - 1) / 2.0
        val rMax2 = cx * cx + cy * cy
        val vx = FloatArray(width) { if (vig > 0.0) (-VIGNETTE_EV * vig * (it - cx) * (it - cx) / rMax2).toFloat() else 0f }
        val vy = FloatArray(height) { if (vig > 0.0) (-VIGNETTE_EV * vig * (it - cy) * (it - cy) / rMax2).toFloat() else 0f }
        // Bilinear column taps of the 1/4 grid, shared by every row.
        val tx = IntArray(width)
        val wx = FloatArray(width)
        for (x in 0 until width) {
            val gx = ((x + 0.5f) / SUB - 0.5f).coerceIn(0f, (lw - 1).toFloat())
            tx[x] = min(gx.toInt(), lw - 2).coerceAtLeast(0)
            wx[x] = gx - tx[x]
        }
        val floor = FLOOR.toFloat()
        val satF = sat.toFloat()
        val gainSum = java.util.concurrent.atomic.DoubleAdder()
        ShardWorkers.forEachShard(height) { y0, y1 ->
            val row = FloatArray(width * 3)
            val ra = FloatArray(lw)
            val rb = FloatArray(lw)
            var acc = 0.0
            for (y in y0 until y1) {
                val gy = ((y + 0.5f) / SUB - 0.5f).coerceIn(0f, (lh - 1).toFloat())
                val iy = min(gy.toInt(), lh - 2).coerceAtLeast(0)
                val fy = gy - iy
                for (lx in 0 until lw) {
                    val i0 = iy * lw + lx
                    ra[lx] = aa[i0] + (aa[i0 + lw] - aa[i0]) * fy
                    rb[lx] = bb[i0] + (bb[i0 + lw] - bb[i0]) * fy
                }
                px.read(y, row)
                val vyy = vy[y]
                var rowAcc = 0f
                for (x in 0 until width) {
                    val ix = tx[x]
                    val fx = wx[x]
                    val av = ra[ix] + (ra[ix + 1] - ra[ix]) * fx
                    val bv = rb[ix] + (rb[ix + 1] - rb[ix]) * fx
                    val i = x * 3
                    val r0 = row[i]; val g0 = row[i + 1]; val b0 = row[i + 2]
                    val lum = YR * r0 + YG * g0 + YB * b0
                    val g = (av * fastLog2(max(lum, 0f) + floor) + bv).coerceIn(loG, hiG)
                    rowAcc += g
                    val k = fastExp2(g + vx[x] + vyy)
                    val yk = lum * k
                    row[i] = max(0f, yk + (r0 * k - yk) * satF)
                    row[i + 1] = max(0f, yk + (g0 * k - yk) * satF)
                    row[i + 2] = max(0f, yk + (b0 * k - yk) * satF)
                }
                acc += rowAcc
                px.write(y, row)
            }
            gainSum.add(acc)
        }
        return Result(params, gainSum.sum() / (width.toLong() * height))
    }
}
