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
 * image x A_s are fused with those weights in a Laplacian pyramid on a 1/4
 * grid, turned into a per-pixel log gain in [log A_h, log A_s] and upsampled
 * edge-aware (as [LocalHighlightCompression]). Our choices where the paper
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
    private const val DISPLAY_K = 1.6
    /** Log gains are measured over this display floor: the darkest regions stay near black. */
    private const val FLOOR = 0.01
    private const val MERTENS_SIGMA = 0.2
    // ACEScg (AP1) luminance
    private const val YR = 0.2722287
    private const val YG = 0.6740818
    private const val YB = 0.0536895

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

    /** Camera-linear interleaved float RGB (MFSR / LK-R tail), develop exposure [exposureEv] not yet applied. */
    fun apply(rgb: ByteBuffer, width: Int, height: Int, cameraToAcescg: DoubleArray, exposureEv: Double, lux: Double): Result? {
        val f = rgb.duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer()
        val m = cameraToAcescg
        val inv = invert(m) ?: return null
        val k = 2.0.pow(exposureEv)
        return run(object : Px {
            override fun get(p: Int, out: DoubleArray) {
                val r = f.get(p * 3).toDouble(); val g = f.get(p * 3 + 1).toDouble(); val b = f.get(p * 3 + 2).toDouble()
                out[0] = (m[0] * r + m[1] * g + m[2] * b) * k
                out[1] = (m[3] * r + m[4] * g + m[5] * b) * k
                out[2] = (m[6] * r + m[7] * g + m[8] * b) * k
            }
            override fun set(p: Int, a: DoubleArray) {
                for (row in 0..2) f.put(p * 3 + row, ((inv[row * 3] * a[0] + inv[row * 3 + 1] * a[1] + inv[row * 3 + 2] * a[2]) / k).toFloat())
            }
        }, width, height, lux)
    }

    /** Scene-linear ACEScg RGBA16F readback with the exposure applied (single frame, DNG, merged images). */
    fun applyHalfRgba(rgba: ByteBuffer, width: Int, height: Int, lux: Double): Result? {
        val h = rgba.duplicate().order(ByteOrder.nativeOrder()).asShortBuffer()
        return run(object : Px {
            override fun get(p: Int, out: DoubleArray) { for (c in 0..2) out[c] = android.util.Half.toFloat(h.get(p * 4 + c)).toDouble() }
            override fun set(p: Int, a: DoubleArray) { for (c in 0..2) h.put(p * 4 + c, android.util.Half.toHalf(a[c].toFloat())) }
        }, width, height, lux)
    }

    internal interface Px { fun get(p: Int, out: DoubleArray); fun set(p: Int, a: DoubleArray) }

    private fun disp(y: Double) = 1.0 - exp(-DISPLAY_K * y)
    private fun undisp(f: Double) = -ln(1.0 - f.coerceIn(1e-4, 1 - 1e-4)) / DISPLAY_K
    private fun log2(v: Double) = ln(v) / ln(2.0)

    internal fun run(px: Px, width: Int, height: Int, lux: Double): Result? {
        if (!lux.isFinite() || lux <= 0.0 || width < SUB * 16 || height < SUB * 16) return null
        val aS = shadowGain(lux)
        val sat = saturation(lux)
        val vig = vignetteStrength(lux)
        if (aS <= 1.0001 && sat <= 1.0001 && vig <= 0.0) return null
        val lw = width / SUB
        val lh = height / SUB
        val n = lw * lh
        val ys = FloatArray(n)
        ShardWorkers.forEachShard(lh) { y0, y1 ->
            val a = DoubleArray(3)
            for (ly in y0 until y1) for (lx in 0 until lw) {
                var sum = 0.0
                for (dy in 0 until SUB) for (dx in 0 until SUB) {
                    px.get((ly * SUB + dy) * width + lx * SUB + dx, a)
                    sum += max(0.0, YR * a[0] + YG * a[1] + YB * a[2])
                }
                ys[ly * lw + lx] = (sum / (SUB * SUB)).toFloat()
            }
        }
        val sorted = ys.copyOf().also { it.sort() }
        val p50 = max(sorted[n / 2].toDouble(), 1e-6)
        val p999 = max(sorted[min(n - 1, (n * 0.999).toInt())].toDouble(), p50)
        val d = (log2(p999 / p50) / DR_STOPS).coerceIn(0.0, 1.0)
        val aH = highlightGain(aS, d)
        val params = Params(aS, aH, sat, vig, d)

        // ---- synthetic exposure fusion (HDR+ / Mertens) on the 1/4 grid ----
        val gains = doubleArrayOf(aH, aS)
        val levels = max(1, log2(min(lw, lh).toDouble()).toInt() - 4)
        val fs = Array(2) { e -> FloatArray(n) { disp(ys[it] * gains[e]).toFloat() } }
        // HDR+'s split: weights of the short (the image) and long (x 3.8) synthetic exposures.
        val split = doubleArrayOf(1.0, HDRPLUS_LONG_GAIN)
        val ws = Array(2) { e ->
            FloatArray(n) {
                val o = disp(ys[it] * split[e]) - 0.5
                (exp(-o * o / (2 * MERTENS_SIGMA * MERTENS_SIGMA)) + 1e-6).toFloat()
            }
        }
        for (i in 0 until n) { val t = ws[0][i] + ws[1][i]; ws[0][i] /= t; ws[1][i] /= t }
        var fused: Array<FloatArray>? = null
        for (e in 0..1) {
            val lap = LocalHighlightCompression.Pyramid.laplacian(fs[e], lw, lh, levels)
            val gau = LocalHighlightCompression.Pyramid.gaussian(ws[e], lw, lh, levels)
            val part = Array(levels + 1) { l -> FloatArray(lap[l].size) { lap[l][it] * gau[l][it] } }
            fused = fused?.let { a -> Array(levels + 1) { l -> FloatArray(a[l].size) { a[l][it] + part[l][it] } } } ?: part
        }
        val out = LocalHighlightCompression.Pyramid.collapse(fused!!, lw, lh, levels)
        val loG = log2(aH).toFloat()
        val hiG = log2(aS).toFloat()
        val lg = FloatArray(n)
        val guide = FloatArray(n)
        for (i in 0 until n) {
            val y = ys[i].toDouble()
            guide[i] = log2(y + FLOOR).toFloat()
            lg[i] = (log2(undisp(out[i].toDouble()) + FLOOR) - log2(y + FLOOR)).toFloat().coerceIn(loG, hiG)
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
        val cx = (width - 1) / 2.0
        val cy = (height - 1) / 2.0
        val rMax2 = cx * cx + cy * cy
        val gainSum = java.util.concurrent.atomic.DoubleAdder()
        ShardWorkers.forEachShard(height) { y0, y1 ->
            val a = DoubleArray(3)
            var acc = 0.0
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
                    val p = y * width + x
                    px.get(p, a)
                    val lum = YR * a[0] + YG * a[1] + YB * a[2]
                    val g = (av * log2(max(lum, 0.0) + FLOOR).toFloat() + bv).coerceIn(loG, hiG).toDouble()
                    acc += g
                    var k = 2.0.pow(g)
                    if (vig > 0.0) {
                        val r2 = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / rMax2
                        k *= 2.0.pow(-VIGNETTE_EV * vig * r2)
                    }
                    val yk = lum * k
                    for (c in 0..2) a[c] = max(0.0, yk + (a[c] * k - yk) * sat)
                    px.set(p, a)
                }
            }
            gainSum.add(acc)
        }
        return Result(params, gainSum.sum() / (width.toLong() * height))
    }

    private fun invert(m: DoubleArray): DoubleArray? {
        val det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
        if (!det.isFinite() || kotlin.math.abs(det) < 1e-12) return null
        return doubleArrayOf(
            (m[4] * m[8] - m[5] * m[7]) / det, (m[2] * m[7] - m[1] * m[8]) / det, (m[1] * m[5] - m[2] * m[4]) / det,
            (m[5] * m[6] - m[3] * m[8]) / det, (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
            (m[3] * m[7] - m[4] * m[6]) / det, (m[1] * m[6] - m[0] * m[7]) / det, (m[0] * m[4] - m[1] * m[3]) / det)
    }
}
