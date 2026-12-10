// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.SharedPreferences
import android.hardware.camera2.CameraCharacteristics
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

/**
 * User taste on top of auto white balance. Some people find a phone's AWB
 * always a bit too cold or too warm, and want one fixed correction:
 *
 *  - warmth: a constant shift in mireds. Equal mireds look about equally strong
 *    at every colour temperature, unlike Kelvin. Positive = warmer picture.
 *  - tint: green / magenta, same scale as the manual tint (positive = magenta).
 *  - keepWarm: partial adaptation under warm light. Below 4000 K, this fraction
 *    of the light's warmth stays in the picture instead of being fully
 *    neutralised, the way the eye sees a room lit by tungsten bulbs.
 *
 * The shift moves the measured white along the lens's own calibrated
 * Planckian locus, so any off-locus part of the AWB result (e.g. a green
 * fluorescent correction) is kept. Applies only to auto white (HAL, RAW
 * estimate or repaired); manual Kelvin is untouched. All zero = identity.
 */
internal object AutoWbBias {
    const val KEY_WARMTH = "auto_wb_warmth_mired"
    const val KEY_TINT = "auto_wb_tint"
    const val KEY_KEEP_WARM = "auto_wb_keep_warm"
    const val WARMTH_RANGE = 60
    private const val KEEP_WARM_BELOW_MIRED = 250.0 // 4000 K

    @Volatile var warmthMired = 0
    @Volatile var tint = 0f
    @Volatile var keepWarm = 0f

    val active: Boolean get() = warmthMired != 0 || tint != 0f || keepWarm > 0f

    fun load(prefs: SharedPreferences) {
        warmthMired = prefs.getInt(KEY_WARMTH, 0).coerceIn(-WARMTH_RANGE, WARMTH_RANGE)
        tint = prefs.getFloat(KEY_TINT, 0f).takeIf(Float::isFinite)?.coerceIn(-1f, 1f) ?: 0f
        keepWarm = prefs.getFloat(KEY_KEEP_WARM, 0f).takeIf(Float::isFinite)?.coerceIn(0f, 1f) ?: 0f
    }

    /** Biased camera-space neutral (largest channel = 1); returns the input when inactive. */
    fun neutral(c: CameraCharacteristics?, neutral: DoubleArray): DoubleArray {
        if (!active || neutral.size < 3 || neutral.take(3).any { !it.isFinite() || it <= 0 }) return neutral
        val f = factors(c, neutral) ?: return neutral
        val out = DoubleArray(3) { neutral[it] * f[it] }
        val max = out.maxOrNull() ?: return neutral
        return DoubleArray(3) { out[it] / max }
    }

    /** Biased RGGB gains (index 0 = R, 3 = B, 1/2 = greens); returns the input when inactive. */
    fun gains(c: CameraCharacteristics?, gains: FloatArray): FloatArray {
        if (!active || gains.size < 4 || gains.any { !it.isFinite() || it <= 0f }) return gains
        val n = ManualWhiteBalance.neutral(gains)
        val f = factors(c, n) ?: return gains
        // Gains are 1/neutral; greens keep their level apart from the tint.
        val t = tintGreen()
        val green = f[1] * t
        return floatArrayOf(
            (gains[0] * green / f[0]).toFloat(),
            (gains[1] * t).toFloat(),
            (gains[2] * t).toFloat(),
            (gains[3] * green / f[2]).toFloat(),
        )
    }

    private fun tintGreen() = ManualWhiteBalance.tintGain(tint).toDouble()

    /** Per-channel neutral multipliers: locus(target)/locus(measured), times the tint. */
    private fun factors(c: CameraCharacteristics?, n: DoubleArray): DoubleArray? {
        val loc = c?.let(::locus)
        val measuredMired = loc?.mired(n) ?: 1e6 / 5000.0
        val keep = if (measuredMired > KEEP_WARM_BELOW_MIRED)
            keepWarm * (measuredMired - KEEP_WARM_BELOW_MIRED) else 0.0
        // Balancing for a hotter (lower-mired) white than the scene renders it warmer.
        val targetMired = measuredMired - warmthMired - keep
        val f = if (loc != null) {
            val a = loc.neutralAt(measuredMired)
            val b = loc.neutralAt(targetMired)
            DoubleArray(3) { b[it] / a[it] }
        } else {
            // No usable calibration: ~0.006 stops per mired per channel is typical.
            val s = (measuredMired - targetMired) * 0.006
            doubleArrayOf(2.0.pow(-s), 1.0, 2.0.pow(s))
        }
        f[1] /= tintGreen() // magenta = lower green gain = higher green neutral
        return f.takeIf { v -> v.all { it.isFinite() && it > 0 } }
    }

    /** The lens's Planckian neutrals on a mired grid, cached per characteristics. */
    private class Locus(val mireds: DoubleArray, val logRg: DoubleArray, val logBg: DoubleArray) {
        fun mired(n: DoubleArray): Double {
            val u = ln(n[0] / n[1]); val v = ln(n[2] / n[1])
            var best = 0.0; var bestD = Double.MAX_VALUE
            for (i in 0 until mireds.size - 1) {
                val du = logRg[i + 1] - logRg[i]; val dv = logBg[i + 1] - logBg[i]
                val len = du * du + dv * dv
                val t = if (len > 0) (((u - logRg[i]) * du + (v - logBg[i]) * dv) / len).coerceIn(0.0, 1.0) else 0.0
                val eu = logRg[i] + t * du - u; val ev = logBg[i] + t * dv - v
                val d = eu * eu + ev * ev
                if (d < bestD) { bestD = d; best = mireds[i] + t * (mireds[i + 1] - mireds[i]) }
            }
            return best
        }
        fun neutralAt(mired: Double): DoubleArray {
            val m = mired.coerceIn(mireds.first(), mireds.last())
            var i = 0
            while (i < mireds.size - 2 && mireds[i + 1] < m) i++
            val t = ((m - mireds[i]) / (mireds[i + 1] - mireds[i])).coerceIn(0.0, 1.0)
            return doubleArrayOf(exp(logRg[i] + t * (logRg[i + 1] - logRg[i])), 1.0,
                exp(logBg[i] + t * (logBg[i + 1] - logBg[i])))
        }
    }

    @Volatile private var cachedFor: CameraCharacteristics? = null
    @Volatile private var cached: Locus? = null

    private fun locus(c: CameraCharacteristics): Locus? {
        if (cachedFor === c) return cached
        // 1,000,000/10000 .. 1,000,000/2000, 5-mired steps.
        val rows = (100..500 step 5).mapNotNull { m ->
            val g = CameraWhiteBalance.pipelineSetting(c, (1e6 / m).toInt())?.gains ?: return@mapNotNull null
            val n = ManualWhiteBalance.neutral(g)
            Triple(m.toDouble(), ln(n[0] / n[1]), ln(n[2] / n[1]))
        }
        val built = if (rows.size >= 2) Locus(rows.map { it.first }.toDoubleArray(),
            rows.map { it.second }.toDoubleArray(), rows.map { it.third }.toDoubleArray()) else null
        cached = built; cachedFor = c
        return built
    }
}
