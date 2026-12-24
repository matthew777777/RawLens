// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Manual white balance as an offset on the measured white, not a fresh synthetic one.
 *
 * The Kelvin slider still names a colour temperature, but the app pipeline is fed the exact
 * neutral implied by that temperature (plus a green-magenta tint axis), so the saved JPEG and
 * DNG develop from the same white the viewfinder shows. The camera request keeps its own
 * gains; nothing here touches the sensor data.
 */
internal object ManualWhiteBalance {
    /** Green/magenta trim, -1..1; positive is magenta (less green). */
    const val KEY_TINT = "wb_tint"

    /** One mired of manual travel moves red/blue by this many stops. */
    private const val STOPS_PER_MIRED = 0.0024f

    fun tintGain(tint: Float): Float {
        val bounded = tint.takeIf(Float::isFinite)?.coerceIn(-1f, 1f) ?: 0f
        return 2f.pow(-bounded * 0.6f)
    }

    /** Kelvin on the reciprocal (mired) axis, where equal slider travel looks equal. */
    fun mired(kelvin: Int): Double = 1_000_000.0 / kelvin.coerceAtLeast(1)

    fun kelvin(mired: Double): Int =
        (1_000_000.0 / mired.coerceAtLeast(1.0)).roundToInt()

    /** Inverse of [kelvin], the step the UI quantises to. */
    fun quantise(kelvin: Int, step: Int = 25): Int {
        val k = kelvin.coerceIn(1, 100_000)
        return ((k + step / 2) / step) * step
    }

    /** Green-scaled copy of a camera setting's white. */
    fun gains(setting: CameraWhiteBalance.Setting, tint: Float): FloatArray {
        val tintGain = tintGain(tint)
        return floatArrayOf(
            setting.gains[0],
            setting.gains[1] * tintGain,
            setting.gains[2] * tintGain,
            setting.gains[3],
        )
    }

    /** Camera-space neutral (largest channel = 1) implied by [gains]. */
    fun neutral(gains: FloatArray): DoubleArray {
        val green = 0.5 * (gains[1] + gains[2])
        val raw = doubleArrayOf(1.0 / gains[0], 1.0 / green, 1.0 / gains[3])
        val max = raw.maxOrNull() ?: 1.0
        return DoubleArray(3) { raw[it] / max }
    }

    /** Stops applied to red for a [miredOffset] from the measured white (blue is the negative). */
    fun stopOffset(miredOffset: Int): Float = miredOffset * STOPS_PER_MIRED
}
