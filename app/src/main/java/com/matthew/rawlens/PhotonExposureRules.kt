// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * PhotonCamera's exposure split rules (IsoExpoSelector, dev 2026-12-07),
 * the parts that decide low ISO vs short shutter:
 *
 *  - getDynamicScalingFactor: focal (24 mm / EFL x zoom) x stability
 *    (100 / max(shakiness, 25), shakiness = Gyro L1 rate in mrad/s),
 *    clamped to 0.2..2.5. Photo handheld: cap start 1/30 s and end 1/15 s are
 *    both scaled, then the end is held at 1/15 s, the start at the end.
 *    OIS lenses: PhotonCamera's own OIS safe shutter is 8 / EFL
 *    (getAutoSafeShutterNs), which is at least the 1/15 s endpoint up to
 *    120 mm, so the focal term is min(1, 120 / EFL) there (rawr: OIS holds
 *    1/15 s) instead of 24 / EFL.
 *  - ReduceIso: when the ISO a frame needs reaches 12700 / mpy x the analog
 *    max (mpy 3000 photo, 7000 night), halve the ISO and double the shutter.
 *
 * Not ported, on purpose: snapping ISO up to "clean" doublings (gives up to
 * 5 % of the light for an assumed gain ladder; our requests already stop at
 * the real analog max and the rest is float digital gain), and the frame
 * count selector (it only drops frames in bright scenes; we keep them all).
 */
internal object PhotonExposureRules {
    const val PHOTO_CAP_START_NANOS = 1_000_000_000L / 30
    const val PHOTO_CAP_END_NANOS = 1_000_000_000L / 15
    const val NIGHT_CAP_START_NANOS = 1_000_000_000L / 8
    const val NIGHT_CAP_END_NANOS = 1_000_000_000L / 3
    const val TRIPOD_CAP_START_NANOS = 1_000_000_000L / 4
    const val TRIPOD_CAP_END_NANOS = 2_000_000_000L
    const val CAP_RAMP_STOPS = 4.0
    const val PHOTO_REDUCE_ISO_RATIO = 12700.0 / 3000.0
    const val NIGHT_REDUCE_ISO_RATIO = 12700.0 / 7000.0

    /** Focal x stability factor, quarter-stop steps so live hand shake does not churn requests. */
    fun dynamicFactor(equivalentFocalMm: Double, zoom: Double, ois: Boolean, shakiness: Double?): Double {
        val efl = max(equivalentFocalMm * max(zoom, 1.0), 10.0)
        val focal = if (ois) min(1.0, 120.0 / efl) else 24.0 / efl
        val stability = if (shakiness != null && shakiness > 0.0) 100.0 / max(shakiness, 25.0) else 1.0
        val f = (focal * stability).coerceIn(0.2, 2.5)
        return 2.0.pow((ln(f) / ln(2.0) * 4).roundToInt() / 4.0)
    }

    /**
     * Keeps the live handheld factor still: it follows only a change of [HOLD_EV] or more, so a hand
     * near a step does not move the shutter limit back and forth. Another [lens] starts afresh.
     */
    class FactorHold {
        private var lens: Any? = null
        private var held = Double.NaN
        fun update(lens: Any?, factor: Double): Double {
            if (held.isNaN() || lens != this.lens || abs(ln(factor / held) / ln(2.0)) >= HOLD_EV - 1e-6) held = factor
            this.lens = lens
            return held
        }
    }
    private const val HOLD_EV = 0.5

    /** Photo handheld (start, end) caps for [factor]. */
    fun photoCaps(factor: Double): Pair<Long, Long> {
        val end = min(PHOTO_CAP_END_NANOS.toDouble() * factor, PHOTO_CAP_END_NANOS.toDouble()).toLong()
        val start = min(PHOTO_CAP_START_NANOS.toDouble() * factor, end.toDouble()).toLong()
        return start to end
    }

    /** IsoExpoSelector.applyShutterPriorityCurve's moving cap for [energy] (ISO x ns). */
    fun rampCap(energy: Double, isoMin: Int, capStart: Long, capEnd: Long): Double {
        if (capEnd <= capStart) return capStart.toDouble()
        val atStart = capStart.toDouble() * isoMin
        if (energy <= atStart) return capStart.toDouble()
        val t = (ln(energy / atStart) / ln(2.0) / CAP_RAMP_STOPS).coerceIn(0.0, 1.0)
        return capStart * (capEnd.toDouble() / capStart).pow(t)
    }

    data class Still(val iso: Int, val exposureNanos: Long, val digitalGain: Float)

    /**
     * ReduceIso for a still: [iso] x [digitalGain] is the gain the frame needs;
     * at [ratio] x [analogIsoMax] or more the shutter doubles (within
     * [shutterMaxNanos]) and the gain halves, digital gain first.
     */
    fun reduceIso(iso: Int, exposureNanos: Long, digitalGain: Float, analogIsoMax: Int,
                  isoMin: Int, shutterMaxNanos: Long, ratio: Double): Still {
        val needed = iso.toDouble() * max(digitalGain, 1f)
        if (analogIsoMax <= 0 || needed < ratio * analogIsoMax || exposureNanos * 2 > shutterMaxNanos)
            return Still(iso, exposureNanos, digitalGain)
        val half = needed / 2
        return if (half >= iso) Still(iso, exposureNanos * 2, (half / iso).toFloat())
        else Still(max(isoMin, Math.ceil(half).toInt()), exposureNanos * 2, 1f)
    }
}
