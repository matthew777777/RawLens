// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.ln
import kotlin.math.pow

/**
 * Night mode on top of PROGRAM: the preview keeps the normal PROGRAM pair (a
 * fluid viewfinder), and at the shutter the same exposure energy (ISO × time)
 * is re-split toward long shutter / low ISO, as PhotonCamera's NIGHT mode does
 * (IsoExpoSelector + ExpoPair.applyShutterPriorityCurve):
 *
 *  - handheld cap slides geometrically 1/8 s -> 1/3 s over 4 stops of
 *    darkness past "1/8 s at base ISO", scaled shorter for longer lenses
 *    (24 mm basis) and never longer than 1/3 s;
 *  - on a tripod (gyro still) the cap slides 1/4 s -> 2 s instead.
 *
 * Used for both single frames and the merge burst: every forward still frame
 * gets the same night pair. Pure math so the JVM tests need no Android types.
 */
internal object NightExposure {
    const val HANDHELD_CAP_START_NANOS = 1_000_000_000L / 8
    const val HANDHELD_CAP_END_NANOS = 1_000_000_000L / 3
    const val TRIPOD_CAP_START_NANOS = 1_000_000_000L / 4
    const val TRIPOD_CAP_END_NANOS = 2_000_000_000L
    private const val CAP_RAMP_STOPS = 4.0

    data class Pair(val iso: Int, val exposureNanos: Long)

    /** Lens scale (PhotonCamera getDynamicScalingFactor); night may only shorten. */
    fun focalScale(equivalentFocalMm: Float): Double =
        (24.0 / equivalentFocalMm.coerceAtLeast(10f)).coerceIn(0.2, 1.0)

    /**
     * Re-split [iso] × [exposureNanos] under the night cap. The returned
     * pair keeps the energy unless the sensor limits forbid it (then the
     * closest the limits allow; PROGRAM digital gain still covers the rest).
     */
    fun split(
        iso: Int,
        exposureNanos: Long,
        isoMin: Int,
        isoMax: Int,
        shutterMin: Long,
        shutterMax: Long,
        tripod: Boolean,
        focalScale: Double = 1.0,
    ): Pair {
        val energy = iso.toDouble() * exposureNanos
        if (energy <= 0.0 || isoMin <= 0) return Pair(iso, exposureNanos)
        val scale = if (tripod) 1.0 else focalScale.coerceIn(0.2, 1.0)
        val capStart = ((if (tripod) TRIPOD_CAP_START_NANOS else HANDHELD_CAP_START_NANOS) * scale)
        val capEnd = ((if (tripod) TRIPOD_CAP_END_NANOS else HANDHELD_CAP_END_NANOS) * scale)
        val energyAtStart = capStart * isoMin
        val cap = if (energy <= energyAtStart) capStart else {
            val t = (ln(energy / energyAtStart) / ln(2.0) / CAP_RAMP_STOPS).coerceIn(0.0, 1.0)
            capStart * (capEnd / capStart).pow(t)
        }
        val effectiveCap = cap.toLong().coerceIn(shutterMin, maxOf(shutterMin, shutterMax))
        // Never shorten a shutter PROGRAM already chose longer (e.g. a locked shutter).
        val time = maxOf(exposureNanos, minOf(effectiveCap, (energy / isoMin).toLong()))
            .coerceIn(shutterMin, maxOf(shutterMin, shutterMax))
        val newIso = Math.ceil(energy / time).toInt().coerceIn(isoMin, maxOf(isoMin, isoMax))
        return Pair(newIso, time)
    }

    /**
     * Tripod detector over the gyro magnitude (rad/s): still for the whole
     * window. Threshold matches PhotonCamera's tripodShakiness < 25 (mrad
     * sum) as ~0.015 rad/s of angular rate.
     */
    class TripodDetector(
        private val stillRadPerSec: Float = 0.015f,
        private val windowNanos: Long = 1_500_000_000L,
    ) {
        private var stillSinceNanos = -1L

        fun onMotion(nowNanos: Long, radPerSec: Float): Boolean {
            if (radPerSec > stillRadPerSec) stillSinceNanos = -1L
            else if (stillSinceNanos < 0L) stillSinceNanos = nowNanos
            return isTripod(nowNanos)
        }

        fun isTripod(nowNanos: Long): Boolean =
            stillSinceNanos >= 0L && nowNanos - stillSinceNanos >= windowNanos

        fun reset() { stillSinceNanos = -1L }
    }
}
