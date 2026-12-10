// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.ln
import kotlin.math.pow

/**
 * Night mode on top of PROGRAM, capture side of Night Sight (Liba et al.
 * 2019, "Handheld Mobile Photography in Very Low Light", Sec. 2.3-2.4). The
 * preview keeps the normal PROGRAM pair (a fluid viewfinder); at the shutter
 * the same target sensitivity (ISO x time, what AE asked for) is
 * re-factorised into exposure time and gain:
 *
 *  - above [MIN_GAIN_LUX] (100 lux) gain stays at the sensor minimum;
 *  - below [MAX_TIME_LUX] (0.3 lux) the time is the cap;
 *  - in between the time limit rises geometrically with log lux from the
 *    100-lux base-gain time up to the cap;
 *  - cap = 333 ms handheld, 2 s when the gyro says the phone is stabilised
 *    (PhotonCamera; Night Sight 1 s), shorter on longer lenses handheld;
 *  - never below PhotonCamera's night ramp (1/8 s -> cap over 4 stops,
 *    tripod 1/4 s -> 2 s) when no motion measurement exists, so the lower
 *    ISO of the two schedules wins;
 *  - ISO stops at [split]'s isoMax (the analog max); on a tripod without
 *    subject motion, PhotonCamera's ReduceIso doubles the shutter past the
 *    cap once the frame needs 12700/7000 x that ISO;
 *  - frames = 6 s / exposure ([MAX_BURST_NANOS]), up to the memory limit: [burstFrames].
 *
 * Scene illuminance comes from the metered pair itself: an AE exposure puts
 * middle grey at the target, so EV100 = log2(N^2 * 100 / (ISO * t)) and
 * lux ~ 2.5 * 2^EV100 (incident calibration C = 250).
 *
 * Motion metering (Sec. 2.4, t = B / v): [NightMotionMeter] predicts the
 * blur-relevant speed from the gyro and preview-frame flow and passes
 * [split] a motion cap. With a measurement the cap replaces the static
 * lux ramp (still scenes go longer, moving ones shorter, as in the paper's
 * Fig. 8); without one the ramp stays. Stability (Sec. 2.3) is the
 * [TripodDetector]: mean gyro rate over [STABILITY_WINDOW_NANOS], ignoring
 * the last [TAP_MASK_NANOS] before the press so the tap itself does not
 * count. Brightness and tone are untouched: the develop meter decides those.
 *
 * Used for both single frames and the merge burst. Pure math so the JVM
 * tests need no Android types.
 */
internal object NightExposure {
    const val HANDHELD_CAP_END_NANOS = 1_000_000_000L / 3
    /** PhotonCamera's tripod ceiling (2 s; Night Sight uses 1 s): fewer, longer reads at the same 6 s. */
    const val TRIPOD_CAP_END_NANOS = PhotonExposureRules.TRIPOD_CAP_END_NANOS
    const val MAX_BURST_NANOS = 6_000_000_000L
    const val MIN_GAIN_LUX = 100.0
    const val MAX_TIME_LUX = 0.3
    /** Sec. 2.3: gyro averaged over t0 = 1.466 s before the press... */
    const val STABILITY_WINDOW_NANOS = 1_466_000_000L
    /** ...with the t1 = 0.400 s nearest the press masked out (the tap). */
    const val TAP_MASK_NANOS = 400_000_000L

    data class Pair(val iso: Int, val exposureNanos: Long)

    /** Lens scale (PhotonCamera getDynamicScalingFactor); night may only shorten. */
    fun focalScale(equivalentFocalMm: Float): Double =
        (24.0 / equivalentFocalMm.coerceAtLeast(10f)).coerceIn(0.2, 1.0)

    /** Scene illuminance (lux) of an AE-metered pair: ISO x seconds at f/[fNumber]. */
    fun sceneLux(isoSeconds: Double, fNumber: Double): Double =
        2.5 * fNumber * fNumber * 100.0 / isoSeconds

    /**
     * Re-split [iso] x [exposureNanos] under the night schedule. The returned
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
        fNumber: Double = 1.8,
        motionCapNanos: Long? = null,
    ): Pair {
        val energy = iso.toDouble() * exposureNanos
        if (energy <= 0.0 || isoMin <= 0 || !(fNumber > 0.0)) return Pair(iso, exposureNanos)
        val cap = (if (tripod) TRIPOD_CAP_END_NANOS else HANDHELD_CAP_END_NANOS) *
            (if (tripod) 1.0 else focalScale.coerceIn(0.2, 1.0))
        val lux = sceneLux(energy / 1e9, fNumber)
        // Base-gain time of a 100-lux scene: where the schedule leaves minimum gain.
        val baseTime = sceneLux(1.0, fNumber) / MIN_GAIN_LUX / isoMin * 1e9
        val limit = when {
            // Motion metered: the blur limit replaces the static ramp (Liba Sec. 2.4).
            motionCapNanos != null && motionCapNanos > 0L -> minOf(cap, motionCapNanos.toDouble())
            lux >= MIN_GAIN_LUX -> cap
            lux <= MAX_TIME_LUX -> cap
            else -> {
                val t = ln(MIN_GAIN_LUX / lux) / ln(MIN_GAIN_LUX / MAX_TIME_LUX)
                val start = minOf(baseTime, cap)
                val nightSight = start * (cap / start).pow(t)
                // PhotonCamera's night ramp: whichever schedule allows the longer shutter.
                val photonStart = (if (tripod) PhotonExposureRules.TRIPOD_CAP_START_NANOS.toDouble()
                    else PhotonExposureRules.NIGHT_CAP_START_NANOS * focalScale.coerceIn(0.2, 1.0)).coerceAtMost(cap)
                maxOf(nightSight, PhotonExposureRules.rampCap(energy, isoMin, photonStart.toLong(), cap.toLong()))
            }
        }
        val effectiveCap = limit.toLong().coerceIn(shutterMin, maxOf(shutterMin, shutterMax))
        // Never shorten a shutter PROGRAM already chose longer, unless motion says it blurs.
        val floor = if (motionCapNanos != null && motionCapNanos > 0L) minOf(exposureNanos, effectiveCap) else exposureNanos
        val time = maxOf(floor, minOf(effectiveCap, (energy / isoMin).toLong()))
            .coerceIn(shutterMin, maxOf(shutterMin, shutterMax))
        var finalTime = time
        // PhotonCamera ReduceIso (night ratio) on a tripod with nothing moving.
        val still = motionCapNanos == null || motionCapNanos == Long.MAX_VALUE
        if (tripod && still && energy / time >= PhotonExposureRules.NIGHT_REDUCE_ISO_RATIO * isoMax &&
            time * 2 <= maxOf(shutterMin, shutterMax)) finalTime = time * 2
        val newIso = Math.ceil(energy / finalTime).toInt().coerceIn(isoMin, maxOf(isoMin, isoMax))
        return Pair(newIso, finalTime)
    }

    /** 6 s / exposure frames (Liba Sec. 2), at most [requested] (the memory limit), at least 2 for a merge. */
    fun burstFrames(requested: Int, exposureNanos: Long): Int {
        if (requested <= 1 || exposureNanos <= 0L) return requested
        return (MAX_BURST_NANOS / exposureNanos).toInt().coerceIn(minOf(2, requested), requested)
    }

    /**
     * Stability detector (Liba Sec. 2.3): mean gyro rate over the
     * [STABILITY_WINDOW_NANOS] ending [TAP_MASK_NANOS] before now (the press),
     * so the tap on the shutter does not cancel tripod mode. Threshold matches
     * PhotonCamera's tripodShakiness < 25 (mrad sum) as ~0.015 rad/s.
     */
    class TripodDetector(private val stillRadPerSec: Float = 0.015f) {
        private val times = ArrayDeque<Long>()
        private val rates = ArrayDeque<Float>()

        fun onMotion(nowNanos: Long, radPerSec: Float): Boolean {
            if (radPerSec.isFinite()) {
                times.addLast(nowNanos)
                rates.addLast(radPerSec)
            }
            val oldest = nowNanos - TAP_MASK_NANOS - STABILITY_WINDOW_NANOS * 2
            while (times.size > 1 && times[1] < oldest) { times.removeFirst(); rates.removeFirst() }
            return isTripod(nowNanos)
        }

        fun isTripod(nowNanos: Long): Boolean {
            val end = nowNanos - TAP_MASK_NANOS
            val start = end - STABILITY_WINDOW_NANOS
            // The window must be covered: a sample at or before its start.
            if (times.isEmpty() || times.first() > start) return false
            var sum = 0.0
            var n = 0
            for (i in times.indices) if (times[i] in start..end) { sum += rates[i]; n++ }
            return n > 0 && sum / n <= stillRadPerSec
        }

        fun reset() { times.clear(); rates.clear() }
    }
}
