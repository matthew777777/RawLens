// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.ceil
import kotlin.math.min

/**
 * Night mode on top of PROGRAM: PhotonCamera's dev-branch night still
 * policy (`IsoExpoSelector.GenerateExpoPair`, NIGHT mode), ported onto our
 * metered energy (ISO x time, incl. PROGRAM digital gain folded in by the
 * caller). The preview keeps the normal PROGRAM pair (a fluid viewfinder);
 * at the shutter the same energy is re-split by PhotonCamera's
 * shutter-priority curve:
 *
 *  - caps 1/8 s -> 1/3 s handheld (1/4 s -> 2 s on a tripod), both scaled
 *    by the focal x stability dynamic factor ([dynamicFactor] in [split];
 *    handheld night never scales up past 1.0, factor floor 0.2);
 *  - the usable cap slides geometrically from cap start to cap end over
 *    4 stops of extra darkness ([PhotonExposureRules.rampCap]); ISO is
 *    tried at the minimum first and only rises past the moving cap;
 *  - ISO stops at [split]'s isoMax (the analog max; the caller covers the
 *    rest with digital gain), and PhotonCamera's night ReduceIso
 *    (12700/7000 x analog) doubles the shutter and halves the needed ISO
 *    when the frame is still enough to allow it.
 *
 * Two RawLens additions on top, both only ever shortening PhotonCamera's
 * result within its own bounds:
 *  - the [NightMotionMeter] cap (Liba Sec. 2.4, t = B / v) may pull the
 *    cap end down toward — never below — PhotonCamera's scaled cap start.
 *    (Unbounded, it traded several times too much shutter for gain versus
 *    PhotonCamera on-device; the floor is the fix.)
 *  - frames = 6 s / exposure ([MAX_BURST_NANOS]), up to the memory limit:
 *    [burstFrames].
 *
 * Stability (Liba Sec. 2.3) is the [TripodDetector]: mean gyro rate over
 * [STABILITY_WINDOW_NANOS], ignoring the last [TAP_MASK_NANOS] before the
 * press so the tap itself does not count. Brightness and tone are
 * untouched: the develop meter decides those.
 *
 * Used for both single frames and the merge burst. Pure math so the JVM
 * tests need no Android types.
 */
internal object NightExposure {
    const val HANDHELD_CAP_END_NANOS = PhotonExposureRules.NIGHT_CAP_END_NANOS
    /** PhotonCamera's tripod ceiling (2 s; Night Sight uses 1 s): fewer, longer reads at the same 6 s. */
    const val TRIPOD_CAP_END_NANOS = PhotonExposureRules.TRIPOD_CAP_END_NANOS
    const val MAX_BURST_NANOS = 6_000_000_000L
    /** Sec. 2.3: gyro averaged over t0 = 1.466 s before the press... */
    const val STABILITY_WINDOW_NANOS = 1_466_000_000L
    /** ...with the t1 = 0.400 s nearest the press masked out (the tap). */
    const val TAP_MASK_NANOS = 400_000_000L

    data class Pair(val iso: Int, val exposureNanos: Long)

    /** Scene illuminance (lux) of an AE-metered pair: ISO x seconds at f/[fNumber]. */
    fun sceneLux(isoSeconds: Double, fNumber: Double): Double =
        2.5 * fNumber * fNumber * 100.0 / isoSeconds

    /**
     * Re-splits [iso] x [exposureNanos] under PhotonCamera's night curve.
     * [dynamicFactor] is PhotonCamera's getDynamicScalingFactor for the
     * current lens and hand (focal x stability, quarter-stop quantized by
     * [PhotonExposureRules.dynamicFactor]); handheld night clamps it to
     * at most 1.0 here, as PhotonCamera does. [motionCapNanos] is the
     * [NightMotionMeter] blur cap (t = B / v): it may shorten the cap end
     * down to the scaled cap start, never below it.
     */
    fun split(
        iso: Int,
        exposureNanos: Long,
        isoMin: Int,
        isoMax: Int,
        shutterMin: Long,
        shutterMax: Long,
        tripod: Boolean,
        dynamicFactor: Double = 1.0,
        motionCapNanos: Long? = null,
    ): Pair {
        val energy = iso.toDouble() * exposureNanos
        if (energy <= 0.0 || isoMin <= 0 || isoMax < isoMin) return Pair(iso, exposureNanos)
        val sensorMax = maxOf(shutterMin, shutterMax)
        val factor = dynamicFactor.coerceIn(0.2, 2.5).let { if (tripod) it else min(it, 1.0) }
        var capStart = (if (tripod) PhotonExposureRules.TRIPOD_CAP_START_NANOS.toDouble()
            else PhotonExposureRules.NIGHT_CAP_START_NANOS.toDouble()) * factor
        var capEnd = (if (tripod) TRIPOD_CAP_END_NANOS.toDouble()
            else HANDHELD_CAP_END_NANOS.toDouble()) * factor
        if (motionCapNanos != null && motionCapNanos > 0L && motionCapNanos.toDouble() < capEnd) {
            capEnd = maxOf(capStart, motionCapNanos.toDouble())
        }
        capEnd = min(capEnd, sensorMax.toDouble())
        capStart = min(capStart, capEnd)
        val capStartNs = capStart.toLong().coerceIn(shutterMin, sensorMax)
        val capEndNs = capEnd.toLong().coerceIn(capStartNs, sensorMax)
        val dynamicCap = PhotonExposureRules.rampCap(energy, isoMin, capStartNs, capEndNs)
        val effectiveCap = dynamicCap.toLong().coerceIn(shutterMin, sensorMax)
        val neededIso = energy / effectiveCap
        var outIso = ceil(neededIso).toInt().coerceIn(isoMin, isoMax)
        var time = (energy / outIso).toLong()
        if (time > effectiveCap) time = effectiveCap // ISO pinned at analog max; digital gain covers the rest
        if (time < shutterMin) {
            time = shutterMin
            outIso = ceil(energy / time).toInt().coerceIn(isoMin, isoMax)
        }
        // PhotonCamera night ReduceIso: needed ISO past 12700/7000 x the analog
        // max trades for shutter time — but only while the frame is still
        // enough (no finite motion cap) and the halved ISO still fits analog,
        // so the doubled shutter keeps the full energy.
        val still = motionCapNanos == null || motionCapNanos == Long.MAX_VALUE
        if (still && neededIso >= PhotonExposureRules.NIGHT_REDUCE_ISO_RATIO * isoMax) {
            val halved = ceil(neededIso / 2).toInt()
            if (halved in isoMin..isoMax && time * 2 <= sensorMax) {
                time *= 2
                outIso = halved
            }
        }
        return Pair(outIso, time)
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
