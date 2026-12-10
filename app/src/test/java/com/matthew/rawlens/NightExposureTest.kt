// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NightExposureTest {
    private val sec = 1_000_000_000L

    private fun split(iso: Int, ns: Long, tripod: Boolean = false, scale: Double = 1.0) =
        NightExposure.split(iso, ns, 50, 6400, 10_000L, 4 * sec, tripod, scale)

    @Test fun brightSceneKeepsEnergyAtBaseIso() {
        // ISO 400 x 1/100 s at f/1.8 = ~200 lux: above 100 lux gain stays minimal.
        val p = split(400, sec / 100)
        assertEquals(50, p.iso)
        assertEquals(sec / 100 * 8, p.exposureNanos)
    }

    @Test fun luxFollowsTheMeteredPair() {
        // f/1.8, ISO 100, 1 s: EV100 = log2(3.24), lux = 2.5 * 3.24 = 8.1.
        assertEquals(8.1, NightExposure.sceneLux(100.0, 1.8), 1e-9)
    }

    @Test fun midLuxRampsBetweenBaseTimeAndCap() {
        // ~30 lux: inside both ramps, so shorter than the cap.
        val iso = 6400
        val ns = (NightExposure.sceneLux(1.0, 1.8) / 30.0 / iso * sec).toLong()
        val p = split(iso, ns)
        assertTrue(p.exposureNanos < NightExposure.HANDHELD_CAP_END_NANOS)
        assertTrue(p.exposureNanos > ns)
        // Never shorter than PhotonCamera's night ramp (1/8 s -> 1/3 s over 4 stops).
        val photon = PhotonExposureRules.rampCap(iso.toDouble() * ns, 50,
            PhotonExposureRules.NIGHT_CAP_START_NANOS, NightExposure.HANDHELD_CAP_END_NANOS)
        assertTrue(p.exposureNanos >= photon.toLong() - 1)
        // Darker scene -> longer time.
        val darker = split(iso, ns * 4)
        assertTrue(darker.exposureNanos > p.exposureNanos)
    }

    @Test fun burstLastsAtMostSixSeconds() {
        assertEquals(6, NightExposure.burstFrames(15, sec))
        assertEquals(15, NightExposure.burstFrames(15, sec / 10))
        assertEquals(2, NightExposure.burstFrames(8, 4 * sec))
        assertEquals(1, NightExposure.burstFrames(1, 4 * sec))
    }

    // Metered ISO 51200 (incl. PROGRAM digital gain) x 1/15 s at f/1.8 = ~0.24 lux: past 0.3 lux.
    @Test fun darkHandheldCapsAtOneThird() {
        val p = split(51200, sec / 15)
        assertEquals(NightExposure.HANDHELD_CAP_END_NANOS, p.exposureNanos)
        assertEquals(6400, p.iso) // sensor max; digital gain covers the rest
    }

    @Test fun tripodGoesToTwoSeconds() {
        val p = split(51200, sec / 15, tripod = true)
        assertEquals(2 * sec, p.exposureNanos)
    }

    @Test fun tripodReduceIsoDoublesPastTheCapWhenStill() {
        // Needs ISO 12800 at 2 s = 2 x the (analog) max: PhotonCamera night ReduceIso -> 4 s.
        val p = split(51200, sec / 2, tripod = true)
        assertEquals(4 * sec, p.exposureNanos)
        assertEquals(6400, p.iso)
        // Not with a subject moving, and never handheld.
        val moving = NightExposure.split(51200, sec / 2, 50, 6400, 10_000L, 4 * sec, true, motionCapNanos = sec)
        assertEquals(sec, moving.exposureNanos)
        assertEquals(NightExposure.HANDHELD_CAP_END_NANOS, split(409600, sec / 15).exposureNanos)
    }

    @Test fun teleLensShortensCap() {
        val wide = split(51200, sec / 15)
        val tele = split(51200, sec / 15, scale = NightExposure.focalScale(70f))
        assertTrue(tele.exposureNanos < wide.exposureNanos)
    }

    @Test fun neverShortensProgramShutter() {
        val p = split(100, sec / 2)
        assertEquals(sec / 2, p.exposureNanos)
    }

    private fun feed(d: NightExposure.TripodDetector, from: Long, to: Long, rate: Float) {
        var t = from
        while (t < to) { d.onMotion(t, rate); t += sec / 30 }
    }

    @Test fun tripodDetectorNeedsStillWindow() {
        val d = NightExposure.TripodDetector()
        assertTrue(!d.onMotion(0L, 0.001f))
        feed(d, 0L, 2 * sec, 0.001f)
        assertTrue(d.isTripod(2 * sec))
        // Shaking for longer than the tap mask ends tripod mode.
        feed(d, 2 * sec, 3 * sec, 0.2f)
        assertTrue(!d.isTripod(3 * sec))
    }

    @Test fun shutterTapDoesNotCancelTripod() {
        val d = NightExposure.TripodDetector()
        feed(d, 0L, 2 * sec, 0.001f)
        // The press jolts the phone for the last 0.3 s before the shutter fires.
        feed(d, 2 * sec, 2 * sec + 3 * sec / 10, 0.5f)
        assertTrue(d.isTripod(2 * sec + 3 * sec / 10))
    }

    @Test fun motionCapReplacesTheRampBothWays() {
        // ~30 lux scene (ISO 400 x 1/15 s): both static ramps stop short of the cap.
        val ramp = NightExposure.split(400, 66_666_666L, 100, 6400, 10_000L, 2 * sec, tripod = false)
        val still = NightExposure.split(400, 66_666_666L, 100, 6400, 10_000L, 2 * sec, tripod = false,
            motionCapNanos = Long.MAX_VALUE)
        val moving = NightExposure.split(400, 66_666_666L, 100, 6400, 10_000L, 2 * sec, tripod = false,
            motionCapNanos = 30_000_000L)
        assertTrue(ramp.exposureNanos < NightExposure.HANDHELD_CAP_END_NANOS)
        assertTrue(still.exposureNanos > ramp.exposureNanos)
        assertEquals("still: base ISO", 100, still.iso)
        assertEquals(30_000_000L, moving.exposureNanos)
        assertTrue(moving.iso > 400)
    }
}
