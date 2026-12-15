// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NightExposureTest {
    private val sec = 1_000_000_000L

    private fun split(iso: Int, ns: Long, tripod: Boolean = false, factor: Double = 1.0) =
        NightExposure.split(iso, ns, 50, 6400, 10_000L, 4 * sec, tripod, factor)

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
        // The PhotonCamera curve itself (1/8 s -> 1/3 s over 4 stops), within
        // the sub-1% the integer-ISO ceiling truncation (exposure = energy/iso) costs.
        val photon = PhotonExposureRules.rampCap(iso.toDouble() * ns, 50,
            PhotonExposureRules.NIGHT_CAP_START_NANOS, NightExposure.HANDHELD_CAP_END_NANOS)
        assertTrue(p.exposureNanos >= (photon * 0.99).toLong())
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
        // At the 2 s cap, modulo the energy/iso truncation PhotonCamera also takes.
        val p = split(51200, sec / 15, tripod = true)
        assertTrue(p.exposureNanos in (2 * sec - 2_000_000L)..(2 * sec))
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
        val tele = split(51200, sec / 15,
            factor = PhotonExposureRules.dynamicFactor(70.0, 1.0, false, null))
        assertTrue(tele.exposureNanos < wide.exposureNanos)
    }

    @Test fun dynamicFactorScalesHandheldCapsDown() {
        // Shaky hand: PhotonCamera factor 0.25 -> caps 1/32 s -> 1/12 s.
        val shaky = split(51200, sec / 15, factor = 0.25)
        assertEquals(83_333_333L, shaky.exposureNanos)
        // A factor above 1 never extends handheld night caps (PhotonCamera clamp).
        val steady = split(51200, sec / 15, factor = 2.0)
        assertEquals(NightExposure.HANDHELD_CAP_END_NANOS, steady.exposureNanos)
    }

    @Test fun curveCanShortenPreviewPair() {
        // PhotonCamera re-splits freely: a long low-ISO preview pair lands on the curve.
        val p = split(100, sec / 2)
        assertTrue(p.exposureNanos < sec / 2)
        assertTrue(p.iso > 100)
    }

    @Test fun reduceIsoDoublesShutterWhenStillHandheld() {
        // Needs ISO 12800 at the 1/3 s cap = 2x analog max: ReduceIso -> 2/3 s at ISO 6400.
        val p = NightExposure.split(51200, sec / 12, 50, 6400, 10_000L, 4 * sec, tripod = false,
            motionCapNanos = Long.MAX_VALUE)
        assertEquals(6400, p.iso)
        assertEquals(666_666_666L, p.exposureNanos)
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

    @Test fun motionCapShortensOnlyDownToPhotonCapStart() {
        // ~30 lux scene (ISO 400 x 1/15 s): the curve stops short of the cap.
        val ramp = NightExposure.split(400, 66_666_666L, 100, 6400, 10_000L, 2 * sec, tripod = false)
        val still = NightExposure.split(400, 66_666_666L, 100, 6400, 10_000L, 2 * sec, tripod = false,
            motionCapNanos = Long.MAX_VALUE)
        val moving = NightExposure.split(400, 66_666_666L, 100, 6400, 10_000L, 2 * sec, tripod = false,
            motionCapNanos = 30_000_000L)
        assertTrue(ramp.exposureNanos < NightExposure.HANDHELD_CAP_END_NANOS)
        assertEquals(ramp.exposureNanos, still.exposureNanos)
        // A finite motion cap stops at PhotonCamera's cap start (1/8 s), never below:
        // unbounded, it traded several times too much shutter for gain on-device.
        assertTrue(moving.exposureNanos <= PhotonExposureRules.NIGHT_CAP_START_NANOS)
        assertTrue(moving.exposureNanos > PhotonExposureRules.NIGHT_CAP_START_NANOS - 2_000_000L)
        assertTrue(moving.iso > ramp.iso)
    }
}
