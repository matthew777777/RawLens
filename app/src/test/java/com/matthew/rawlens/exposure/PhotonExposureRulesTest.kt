// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** PhotonCamera IsoExpoSelector numbers, checked against hand-worked cases. */
class PhotonExposureRulesTest {
    private val sec = 1_000_000_000L

    @Test fun dynamicFactorMatchesPhotonCamera() {
        // 24 mm, average hand (shakiness 100): 1x. Steady hand (25): 4x -> clamp 2.5 (quarter stops).
        assertEquals(1.0, PhotonExposureRules.dynamicFactor(24.0, 1.0, false, 100.0), 1e-9)
        assertEquals(2.378, PhotonExposureRules.dynamicFactor(24.0, 1.0, false, 25.0), 0.01)
        // Shaky (400): 0.25x. 120 mm without OIS: 0.2x.
        assertEquals(0.25, PhotonExposureRules.dynamicFactor(24.0, 1.0, false, 400.0), 1e-9)
        assertEquals(0.2, PhotonExposureRules.dynamicFactor(120.0, 1.0, false, 100.0), 0.02)
        // OIS: 8/EFL >= 1/15 s up to 120 mm keeps the focal term at 1; 240 mm halves it.
        assertEquals(1.0, PhotonExposureRules.dynamicFactor(120.0, 1.0, true, 100.0), 1e-9)
        assertEquals(0.5, PhotonExposureRules.dynamicFactor(240.0, 1.0, true, 100.0), 1e-9)
        // No gyro: focal only.
        assertEquals(1.0, PhotonExposureRules.dynamicFactor(24.0, 1.0, false, null), 1e-9)
    }

    @Test fun photoCapsHoldTheEndAtOneFifteenth() {
        assertEquals(sec / 30 to sec / 15, PhotonExposureRules.photoCaps(1.0))
        // Steady hands: the ramp starts at 1/15 s (lower ISO sooner), never past it.
        assertEquals(sec / 15 to sec / 15, PhotonExposureRules.photoCaps(2.5))
        val shaky = PhotonExposureRules.photoCaps(0.25)
        assertEquals(sec / 60, shaky.second)
        assertEquals(sec / 120, shaky.first)
    }

    @Test fun theHeldFactorIgnoresSmallChanges() {
        val hold = PhotonExposureRules.FactorHold()
        assertEquals(1.0, hold.update("0", 1.0), 0.0)
        assertEquals(1.0, hold.update("0", Math.pow(2.0, -0.25)), 0.0)
        assertEquals(1.0, hold.update("0", Math.pow(2.0, 0.25)), 0.0)
        val shaky = Math.pow(2.0, -0.5)
        assertEquals(shaky, hold.update("0", shaky), 0.0)
        assertEquals(shaky, hold.update("0", Math.pow(2.0, -0.25)), 0.0)
        // Another lens takes its own value at once.
        assertEquals(Math.pow(2.0, -0.25), hold.update("2", Math.pow(2.0, -0.25)), 0.0)
    }

    @Test fun rampSlidesOverFourStops() {
        val start = sec / 30; val end = sec / 15
        val atStart = start.toDouble() * 100
        assertEquals(start.toDouble(), PhotonExposureRules.rampCap(atStart, 100, start, end), 1.0)
        assertEquals(start * Math.sqrt(2.0), PhotonExposureRules.rampCap(atStart * 4, 100, start, end), 10.0)
        assertEquals(end.toDouble(), PhotonExposureRules.rampCap(atStart * 64, 100, start, end), 1.0)
    }

    @Test fun reduceIsoDoublesShutterPastTheRatio() {
        // ISO 1600 (analog max) x 5 digital = 8000 >= 4.23 x 1600: 1/15 -> 2/15 s, gain 2.5.
        val r = PhotonExposureRules.reduceIso(1600, sec / 15, 5f, 1600, 50, sec, PhotonExposureRules.PHOTO_REDUCE_ISO_RATIO)
        assertEquals(2 * (sec / 15), r.exposureNanos)
        assertEquals(1600, r.iso)
        assertEquals(2.5f, r.digitalGain, 1e-6f)
        // Below the ratio, or past the sensor's longest shutter: unchanged.
        val low = PhotonExposureRules.reduceIso(1600, sec / 15, 4f, 1600, 50, sec, PhotonExposureRules.PHOTO_REDUCE_ISO_RATIO)
        assertEquals(sec / 15, low.exposureNanos)
        val long = PhotonExposureRules.reduceIso(1600, sec / 15, 5f, 1600, 50, sec / 10, PhotonExposureRules.PHOTO_REDUCE_ISO_RATIO)
        assertEquals(sec / 15, long.exposureNanos)
        assertTrue(PhotonExposureRules.NIGHT_REDUCE_ISO_RATIO < PhotonExposureRules.PHOTO_REDUCE_ISO_RATIO)
    }

    @Test fun autoSafeStartFollowsTheScaledRamp() {
        val l = ProgramAeSolver.resolveLimits(ProgramAeProfile(useAutoSafeShutter = true), 50, 6400, 10_000L, 2 * sec,
            autoSafeStartNanos = { sec / 15 }) { sec / 15 }!!
        assertEquals(sec / 15, l.shutterStartNanos)
        val fixed = ProgramAeSolver.resolveLimits(ProgramAeProfile(useAutoSafeShutter = true, shutterMaxNanos = sec / 4),
            50, 6400, 10_000L, 2 * sec, autoSafeStartNanos = { sec / 15 }) { sec / 15 }!!
        assertEquals("an explicit max keeps the 1/30 s start", sec / 30, fixed.shutterStartNanos)
    }
}
