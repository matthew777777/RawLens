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
        val p = split(400, sec / 100) // energy = 4 ms at ISO 1000 equiv, below 1/8 @ 50
        assertEquals(50, p.iso)
        assertEquals(sec / 100 * 8, p.exposureNanos)
    }

    @Test fun darkHandheldCapsAtOneThird() {
        val p = split(6400, sec / 15) // very dark
        assertEquals(NightExposure.HANDHELD_CAP_END_NANOS, p.exposureNanos)
        val energy = 6400.0 * (sec / 15)
        assertTrue(p.iso * p.exposureNanos >= energy * 0.99)
    }

    @Test fun tripodGoesLong() {
        val p = split(6400, sec / 15, tripod = true)
        assertTrue(p.exposureNanos > NightExposure.HANDHELD_CAP_END_NANOS)
        assertTrue(p.exposureNanos <= NightExposure.TRIPOD_CAP_END_NANOS)
    }

    @Test fun teleLensShortensCap() {
        val wide = split(6400, sec / 15)
        val tele = split(6400, sec / 15, scale = NightExposure.focalScale(70f))
        assertTrue(tele.exposureNanos < wide.exposureNanos)
    }

    @Test fun neverShortensProgramShutter() {
        val p = split(100, sec / 2)
        assertEquals(sec / 2, p.exposureNanos)
    }

    @Test fun tripodDetectorNeedsStillWindow() {
        val d = NightExposure.TripodDetector()
        assertTrue(!d.onMotion(0L, 0.001f))
        assertTrue(d.onMotion(2 * sec, 0.001f))
        assertTrue(!d.onMotion(3 * sec, 0.2f))
    }
}
