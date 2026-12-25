// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ExposureQualityTest {
    private val limits = ExposureBalanceLimits(50, 6400, 100_000L, 66_666_666L, 33_333_333L)
    private val indoor = 400.0 * 33e6

    /** Pixels per 1000 at each level (bin of 256). */
    private fun bins(vararg parts: Pair<Int, Int>) = Array(4) { IntArray(256).also { b -> parts.forEach { (at, n) -> b[at] += n } } }
    private val room = bins(7 to 300, 33 to 500, 102 to 200)
    private val window = bins(12 to 350, 33 to 350, 255 to 300)
    private val lamp = bins(7 to 300, 33 to 695, 255 to 5)

    private fun conditions(speed: Double?, frames: Int = 1, protect: Boolean = true, flicker: Long = 0L) =
        ExposureQuality.Conditions(
            // ~6000 electrons full scale at ISO 50.
            ExposureQuality.Noise(400 / 50.0 / 6000, 2e-7 * 64 + 2e-6, 400), speed, 0.006, frames, protect, flicker)

    private fun plan(frame: Array<IntArray>, c: ExposureQuality.Conditions, fixed: Long = 0L) =
        ExposureQuality.plan(frame, room, indoor, indoor, limits, c, fixed)!!

    @Test fun readNoiseLimitedBestShutterIsNightSightsRule() {
        // SNR grows with t: the best t of t x contrast(t) is B / v.
        val best = (1..400).maxByOrNull { it / 1e3 * ExposureQuality.blurContrast(0.1, it / 1e3, 0.006) }!!
        assertEquals(0.006 / 0.1, best / 1e3, 0.001)
    }

    @Test fun movingSubjectsGetAShorterShutter() {
        val still = plan(room, conditions(0.0)).shutterNanos!!
        val walking = plan(room, conditions(0.2)).shutterNanos!!
        val running = plan(room, conditions(0.6)).shutterNanos!!
        assertTrue("$still $walking $running", still > walking && walking > running)
        assertTrue("$running", running in 5_000_000L..12_000_000L)
    }

    @Test fun mergingNeverAsksForALongerShutter() {
        assertTrue(plan(room, conditions(0.2, frames = 8)).shutterNanos!! <=
            plan(room, conditions(0.2, frames = 1)).shutterNanos!!)
    }

    @Test fun protectsAWindowButNotALampOrAPlainRoom() {
        assertTrue(plan(window, conditions(0.0, frames = 8)).offsetEv <= -0.5)
        assertEquals(0.0, plan(lamp, conditions(0.0, frames = 8)).offsetEv, 0.0)
        assertEquals(0.0, plan(room, conditions(0.0, frames = 8)).offsetEv, 0.0)
        assertEquals(0.0, plan(window, conditions(0.0, frames = 8, protect = false)).offsetEv, 0.0)
    }

    @Test fun unknownMotionOrTheUsersShutterLeaveTheShutterAlone() {
        assertNull(plan(room, conditions(null)).shutterNanos)
        assertNull(plan(room, conditions(0.6), fixed = 10_000_000L).shutterNanos)
    }

    @Test fun keepsOneLampPeriod() {
        assertTrue(plan(room, conditions(5.0, flicker = 10_000_000L)).shutterNanos!! >= 10_000_000L)
    }

    @Test fun handShakeIsNotCountedTwice() {
        // The shake limit is down to 23 ms; what was measured decides, up to the lens limit.
        val shaking = limits.copy(shutterMaxNanos = 23_000_000L, shutterStartNanos = 11_000_000L, darkShutterNanos = 66_666_666L)
        fun shutter(l: ExposureBalanceLimits, speed: Double) =
            ExposureQuality.plan(room, room, indoor, indoor, l, conditions(speed))!!.shutterNanos!!
        for (speed in listOf(0.0, 0.05, 0.1, 0.2, 0.6)) assertEquals("$speed", shutter(limits, speed), shutter(shaking, speed))
        assertEquals(66_666_666L, shutter(shaking, 0.0))
        // Without a motion reading the shake limit stays in charge.
        assertNull(ExposureQuality.plan(room, room, indoor, indoor, shaking, conditions(null))!!.shutterNanos)
    }

    @Test fun underALampOnlyWholePeriodsAreChosen() {
        val period = 10_000_000L
        for (i in 1..12) {
            val speed = i * 0.05
            val lamp = plan(room, conditions(speed, flicker = period)).shutterNanos!!
            assertTrue("$speed $lamp", lamp == limits.shutterMaxNanos || lamp % period == 0L)
        }
        // About 19 ms without a lamp: must become 20, not 10 ms.
        assertEquals(20_000_000L, plan(room, conditions(0.23, flicker = period)).shutterNanos)
    }

    @Test fun aSkyThatStaysWhiteDoesNotMakeTheChoiceHunt() {
        var held: Double? = null
        var offset = 0.0
        val seen = ArrayList<Double>()
        repeat(40) {
            val taken = indoor * Math.pow(2.0, offset)
            val scale = Math.pow(2.0, offset)
            fun at(level: Double) = (level * scale * 256).toInt().coerceIn(0, 255)
            val frame = bins(at(0.05) to 350, at(0.13) to 350, at(8.0) to 300)
            val subject = bins(at(0.03) to 300, at(0.13) to 500, at(0.4) to 200)
            val p = ExposureQuality.plan(frame, subject, taken, indoor, limits, conditions(0.05, frames = 8), 0L, held)!!
            held = p.offsetEv
            offset += 0.3 * (p.offsetEv - offset)
            seen += p.offsetEv
        }
        assertEquals("$seen", 1, seen.takeLast(20).distinct().size)
        assertTrue("$seen", seen.last() < 0.0)
    }
}
