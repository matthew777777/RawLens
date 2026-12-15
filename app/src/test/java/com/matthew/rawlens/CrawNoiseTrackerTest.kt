// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CrawNoiseTrackerTest {
    private val ms = 1_000_000L
    private val tracker = CrawNoiseTracker(64.0, 1023, denoised = true)

    private fun answer(f: CrawNoiseTracker.Frame, gain: Double, readVar: Double, ok: Boolean = true) {
        assertTrue(f.measure)
        f.native[7] = if (ok) 1.0 else 0.0; f.native[8] = gain; f.native[9] = readVar
        f.finish()
    }
    private fun gain(f: CrawNoiseTracker.Frame) = f.native[2]
    private fun read(f: CrawNoiseTracker.Frame) = f.native[3]

    @Test fun denoisedIsLosslessUntilMeasuredThenOncePerSecond() {
        val first = tracker.next(0, 400, null)
        assertEquals(-1.0, gain(first), 0.0)
        assertFalse("one measurement at a time", tracker.next(500 * ms, 400, null).measure)
        answer(first, 0.1, 2.0)
        val second = tracker.next(600 * ms, 400, null)
        assertFalse(second.measure)
        assertEquals(0.1, gain(second), 1e-12)
        assertEquals(2.0, read(second), 1e-12)
        assertTrue(tracker.next(1000 * ms, 400, null).measure)
    }

    @Test fun followsIsoDownButNeverUp() {
        answer(tracker.next(0, 800, null), 0.2, 4.0)
        val low = tracker.next(10 * ms, 200, null)
        assertEquals(0.05, gain(low), 1e-12)
        assertEquals(0.25, read(low), 1e-12)
        val high = tracker.next(20 * ms, 3200, null)
        assertEquals(0.2, gain(high), 1e-12)
        assertEquals(4.0, read(high), 1e-12)
        assertTrue("an ISO change measures early", tracker.next(250 * ms, 3200, null).measure)
    }

    @Test fun failedMeasurementKeepsTheModelAndRetries() {
        answer(tracker.next(0, 400, null), 9.0, 9.0, ok = false)
        assertEquals(-1.0, gain(tracker.next(100 * ms, 400, null)), 0.0)
        answer(tracker.next(500 * ms, 400, null), 0.1, 2.0)
        answer(tracker.next(1500 * ms, 400, null), 9.0, 9.0, ok = false)
        assertEquals(0.1, gain(tracker.next(1600 * ms, 400, null)), 1e-12)
    }

    @Test fun textureRaisesSlowlyAndDropsApplyAtOnce() {
        answer(tracker.next(0, 400, null), 0.1, 2.0)
        answer(tracker.next(1000 * ms, 400, null), 0.5, 2.0)
        assertEquals(0.2, gain(tracker.next(1100 * ms, 400, null)), 1e-12)
        answer(tracker.next(2000 * ms, 400, null), 0.05, 1.0)
        assertEquals(0.05, gain(tracker.next(2100 * ms, 400, null)), 1e-12)
    }

    @Test fun profileIsAnUpperLimitAndReplacesAMissingIso() {
        val f = tracker.next(0, null, doubleArrayOf(2e-4, 1e-6, 1e-4, 2e-6))
        assertEquals(1e-4 * 959, f.native[4], 1e-12)
        assertEquals(1e-6 * 959 * 959, f.native[5], 1e-9)
        answer(f, 0.08, 1.0)
        assertEquals(0.04, gain(tracker.next(10 * ms, null, doubleArrayOf(5e-5, 1e-6))), 1e-12)
        // Broken profiles are ignored; without ISO the frame stays lossless.
        val broken = tracker.next(20 * ms, null, doubleArrayOf(Double.NaN, 0.0))
        assertEquals(-1.0, broken.native[4], 0.0)
        assertEquals(-1.0, gain(broken), 0.0)
    }

    @Test fun isoLimitsTheModelAndHalfOfItReplacesAMissingMeasurement() {
        val full = CrawNoiseTracker(64.0, 1023).next(0, 1000, null)
        assertEquals(3e-4 * 959, full.native[4], 1e-9)
        assertEquals(full.native[4] / 2, gain(full), 1e-12)
        assertTrue(read(full) < full.native[5])
        val binned = CrawNoiseTracker(64.0, 1023, CrawNoiseTracker.BINNED_RGB).next(0, 1000, null)
        assertEquals(full.native[4] / 4, binned.native[4], 1e-12)
        // A profile below the limit wins.
        assertEquals(1e-5 * 959, CrawNoiseTracker(64.0, 1023).next(0, 1000, doubleArrayOf(1e-5, 0.0)).native[4], 1e-12)
    }

    @Test fun unmeasurableScenesAreTriedLessOften() {
        var now = 0L
        var tries = 0
        while (now < 20_000 * ms) {
            val f = tracker.next(now, 400, null)
            if (f.measure) { answer(f, 0.0, 0.0, ok = false); tries++ }
            now += 33 * ms
        }
        assertTrue("$tries tries in 20 s", tries in 7..9)
    }

    @Test fun recordsTheModelBehindTheStepTable() {
        val first = tracker.next(0, 400, null)
        assertEquals("lossless frame has no model", null, first.modelJson())
        first.native[10] = 1.0; first.native[11] = 0.1; first.native[12] = 2.0
        answer(first, 0.1, 2.0)
        assertEquals("""{"read_var":2.00000,"gain":0.100000,"black":64.0000,"source":"estimated"}""", first.modelJson())
        val guess = CrawNoiseTracker(64.0, 1023).next(0, 400, null)
        guess.native[10] = 1.0; guess.native[11] = 0.01; guess.native[12] = 1.0
        assertTrue(guess.modelJson()!!.endsWith("\"source\":\"platform\"}"))
        guess.native[11] = Double.NaN
        assertEquals(null, guess.modelJson())
    }
}
