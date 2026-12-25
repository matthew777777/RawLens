// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HighlightFramesTest {
    private val base = SensorExposure(400, 8_000_000L)

    @Test fun shutterShortensFirstThenIso() {
        assertEquals(SensorExposure(400, 1_000_000L), HighlightFrames.shorten(base, -3f, 10_000L, 50))
        assertEquals(SensorExposure(200, 250_000L), HighlightFrames.shorten(base, -6f, 250_000L, 50))
        assertEquals(SensorExposure(50, 8_000_000L), HighlightFrames.shorten(base, -6f, 9_000_000L, 50))
    }

    @Test fun shortFramesGoLastInOrder() {
        val (order, short) = HighlightFrames.shortLast(listOf(8.0, 8.0, 1.0, 0.125, 8.0, 7.9)) { it }
        assertEquals(listOf(8.0, 8.0, 8.0, 7.9, 1.0, 0.125), order)
        assertEquals(2, short)
        assertEquals(0, HighlightFrames.shortLast(listOf(8.0, 7.9)) { it }.second)
        assertEquals(0, HighlightFrames.shortLast(emptyList<Double>()) { it }.second)
    }

    @Test fun meterMustBeFreshAndMatch() {
        val m = HighlightFrames.Meter(3, "0", 1_000L, 400, 8_000_000L, 0.01f)
        assertTrue(m.fits(3, "0", 1_500L, base))
        assertFalse(m.fits(3, "0", 2_000L, base))
        assertFalse(m.fits(4, "0", 1_500L, base))
        assertFalse(m.fits(3, "2", 1_500L, base))
        assertFalse(m.fits(3, "0", 1_500L, SensorExposure(800, 8_000_000L)))
    }

    @Test fun fewHotPixelsAreNotClipping() {
        assertEquals(0f, HighlightFrames.clipped(intArrayOf(3, 0, 0, 3), IntArray(4) { 1000 }), 0f)
        val bins = Array(4) { IntArray(256).also { it[40] = 990 } }
        assertEquals(0f, HighlightFrames.clipped(bins), 0f)
        bins[2][255] = 10
        assertEquals(0.01f, HighlightFrames.clipped(bins), 1e-6f)
        assertEquals(0.05f, HighlightFrames.clipped(intArrayOf(3, 50, 0, 3), IntArray(4) { 1000 }), 1e-6f)
    }
}
