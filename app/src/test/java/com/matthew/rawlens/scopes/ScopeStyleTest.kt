// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScopeStyleTest {
    @Test
    fun curveIsSmoothFlatAndIgnoresTheEndBins() {
        val out = FloatArray(256)
        ScopeStyle.histogramCurve(IntArray(256) { if (it == 0 || it == 255) 100000 else 40 }, out)
        for (value in out) assertEquals(40f, value, 1e-3f)
        ScopeStyle.histogramCurve(IntArray(256) { if (it % 2 == 0) 80 else 0 }, out)
        for (bin in 20..235) assertEquals(40f, out[bin], 1f)
    }

    @Test
    fun clippingNeedsMoreThanAFewSamples() {
        assertFalse(ScopeStyle.isClipped(IntArray(256)))
        assertFalse(ScopeStyle.isClipped(IntArray(256).also { it[100] = 9990; it[255] = 10 }))
        assertTrue(ScopeStyle.isClipped(IntArray(256).also { it[100] = 9900; it[255] = 100 }))
        assertEquals(ScopeStyle.RED, ScopeStyle.mix(booleanArrayOf(true, false, false)))
        assertEquals(0xFFFFFFFF.toInt(), ScopeStyle.mix(booleanArrayOf(true, true, true)))
    }

    /** One column with [r], [g], [b] of its 480 points at the only shared level. */
    private fun cell(r: Int, g: Int, b: Int): Int {
        val levels = ScopeSampler.WAVE_LEVELS
        val counts = arrayOf(r, g, b).map { n -> IntArray(levels).also { it[levels - 1] = n; it[0] = 480 - n } }
        return IntArray(levels).also { ScopeStyle.paintWaveform(counts.toTypedArray(), 1, levels, it) }[0]
    }

    @Test
    fun waveformUsesPurePrimariesInProportionToTheCount() {
        assertEquals(0, cell(0, 0, 0))
        assertEquals(0xFFFFFFFF.toInt(), cell(200, 200, 200))
        assertEquals(0xFFFFFF00.toInt(), cell(200, 200, 0))
        val one = cell(0, 0, 1)
        assertEquals(0x0000FF, one and 0xFFFFFF)
        assertTrue("a single point is a visible tint", (one ushr 24) in 12..40)
        assertEquals(3f, (cell(0, 0, 3) ushr 24) / (one ushr 24).toFloat(), 0.2f)
    }

    @Test
    fun whiteLevelIsPaintedAtTheTop() {
        val columns = 160
        val levels = 101
        val counts = Array(3) { IntArray(columns * levels) }
        for (column in 0 until columns) counts[1][column * levels + levels - 1] = 9
        val out = IntArray(columns * levels)
        ScopeStyle.paintWaveform(counts, columns, levels, out)
        for (x in 0 until columns) {
            assertEquals(0xFF00FF00.toInt(), out[x])
            assertEquals(0, out[(levels - 1) * columns + x])
        }
    }
}
