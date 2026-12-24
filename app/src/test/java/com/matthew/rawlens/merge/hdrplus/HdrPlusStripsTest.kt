// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class HdrPlusStripsTest {
    @Test fun wholeFrameWhenItFits() {
        val w = HdrPlusStrips.windows(3120, 3120)
        assertEquals(listOf(HdrPlusStrips.Window(0, 3120, 0, 0, 3120)), w)
        assertEquals(1, HdrPlusStrips.windows(3000, 5000).size)
    }

    @Test fun windowsCoverAlignedAndOverlap() {
        for (height in listOf(2000, 3000, 3060, 3120, 3472, 4624, 6144, 8160)) {
            for (maxRows in listOf(1024, 1100, 1500, 2048, 2600)) {
                val ws = HdrPlusStrips.windows(height, maxRows)
                if (maxRows >= height) continue
                // Every output row written exactly once outside blend bands, in order, ending at the frame.
                assertEquals(0, ws.first().writeBegin)
                assertEquals(height, ws.last().writeEnd)
                assertEquals(height, ws.last().y0 + ws.last().rows)
                for ((k, w) in ws.withIndex()) {
                    assertEquals("start aligned", 0, w.y0 % HdrPlusStrips.ROW_ALIGN)
                    assertTrue("even rows", w.rows % 2 == 0)
                    assertTrue("write inside window", w.writeBegin >= w.y0 && w.writeEnd <= w.y0 + w.rows)
                    if (k < ws.size - 1) assertTrue("window rows <= max ($height/$maxRows)", w.rows <= maxRows)
                    if (k > 0) {
                        val prev = ws[k - 1]
                        assertEquals(prev.writeEnd, w.blendEnd)
                        assertTrue(prev.y0 + prev.rows - w.y0 >= HdrPlusStrips.MIN_OVERLAP)
                        // The blend band stays well inside both windows.
                        assertTrue(w.writeBegin - w.y0 >= 64)
                        assertTrue(prev.y0 + prev.rows - w.blendEnd >= 64)
                    }
                }
            }
        }
    }

    @Test fun stitchReproducesAConstantAndBlendsLinearly() {
        val width = 8
        val height = 3120
        val ws = HdrPlusStrips.windows(height, 1300)
        assertTrue(ws.size >= 3)
        val full = FloatArray(width * height) { Float.NaN }
        for (w in ws) HdrPlusStrips.write(full, width, w, FloatArray(width * w.rows) { 0.25f })
        full.forEach { assertEquals(0.25f, it, 0f) }
        // Each window = its own index: the blend band ramps from the previous index to this one.
        val ramp = FloatArray(width * height)
        for ((k, w) in ws.withIndex()) HdrPlusStrips.write(ramp, width, w, FloatArray(width * w.rows) { k.toFloat() })
        val b = ws[1]
        assertEquals(0f, ramp[(b.writeBegin - 1) * width], 0f)
        assertTrue(ramp[b.writeBegin * width] in 0f..0.05f)
        assertTrue(ramp[(b.blendEnd - 1) * width] in 0.95f..1f)
        assertEquals(1f, ramp[b.blendEnd * width], 0f)
    }

    @Test fun fitRowsPicksTallestFittingWindow() {
        val need = { rows: Int -> rows * 10.0 }
        assertEquals(3000, HdrPlusStrips.fitRows(3000, 40_000.0, need))
        assertEquals(1600, HdrPlusStrips.fitRows(3000, 16_000.0, need))
        assertEquals(1024, HdrPlusStrips.fitRows(3000, 10_300.0, need))
        assertNull(HdrPlusStrips.fitRows(3000, 10_000.0, need))
    }

    @Test fun mapsSliceWholeCellRows() {
        val mw = 3
        val mh = 10
        val maps = FloatArray(2 * mw * mh) { it.toFloat() }
        val w = HdrPlusStrips.Window(y0 = 128, rows = 100, writeBegin = 0, blendEnd = 0, writeEnd = 0)
        val s = HdrPlusStrips.sliceMaps(maps, 2, mw, mh, w, 32)
        // cells 4..7 (ceil(100 / 32) = 4 rows) of each frame
        assertEquals(2 * 4 * mw, s.size)
        assertEquals(maps[4 * mw], s[0], 0f)
        assertEquals(maps[mw * mh + 4 * mw], s[4 * mw], 0f)
        assertEquals(maps[mw * mh + 7 * mw + 2], s.last(), 0f)
    }
}
