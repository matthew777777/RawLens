// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class FullSizeBinnedGuardTest {
    private val w = 6400
    private val h = 4800

    private fun view(bytes: ByteBuffer) = RawImageView(w, h, ImageFormat.RAW_SENSOR, 0L, null, bytes, w * 2, 2, 1)

    private fun pattern(i: Int) = (64 + i % 900).toShort()

    /** OnePlus layout: binned rows written tightly, whole picture in the top quarter of the rows. */
    @Test fun tightPackedBinnedFrameIsRepaired() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        for (i in 0 until w * h / 4) shorts.put(i, pattern(i))
        val repaired = FullSizeBinnedGuard.check(view(buf))!!
        assertEquals(w / 2, repaired.width)
        assertEquals(h / 2, repaired.height)
        assertEquals(w, repaired.rowStride)
        assertTrue(repaired.binned)
        val read = repaired.sampleReader()
        assertEquals(pattern(0).toInt() and 0xffff, read(0, 0))
        assertEquals(pattern(w / 2 + 7).toInt() and 0xffff, read(7, 1))
    }

    /** POCO F7 layout (2026-12-13): binned frame in the top-left quadrant, full-width rows. */
    @Test fun quadrantBinnedFrameIsRepaired() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        for (y in 0 until h / 2) for (x in 0 until w / 2) shorts.put(y * w + x, pattern(y * w + x))
        val repaired = FullSizeBinnedGuard.check(view(buf))!!
        assertEquals(w / 2, repaired.width)
        assertEquals(h / 2, repaired.height)
        assertEquals(w * 2, repaired.rowStride)
        assertTrue(repaired.binned)
        val read = repaired.sampleReader()
        assertEquals(pattern(100 * w + 100).toInt() and 0xffff, read(100, 100))
        assertEquals(pattern((h / 2 - 1) * w + w / 2 - 1).toInt() and 0xffff, read(w / 2 - 1, h / 2 - 1))
    }

    @Test fun genuineFullSizeFrameIsLeftAlone() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        for (i in 0 until w * h) shorts.put(i, pattern(i))
        assertNull(FullSizeBinnedGuard.check(view(buf)))
    }

    @Test fun darkButRealLeftHalfIsNotTheQuadrantLayout() {
        // Real sensor data carries black-level codes (~64) even where the scene is dark;
        // only unwritten buffer zeros may trigger the quadrant repair.
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        for (i in 0 until w * h) shorts.put(i, 64.toShort())
        assertNull(FullSizeBinnedGuard.check(view(buf)))
    }
}
