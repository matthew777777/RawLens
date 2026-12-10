// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PackedInRaw16GuardTest {
    private val w = 6400
    private val h = 4800

    private fun view(bytes: ByteBuffer) = RawImageView(w, h, ImageFormat.RAW_SENSOR, 0L, null, bytes, w * 2, 2, 1)

    /** OnePlus 13 Quad Res: RAW10 (5 bytes / 4 px, tight rows) written into the RAW16 buffer. */
    @Test fun packedRaw10IsDetected() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val rng = java.util.Random(1)
        val packedRow = w * 5 / 4
        for (i in 0 until packedRow * h) buf.put(i, (64 + rng.nextInt(180)).toByte())
        val layout = PackedInRaw16Guard.detect(view(buf))
        assertEquals(PackedRawFormat.RAW10, layout?.format)
        assertEquals(packedRow, layout?.rowStride)
    }

    @Test fun ordinaryRaw16AndBinnedQuarterAreLeftAlone() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        for (i in 0 until w * h) shorts.put(i, (64 + (i % 900)).toShort())
        assertNull(PackedInRaw16Guard.detect(view(buf)))
        // FullSizeBinnedGuard's case: data only in the top quarter.
        for (i in w * h / 4 until w * h) shorts.put(i, 0)
        assertNull(PackedInRaw16Guard.detect(view(buf)))
    }
}
