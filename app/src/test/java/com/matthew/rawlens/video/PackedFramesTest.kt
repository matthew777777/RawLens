// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class PackedFramesTest {
    @Test fun rowsFollowEachOtherInAndKeepTheirDistanceOut() {
        val from = ByteBuffer.allocateDirect(4 * 3 * 4).apply { for (i in 0 until capacity()) put(i, i.toByte()) }
        val tight = ByteBuffer.allocateDirect(12); PackedFrames.copy(from, tight, 4, 4, 3)
        assertEquals((0 until 12).toList(), (0 until 12).map { tight.get(it).toInt() })
        // The last row has no padding behind it.
        val wide = ByteBuffer.allocateDirect(6 * 2 + 4); PackedFrames.copy(from, wide, 4, 6, 3)
        assertEquals(listOf(0, 1, 2, 3, 0, 0, 4, 5, 6, 7, 0, 0, 8, 9, 10, 11), (0 until 16).map { wide.get(it).toInt() })
        assertEquals(0, from.position())
        assertThrows(IllegalArgumentException::class.java) { PackedFrames.copy(from, ByteBuffer.allocateDirect(11), 4, 4, 3) }
    }
}
