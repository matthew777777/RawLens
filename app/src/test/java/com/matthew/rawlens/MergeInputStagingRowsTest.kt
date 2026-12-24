// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

/** Packed camera rows ([MergeInputStaging.copyRows]): exact bytes, padding dropped, the source untouched. */
class MergeInputStagingRowsTest {
    private fun check(rowBytes: Int, stride: Int, rows: Int, offset: Int) {
        // The last row has no padding, as camera planes may end there.
        val source = ByteBuffer.allocateDirect(offset + stride * (rows - 1) + rowBytes)
        for (i in 0 until source.capacity()) source.put(i, (i * 31 + i / 251).toByte())
        source.position(offset)
        val out = ByteBuffer.allocateDirect(rowBytes * rows)
        MergeInputStaging.copyRows(source, stride, rowBytes, rows, out)
        val expected = ByteArray(rowBytes * rows) { source.get(offset + it / rowBytes * stride + it % rowBytes) }
        val actual = ByteArray(rowBytes * rows) { out.get(it) }
        assertArrayEquals(expected, actual)
        assertEquals(offset, source.position())
        assertEquals(source.capacity(), source.limit())
    }

    @Test fun paddedRows() = check(rowBytes = 15, stride = 24, rows = 7, offset = 0)
    @Test fun paddedRowsWithOffset() = check(rowBytes = 15, stride = 24, rows = 7, offset = 9)
    @Test fun tightRows() = check(rowBytes = 20, stride = 20, rows = 5, offset = 0)
}
