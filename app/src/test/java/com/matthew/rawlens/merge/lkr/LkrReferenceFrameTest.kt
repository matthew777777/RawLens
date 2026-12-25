// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Test

/** A failed merge saves its reference frame: the samples must come back from both staged forms. */
class LkrReferenceFrameTest {
    private val norm = RawNormalization(BayerPattern.RGGB, listOf(60f, 62f, 64f, 66f), 1023f)
    private val w = 7
    private val h = 4
    private fun sample(x: Int, y: Int) = 60 + (x * 137 + y * 211) % 964
    private fun expected(x: Int, y: Int): Float {
        val black = 60f + 2 * ((y and 1) * 2 + (x and 1))
        return (sample(x, y) - black) / (1023f - black)
    }

    private fun check(cfa: UnpackedRawCfa) {
        for (y in 0 until h) for (x in 0 until w) assertEquals("$x,$y", expected(x, y), cfa.values[y * w + x], 1e-6f)
    }

    @Test fun plainRowsWithPadding() {
        val stride = 20
        val raw = ByteBuffer.allocateDirect(stride * h).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until h) for (x in 0 until w) raw.putShort(y * stride + x * 2, sample(x, y).toShort())
        check(LkrMerge.referenceCfa(raw, w, h, stride, 0, norm))
    }

    @Test fun packedTenBitRows() {
        val rowBytes = (w * 10 + 7) / 8
        val raw = ByteBuffer.allocateDirect(rowBytes * h + 8)
        for (y in 0 until h) for (x in 0 until w) for (b in 0 until 10) if (sample(x, y) shr b and 1 == 1) {
            val at = y * rowBytes + (x * 10 + b) / 8
            raw.put(at, (raw.get(at).toInt() or (1 shl ((x * 10 + b) % 8))).toByte())
        }
        check(LkrMerge.referenceCfa(raw, w, h, w * 2, 10, norm))
    }
}
