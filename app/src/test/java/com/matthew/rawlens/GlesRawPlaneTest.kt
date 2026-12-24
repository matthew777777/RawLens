// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.FloatBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class GlesRawPlaneTest {
    private val codes = Array(8) { y -> IntArray(16) { x -> (64 + y * 97 + x * 31) % 1024 } }

    private fun input(raw10: Boolean, step: Int, left: Int = 0) =
        GlesRawPlane.Input((16 - left) / step, 8 / step, left, 0, step, if (raw10) 20 else 16, raw10, intArrayOf(1, 0, 3, 2), FloatArray(4) { 64f }, 1023f)

    private fun rows(raw10: Boolean): ByteBuffer {
        val out = ByteBuffer.allocate(if (raw10) 160 else 256)
        for (y in 0..7) for (x in 0..15) if (raw10) {
            val group = y * 20 + x / 4 * 5
            out.put(group + x % 4, (codes[y][x] shr 2).toByte())
            out.put(group + 4, (out.get(group + 4).toInt() or ((codes[y][x] and 3) shl (x % 4 * 2))).toByte())
        } else {
            out.put((y * 16 + x) * 2, codes[y][x].toByte())
            out.put((y * 16 + x) * 2 + 1, (codes[y][x] shr 8).toByte())
        }
        return out
    }

    private fun norm(code: Float) = ((code - 64f) / 959f).coerceIn(0f, 1f)

    @Test fun bothFormatsGiveTheSensorsCodesInChannelOrder() {
        for (raw10 in listOf(false, true)) {
            val got = GlesRawPlane.expectedRow(rows(raw10), input(raw10, step = 2, left = 2), 1)
            val want = (0 until 7).flatMap { i -> listOf(1 to 0, 0 to 0, 1 to 1, 0 to 1).map { (dx, dy) -> norm(codes[2 + dy][2 + i * 2 + dx].toFloat()) } }
            assertArrayEquals(want.toFloatArray(), got, 1e-6f)
        }
    }

    @Test fun wideStepsAverageTheNextQuad() {
        for (raw10 in listOf(false, true)) {
            val got = GlesRawPlane.expectedRow(rows(raw10), input(raw10, step = 4), 1)
            assertEquals(norm((codes[4][5] + codes[4][7]) / 2f), got[4], 1e-6f)
        }
    }

    @Test fun oneSensorCodeOffIsCaughtAndAFlatRowProvesNothing() {
        val want = FloatArray(64) { norm(70f + it) }
        assertEquals(GlesRawPlane.Verdict.SAME, GlesRawPlane.compare(FloatBuffer.wrap(want), want))
        assertEquals(GlesRawPlane.Verdict.DIFFERENT, GlesRawPlane.compare(FloatBuffer.wrap(want.copyOf().also { it[9] = norm(80f) }), want))
        assertEquals(GlesRawPlane.Verdict.DIFFERENT, GlesRawPlane.compare(FloatBuffer.wrap(want.copyOf().also { it[9] = Float.NaN }), want))
        assertEquals(GlesRawPlane.Verdict.FLAT, GlesRawPlane.compare(FloatBuffer.wrap(FloatArray(64)), FloatArray(64)))
    }
}
