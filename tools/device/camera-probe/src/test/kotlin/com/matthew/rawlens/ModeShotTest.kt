// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class ModeShotTest {
    private fun frame(stride: Int, rows: Int, width: Int, height: Int, code: (Int, Int) -> Int): ByteBuffer =
        ByteBuffer.allocate(stride * rows).order(ByteOrder.LITTLE_ENDIAN).apply {
            for (y in 0 until height) for (x in 0 until width) putShort(y * stride + x * 2, code(x, y).toShort())
        }

    /** Motorola Signature: a 4000x3000 mode in an 8000x6000 buffer, rows of its own length. */
    @Test fun findsThePackedPicture() {
        val a = ModeShot.area(frame(16000, 6000, 4000, 0) { _, _ -> 0 }.also { b -> for (i in 0 until 12_000_000) b.putShort(i * 2, 1022) }, 16000, 8000, 6000)
        assertEquals(listOf(4000, 3000, 8000), listOf(a.width, a.height, a.stride))
        val wide = ModeShot.area(frame(8000, 3000, 4000, 2252) { _, _ -> 1022 }, 8000, 4000, 3000)
        assertEquals(listOf(4000, 2252, 8000), listOf(wide.width, wide.height, wide.stride))
        assertEquals("buffer full", ModeShot.area(frame(8000, 3000, 4000, 3000) { _, _ -> 1022 }, 8000, 4000, 3000).text)
    }

    @Test fun measuresBlackPerColourAndPaddedBits() {
        val s = ModeShot.stats(frame(800, 300, 400, 300) { x, y -> 1024 + 16 * (y % 2 * 2 + x % 2) + if (x % 8 < 4) 0 else 16 }, 800, 400, 300)
        assertEquals(16, s.step)
        assertEquals(1024, s.cell[0].min)
        assertEquals(1072, s.cell[3].min)
        assertEquals(8.0, s.cell[1].noise, 0.01)
        assertEquals(4095, ModeShot.whiteOf(s, null))
    }

    /** Motorola Signature mode 4 in the sun, 2026-12-24: the dark frame read 72 and 86, black is 64. */
    @Test fun takesTheLightOutOfTheBlack() {
        fun stats(vararg middle: Int, max: List<Int>) = ModeShot.Stats(middle.mapIndexed { i, m -> ModeShot.Codes(0, 0, m, 0, max[i], 1.0) }, 1)
        val light = stats(768, 1888, 1888, 878, max = listOf(11760, 15408, 15408, 8832))
        val dark = stats(72, 86, 86, 74, max = listOf(182, 423, 339, 192))
        ModeShot.blackOf(light, 2_159_000, dark, 26_000).forEach { assertEquals(64.0, it.toDouble(), 1.0) }
        assertEquals(15408, ModeShot.whiteOf(light, dark))
        assertEquals(1023, ModeShot.whiteOf(stats(1, 1, 1, 1, max = listOf(868, 1023, 1023, 700)), null))
    }

    @Test fun replacesAnImpossibleNeutral() {
        assertEquals(listOf(0.5, 1.0, 0.6), PlainDng.usable(listOf(0.0, 0.0, 0.0)))
        assertEquals(listOf(0.5, 1.0, 0.6), PlainDng.usable(listOf(0.4, Double.NaN, 0.6)))
        assertEquals(listOf(0.4, 1.0, 0.7), PlainDng.usable(listOf(0.4, 1.0, 0.7)))
    }

    @Test fun quadPixelsAreSavedAsBayer() {
        val cfa = listOf(0, 1, 1, 2)
        for (block in listOf(2, 4)) {
            val w = block * 4 + 2; val h = block * 2
            // Each code names its place; its colour follows from the block it lies in.
            val out = ByteArrayOutputStream()
            PlainDng.write(out, frame(w * 2, h, w, h) { x, y -> y * 100 + x }, w * 2, PlainDng.Info(w, h, List(4) { 0 }, 1023, cfa,
                "m", "n", "quad", 1_000_000, 100, List(9) { 1.0 }, 21, listOf(0.5, 1.0, 0.6), block = block))
            val b = ByteBuffer.wrap(out.toByteArray()).order(ByteOrder.LITTLE_ENDIAN); val start = out.size() - w * h * 2
            val codes = List(w * h) { b.getShort(start + it * 2).toInt() }
            assertEquals("every pixel once", w * h, codes.toSet().size)
            for (y in 0 until h) for (x in 0 until block * 4) {
                val code = codes[y * w + x]
                assertEquals(cfa[y % 2 * 2 + x % 2], cfa[code / 100 / block % 2 * 2 + code % 100 / block % 2])
            }
            assertEquals(w - 1, codes[w - 1])
        }
    }

    @Test fun writesAReadableDng() {
        val out = ByteArrayOutputStream()
        PlainDng.write(out, frame(20, 6, 8, 6) { x, y -> y * 100 + x }, 20, PlainDng.Info(8, 6, listOf(1, 2, 3, 4), 16383, listOf(0, 1, 1, 2),
            "m", "n", "odd", 1_000_000, 100, List(9) { 1.0 }, 21, listOf(0.5, 1.0, 0.6)))
        val b = ByteBuffer.wrap(out.toByteArray()).order(ByteOrder.LITTLE_ENDIAN)
        val n = b.getShort(8).toInt()
        val ids = List(n) { b.getShort(10 + it * 12).toInt() and 0xffff }
        assertEquals(ids.sorted(), ids)
        fun at(id: Int) = 10 + ids.indexOf(id) * 12
        val start = b.getInt(at(273) + 8)
        assertEquals(out.size(), start + b.getInt(at(279) + 8))
        assertEquals(0, start % 2)
        assertEquals(16383, b.getInt(at(50717) + 8))
        assertArrayEquals(intArrayOf(1, 2, 3, 4), IntArray(4) { b.getShort(b.getInt(at(50714) + 8) + it * 2).toInt() })
        assertEquals(507, b.getShort(start + (5 * 8 + 7) * 2).toInt())
    }
}
