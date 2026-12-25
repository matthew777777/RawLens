// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.ImageFormat
import org.junit.Assert.assertEquals
import org.junit.Assert.assertArrayEquals
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

class HotPixelMapTest {
    private val w = 16
    private val h = 12

    private fun entry(vararg xy: Pair<Int, Int>) =
        HotPixelMap.Entry(w, h, 2, xy.map { it.second * w + it.first }.sorted().toIntArray())

    @Test fun pendingKeepsUnconfirmedPointsAndAddsNewOnes() {
        val pending = entry(1 to 1, 6 to 5, 9 to 9)
        val fresh = entry(6 to 5, 2 to 0).indices
        val promoted = entry(6 to 5).indices
        assertArrayEquals(entry(2 to 0, 1 to 1, 9 to 9).indices, HotPixelMap.nextPending(pending, fresh, promoted))
        assertArrayEquals(fresh, HotPixelMap.nextPending(null, fresh, IntArray(0)))
    }

    @Test fun raw16PatchAndUndo() {
        val buf = ByteBuffer.allocate(w * h * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until w * h) buf.putShort(i * 2, 100)
        buf.putShort((5 * w + 6) * 2, 900)
        val undo = HotPixelMap.patchTemporarily(buf, ImageFormat.RAW_SENSOR, w, h, w * 2, 2, entry(6 to 5))!!
        assertEquals(100, buf.getShort((5 * w + 6) * 2).toInt())
        undo.restore()
        assertEquals(900, buf.getShort((5 * w + 6) * 2).toInt())
        undo.reapply()
        assertEquals(100, buf.getShort((5 * w + 6) * 2).toInt())
    }

    @Test fun networkRgbDefectTakesTheRingAroundIt() {
        fun word(r: Int, g: Int, b: Int) = r or (g shl 11) or (b shl 22)
        val clean = word(300, 2047, 1023)   // top bits set: the word is a negative Int
        val rgb = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        val words = rgb.asIntBuffer()
        for (i in 0 until w * h) words.put(i, clean)
        for ((x, y) in listOf(6 to 5, 0 to 0)) for (dy in -1..1) for (dx in -1..1)
            if (x + dx >= 0 && y + dy >= 0) words.put((y + dy) * w + x + dx, word(2000, 100, 900))
        HotPixelMap.patchNetworkRgb(rgb, w, h, entry(6 to 5, 0 to 0).indices)
        for (i in 0 until w * h) assertEquals("pixel $i", clean, words.get(i))
    }

    private fun packedRoundTrip(format: Int, bits: Int) {
        val rowStride = w * bits / 8
        val buf = ByteBuffer.allocate(rowStride * h)
        val rnd = Random(1)
        val codes = IntArray(w * h) { 200 + rnd.nextInt(3) }
        codes[4 * w + 7] = (1 shl bits) - 1
        fun write(x: Int, y: Int, v: Int) {
            if (bits == 10) {
                val base = y * rowStride + (x shr 2) * 5; val s = (x and 3) * 2
                buf.put(base + (x and 3), (v shr 2).toByte())
                buf.put(base + 4, ((buf.get(base + 4).toInt() and (3 shl s).inv()) or ((v and 3) shl s)).toByte())
            } else if (bits == 14) {
                val base = y * rowStride + (x shr 2) * 7
                buf.put(base + (x and 3), (v shr 6).toByte())
                for (i in 0..5) {
                    val bit = (x and 3) * 6 + i
                    val at = base + 4 + bit / 8
                    val mask = 1 shl (bit % 8)
                    val old = buf.get(at).toInt()
                    buf.put(at, (if ((v shr i) and 1 == 1) old or mask else old and mask.inv()).toByte())
                }
            } else {
                val base = y * rowStride + (x shr 1) * 3; val s = (x and 1) * 4
                buf.put(base + (x and 1), (v shr 4).toByte())
                buf.put(base + 2, ((buf.get(base + 2).toInt() and (15 shl s).inv()) or ((v and 15) shl s)).toByte())
            }
        }
        for (y in 0 until h) for (x in 0 until w) write(x, y, codes[y * w + x])
        val before = ByteArray(buf.capacity()).also { buf.duplicate().get(it) }
        val undo = HotPixelMap.patchTemporarily(buf, format, w, h, rowStride, 0, entry(7 to 4))!!
        val after = ByteArray(buf.capacity()).also { buf.duplicate().get(it) }
        // Only the defect's bytes change, and it now sits at its neighbours' level.
        val changed = before.indices.count { before[it] != after[it] }
        // A RAW14 tail can straddle two bytes.
        assert(changed in 1..(if (bits == 14) 3 else 2)) { "changed $changed bytes" }
        val reader = RawPackedUnpacker.PackedSampleReader(buf, w, h, rowStride, format = PackedRawFormat.ofInt(format)!!)
        assert(reader.codeAt(7, 4) in 200..202) { "patched to ${reader.codeAt(7, 4)}" }
        undo.restore()
        assertArrayEquals(before, ByteArray(buf.capacity()).also { buf.duplicate().get(it) })
    }

    @Test fun raw10Patch() = packedRoundTrip(ImageFormat.RAW10, 10)
    @Test fun raw12Patch() = packedRoundTrip(ImageFormat.RAW12, 12)
    @Test fun raw14Patch() = packedRoundTrip(IMAGE_FORMAT_RAW14, 14)

    @Test fun calibratorFindsRepeatingDefectsOnly() {
        val cw = 256; val ch = 192
        val cal = HotPixelMap.Calibrator(cw, ch, 2, 64f, 1023f)
        val rnd = Random(7)
        repeat(8) { frame ->
            val codes = ShortArray(cw * ch) { (64 + (rnd.nextFloat() * 6 - 3)).toInt().toShort() }
            codes[40 * cw + 50] = 400 // hot every frame
            if (frame == 3) codes[10 * cw + 10] = 900 // cosmic hit once
            if (frame % 2 == 0) codes[60 * cw + 70] = 300 // blinking: half the frames
            assertEquals(null, cal.add(codes))
        }
        assertArrayEquals(intArrayOf(40 * cw + 50), cal.result())
    }

    @Test fun calibratorRejectsUncoveredLens() {
        val cw = 256; val ch = 192
        val cal = HotPixelMap.Calibrator(cw, ch, 2, 64f, 1023f)
        val codes = ShortArray(cw * ch) { 500 }
        assertEquals("lens not covered", cal.add(codes))
    }
}
