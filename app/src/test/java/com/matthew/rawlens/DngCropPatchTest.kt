// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Crop mode on finished DNGs ([DngCaptureMetadata.append] with a crop factor, no EXIF). */
class DngCropPatchTest {
    private class Dng(size: Int, val order: ByteOrder = ByteOrder.LITTLE_ENDIAN) {
        var bytes = ByteArray(size)
        val read: (Long, Int) -> ByteArray = { o, n -> bytes.copyOfRange(o.toInt(), o.toInt() + n) }
        val write: (Long, ByteArray) -> Unit = { o, b ->
            val end = o.toInt() + b.size
            if (end > bytes.size) bytes = bytes.copyOf(end)
            b.copyInto(bytes, o.toInt())
        }
        fun buf() = ByteBuffer.wrap(bytes).order(order)
        fun crop(factor: Float) = DngCaptureMetadata.append(bytes.size.toLong(), read, write, null, 0L, null,
            cropFactor = factor, exif = false)
        /** tag -> values of IFD0 (SHORT / LONG / RATIONAL numerators). */
        fun root(): Map<Int, List<Long>> {
            val b = buf(); val ifd = b.getInt(4)
            val n = b.getShort(ifd).toInt()
            return (0 until n).associate { i ->
                val e = ifd + 2 + i * 12
                val tag = b.getShort(e).toInt() and 65535; val type = b.getShort(e + 2).toInt(); val count = b.getInt(e + 4)
                val unit = when (type) { 3 -> 2; 4 -> 4; 5 -> 8; else -> 1 }
                val at = if (unit * count <= 4) e + 8 else b.getInt(e + 8)
                tag to List(count) { k -> when (type) { 3 -> (b.getShort(at + k * 2).toLong() and 0xffff)
                    5 -> b.getInt(at + k * 8).toLong(); else -> b.getInt(at + k * 4).toLong() } }
            }
        }
    }

    /** IFD0: width/height (and optionally rational DefaultCrop at offsets 200 / 216). */
    private fun dng(w: Int, h: Int, rationalCrop: Boolean): Dng {
        val d = Dng(256)
        val b = d.buf()
        b.put(byteArrayOf(73, 73)).putShort(42).putInt(8)
        val entries = if (rationalCrop) 4 else 2
        b.putShort(entries.toShort())
        fun entry(tag: Int, type: Int, count: Int, value: Int) =
            b.putShort(tag.toShort()).putShort(type.toShort()).putInt(count).putInt(value)
        entry(256, 4, 1, w); entry(257, 4, 1, h)
        if (rationalCrop) {
            entry(50719, 5, 2, 200); entry(50720, 5, 2, 216)
            b.position(200); b.putInt(0).putInt(1).putInt(0).putInt(1).putInt(w).putInt(1).putInt(h).putInt(1)
        }
        b.putInt(8 + 2 + entries * 12, 0)
        return d
    }

    @Test fun appendsCropWhenTheFileHasNone() {
        val d = dng(8160, 6120, rationalCrop = false)
        d.crop(35f / 23f)
        val expected = OutputCrop.rect(8160, 6120, 35f / 23f)!!
        val root = d.root()
        assertEquals(listOf(expected[0].toLong(), expected[1].toLong()), root[50719])
        assertEquals(listOf(expected[2].toLong(), expected[3].toLong()), root[50720])
        assertEquals(listOf(8160L), root[256])
    }

    @Test fun overwritesExistingCropInPlaceWithoutMovingIfd0() {
        val d = dng(16320, 12240, rationalCrop = true)
        val size = d.bytes.size
        d.crop(1.5f)
        assertEquals("in place: nothing appended", size, d.bytes.size)
        assertEquals(8, d.buf().getInt(4))
        val r = OutputCrop.rect(16320, 12240, 1.5f)!!
        assertEquals(listOf(r[0].toLong(), r[1].toLong()), d.root()[50719])
        assertEquals(listOf(r[2].toLong(), r[3].toLong()), d.root()[50720])
    }

    @Test fun secondPassAndNoCropChangeNothing() {
        val d = dng(4080, 3060, rationalCrop = false)
        d.crop(1f)
        assertNull(d.root()[50719])
        d.crop(2f)
        val once = d.root()
        d.crop(2f)
        assertEquals(once, d.root())
    }
}
