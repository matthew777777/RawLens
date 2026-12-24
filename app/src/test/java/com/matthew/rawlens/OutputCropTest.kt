// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.ByteBuffer

class OutputCropTest {
    @Test
    fun choicesAreLongerThanTheLens() {
        assertEquals(listOf(28, 35, 40, 50, 75, 90), OutputCrop.choices(23f))
        assertEquals(listOf(35, 40, 50, 75, 90), OutputCrop.choices(26f))
        // In-sensor crop lenses (Redmi 48 / 95 mm) get their own longer stops, up to 4x the lens.
        assertEquals(listOf(75, 90, 105, 135), OutputCrop.choices(48f))
        assertEquals(listOf(105, 135, 200, 300), OutputCrop.choices(95f))
        assertEquals(emptyList<Int>(), OutputCrop.choices(Float.NaN))
        assertEquals(35f / 23f, OutputCrop.factorFor(35, 23f), 1e-6f)
        assertEquals(1f, OutputCrop.factorFor(0, 23f), 0f)
    }

    @Test
    fun rectIsCentredAndKeepsTheCfaPhase() {
        assertNull(OutputCrop.rect(8160, 6120, 1f))
        val r = OutputCrop.rect(8160, 6120, 35f / 23f)!!
        r.forEach { assertEquals(0, it % 4) }
        assertEquals(8160 / (35.0 / 23.0), r[2].toDouble(), 4.0)
        assertEquals((8160 - r[2]) / 2.0, r[0].toDouble(), 4.0)
        assertEquals((6120 - r[3]) / 2.0, r[1].toDouble(), 4.0)
    }

    @Test
    fun framesKeepTheCropTheyWereFramedWith() {
        OutputCrop.clearForTest()
        OutputCrop.record("0", 100, 1f)
        OutputCrop.record("0", 200, 1.5f)
        OutputCrop.record("2", 150, 2f)
        assertEquals(1f, OutputCrop.factor("0", 50), 0f)    // before any record: never cropped
        assertEquals(1f, OutputCrop.factor("0", 150), 0f)
        assertEquals(1.5f, OutputCrop.factor("0", 250), 0f)
        assertEquals(2f, OutputCrop.factor("2", 250), 0f)
        assertEquals(1f, OutputCrop.factor("5", 250), 0f)
        OutputCrop.clearForTest()
    }

    @Test
    fun dngTagsReplaceTheFullFrameCrop() {
        val fields = TiffFields()
        fields.longs(50719, 0, 0)
        fields.longs(50720, 400, 300)
        fields.drop(50719)
        fields.drop(50720)
        assertEquals(0, fields.payloads.size)
        assertEquals(0, fields.descriptors.size)
    }

    @Test
    fun rowCopyTakesTheCentre() {
        val w = 4; val h = 4
        val src = ByteBuffer.allocate(w * h).apply { for (i in 0 until w * h) put(i.toByte()) }
        val dst = ByteBuffer.allocate(4)
        OutputCrop.copyRows(src, w, intArrayOf(1, 1, 2, 2), 1, dst)
        assertArrayEquals(byteArrayOf(5, 6, 9, 10), dst.array())
    }
}
