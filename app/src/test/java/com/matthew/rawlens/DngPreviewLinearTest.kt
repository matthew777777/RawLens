// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import org.mockito.Mockito.mock
import org.mockito.Mockito.`when`
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Preview IFD appended to a Linear RGB DNG (S26 Ultra 2026-12-09: no preview -> 181 MB decoded to show it). */
class DngPreviewLinearTest {
    @Test fun appendedPreviewIsReachableAndRawUntouched() {
        val w = 96; val h = 64
        val rgb = FloatArray(w * h * 3) { i -> ((i / 3) % w).toFloat() / w * 0.5f + (i % 3) * 0.1f }
        val metadata = mock(RawFrameMetadata::class.java).also {
            `when`(it.cameraId).thenReturn("0"); `when`(it.exifOrientation).thenReturn(6)
        }
        val provenance = MergeProvenance(algorithmVersion = LinearRgbDngWriter.ALGORITHM_VERSION, selectedFrames = 4,
            acceptedFrames = 4, rejectedFrames = 0, referenceTimestampNs = 1L, outputScale = 1, sourceCameraId = "0",
            lensShadingApplied = true)
        val dng = ByteArrayOutputStream().also { LinearRgbDngWriter.write(it, MergedLinearRgb(w, h, rgb), metadata, provenance) }.toByteArray()
        val img = java.awt.image.BufferedImage(48, 32, java.awt.image.BufferedImage.TYPE_INT_RGB)
        for (y in 0 until 32) for (x in 0 until 48) img.setRGB(x, y, (x * 5 shl 16) or (y * 7 shl 8) or 128)
        val jpeg = ByteArrayOutputStream().also { javax.imageio.ImageIO.write(img, "jpg", it) }.toByteArray()

        val out = DngPreview.append(dng, jpeg, 48, 32)
        java.io.File("build/dng-preview-test").mkdirs()
        java.io.File("build/dng-preview-test/linear_with_preview.dng").writeBytes(out)

        val order = if (out[0] == 'I'.code.toByte()) ByteOrder.LITTLE_ENDIAN else ByteOrder.BIG_ENDIAN
        val b = ByteBuffer.wrap(out).order(order)
        assertArrayEquals("original bytes kept", dng.copyOfRange(8, dng.size), out.copyOfRange(8, dng.size))
        fun tags(ifd: Int): Map<Int, Int> = (0 until (b.getShort(ifd).toInt() and 0xffff)).associate { i ->
            val e = ifd + 2 + 12 * i
            val type = b.getShort(e + 2).toInt()
            (b.getShort(e).toInt() and 0xffff) to (if (type == 3 && b.getInt(e + 4) == 1) b.getShort(e + 8).toInt() and 0xffff else b.getInt(e + 8))
        }
        val oldIfd0 = tags(ByteBuffer.wrap(dng).order(order).getInt(4))
        val newIfd0 = tags(b.getInt(4))
        assertEquals(oldIfd0, newIfd0 - 330)
        val preview = tags(newIfd0.getValue(330))
        assertEquals(1, preview[254]); assertEquals(7, preview[259]); assertEquals(48, preview[256]); assertEquals(32, preview[257])
        assertArrayEquals(jpeg, out.copyOfRange(preview.getValue(273), preview.getValue(273) + preview.getValue(279)))
    }
}
