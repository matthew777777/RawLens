// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import androidx.exifinterface.media.ExifInterface
import android.util.Pair
import org.junit.Assert.*
import org.junit.Test
import org.mockito.Mockito.*
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class JpegExifTest {
    private val time = 1_700_000_000_123L

    private fun metadata(): RawFrameMetadata = mock(RawFrameMetadata::class.java).also {
        `when`(it.sensitivityIso).thenReturn(3303)
        `when`(it.exposureTimeNanos).thenReturn(50_000_000L)
        `when`(it.aperture).thenReturn(1.7f)
        `when`(it.focalLengthMm).thenReturn(5.24f)
        `when`(it.aeMode).thenReturn(1)
        `when`(it.awbMode).thenReturn(1)
        `when`(it.exposureCompensationEv).thenReturn(-1.5)
        `when`(it.lensMake).thenReturn("Xiaomi")
        `when`(it.lensModel).thenReturn("25098RA98G wide camera 24mm f/1.7")
        `when`(it.flashFired).thenReturn(false)
    }

    private fun image(description: String? = "Captured with RawLens\nline two") = JpegExif.Image(
        make = "Xiaomi", model = "25098RA98G", software = "RawLens scene-referred developer",
        orientation = 6, width = 4000, height = 3000, colorSpace = 1, description = description
    )

    private fun segment(marker: Int, payload: ByteArray): ByteArray =
        byteArrayOf(-1, marker.toByte(), ((payload.size + 2) ushr 8).toByte(), (payload.size + 2).toByte()) + payload

    /** SOI, old EXIF, JFIF, SOF, SOS, 2 bytes of scan, EOI. */
    private fun tinyJpeg(): ByteArray =
        byteArrayOf(-1, -40) +
            segment(0xE1, "Exif\u0000\u0000MM\u0000*\u0000\u0000\u0000\u0008\u0000\u0000\u0000\u0000\u0000\u0000".toByteArray(Charsets.ISO_8859_1)) +
            segment(0xE0, "JFIF\u0000\u0001\u0001\u0000\u0000\u0001\u0000\u0001\u0000\u0000".toByteArray(Charsets.ISO_8859_1)) +
            byteArrayOf(-1, -64, 0, 11, 8, 0, 1, 0, 1, 1, 1, 17, 0) +
            byteArrayOf(-1, -38, 0, 8, 1, 1, 0, 0, 63, 0, 0x12, 0x34) +
            byteArrayOf(-1, -39)

    private fun rewrite(src: ByteArray, app1: ByteArray): ByteArray =
        ByteArrayOutputStream().also { JpegExif.rewrite(ByteArrayInputStream(src), it, app1) }.toByteArray()

    @Test fun app1FirstJfifAndOldExifDroppedScanUntouched() {
        val src = tinyJpeg()
        val out = rewrite(src, JpegExif.app1Payload(image(), metadata(), time, null))
        assertEquals(0xE1, out[3].toInt() and 0xFF)
        assertTrue(String(out, 6, 6, Charsets.ISO_8859_1) == "Exif\u0000\u0000")
        val app1End = 4 + ((out[4].toInt() and 0xFF) shl 8 or (out[5].toInt() and 0xFF))
        assertEquals(0xC0, out[app1End + 1].toInt() and 0xFF) // SOF follows: JFIF gone, one EXIF only
        val scan = src.copyOfRange(src.size - 14, src.size)
        assertArrayEquals(scan, out.copyOfRange(out.size - 14, out.size))
    }

    @Test fun ifdsSortedAlignedAndRequiredTagsPresent() {
        val app1 = JpegExif.app1Payload(image(), metadata(), time, GpsLocation(51.0, -1.0, -4.5, time, accuracyMeters = 3f))
        val t = ByteBuffer.wrap(app1, 6, app1.size - 6).slice().order(ByteOrder.LITTLE_ENDIAN)
        fun tags(at: Int): List<Int> {
            val n = t.getShort(at).toInt()
            return (0 until n).map { i ->
                val e = at + 2 + 12 * i
                val type = t.getShort(e + 2).toInt(); val count = t.getInt(e + 4)
                if (TiffFields.unitSize(type) * count > 4) assertEquals("odd offset", 0, t.getInt(e + 8) and 1)
                t.getShort(e).toInt() and 0xFFFF
            }
        }
        fun pointer(at: Int, tag: Int): Int {
            val n = t.getShort(at).toInt()
            return (0 until n).first { t.getShort(at + 2 + 12 * it).toInt() and 0xFFFF == tag }
                .let { t.getInt(at + 2 + 12 * it + 8) }
        }
        val ifd0 = tags(8)
        assertEquals(ifd0.sorted(), ifd0)
        assertTrue(ifd0.containsAll(listOf(271, 272, 274, 282, 283, 296, 531, 34665, 34853)))
        val exif = tags(pointer(8, 34665))
        assertEquals(exif.sorted(), exif)
        assertTrue(exif.containsAll(listOf(33434, 33437, 34855, 36864, 37121, 37386, 40960, 40961, 40962, 40963)))
        val gps = tags(pointer(8, 34853))
        assertEquals(gps.sorted(), gps)
    }

    @Test fun androidxReadsEverythingBack() {
        // android.jar's Pair constructor does not assign its fields on host JVMs.
        mockConstruction(Pair::class.java) { pair, context ->
            Pair::class.java.getField("first").set(pair, context.arguments()[0])
            Pair::class.java.getField("second").set(pair, context.arguments()[1])
        }.use {
            val file = File.createTempFile("jpeg-exif", ".jpg")
            try {
                file.writeBytes(rewrite(tinyJpeg(), JpegExif.app1Payload(image(), metadata(), time,
                    GpsLocation(51.0, -1.0, -4.5, time, accuracyMeters = 3f))))
                val read = ExifInterface(file)
                assertEquals("Xiaomi", read.getAttribute(ExifInterface.TAG_MAKE))
                assertEquals("25098RA98G", read.getAttribute(ExifInterface.TAG_MODEL))
                assertEquals(3303, read.getAttributeInt(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, -1))
                assertEquals(0.05, read.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME, 0.0), 1e-9)
                assertEquals(5.24, read.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH, 0.0), 1e-6)
                assertEquals(1.7, read.getAttributeDouble(ExifInterface.TAG_F_NUMBER, 0.0), 1e-6)
                assertEquals(6, read.getAttributeInt(ExifInterface.TAG_ORIENTATION, -1))
                assertEquals("0232", read.getAttribute(ExifInterface.TAG_EXIF_VERSION))
                // AndroidX shows control characters (the newline) as '?' when reading.
                assertEquals("Captured with RawLens?line two", read.getAttribute(ExifInterface.TAG_IMAGE_DESCRIPTION))
                assertEquals(-1.5, read.getAttributeDouble("ExposureBiasValue", 0.0), 1e-6)
                assertEquals("123", read.getAttribute("SubSecTimeOriginal"))
                assertEquals("25098RA98G wide camera 24mm f/1.7", read.getAttribute("LensModel"))
                assertEquals(-4.5, read.getAltitude(0.0), 1e-6)
                assertNotNull(read.latLong)
            } finally { file.delete() }
        }
    }

    @Test fun mpfOffsetStillHitsTheGainMap() {
        // MPF (big endian): IFD with B000 version, B001 count, B002 entries (2 x 16 bytes).
        fun mpf(primarySize: Int, gainOffset: Int, gainSize: Int): ByteArray {
            val b = ByteBuffer.allocate(4 + 8 + 2 + 3 * 12 + 4 + 32).order(ByteOrder.BIG_ENDIAN)
            b.put("MPF\u0000".toByteArray(Charsets.ISO_8859_1))
            b.put('M'.code.toByte()).put('M'.code.toByte()).putShort(42).putInt(8)
            b.putShort(3)
            b.putShort(0xB000.toShort()).putShort(7).putInt(4).put("0100".toByteArray(Charsets.ISO_8859_1))
            b.putShort(0xB001.toShort()).putShort(4).putInt(1).putInt(2)
            b.putShort(0xB002.toShort()).putShort(7).putInt(32).putInt(8 + 2 + 36 + 4)
            b.putInt(0)
            b.putInt(0x30000).putInt(primarySize).putInt(0).putInt(0)
            b.putInt(0).putInt(gainSize).putInt(gainOffset).putInt(0)
            return b.array()
        }
        val gain = byteArrayOf(-1, -40, -1, -39)
        fun build(gainOffsetGuess: Int): Triple<ByteArray, Int, Int> {
            val head = byteArrayOf(-1, -40) +
                segment(0xE0, "JFIF\u0000\u0001\u0001\u0000\u0000\u0001\u0000\u0001\u0000\u0000".toByteArray(Charsets.ISO_8859_1)) +
                segment(0xE2, mpf(0, gainOffsetGuess, gain.size))
            val primary = head + byteArrayOf(-1, -38, 0, 8, 1, 1, 0, 0, 63, 0, 0x12, 0x34, -1, -39)
            val mpfTiff = 2 + (4 + 14) + 4 + 4
            return Triple(primary, mpfTiff, primary.size)
        }
        val (p0, mpfTiff, primaryLen) = build(0)
        val (primary, _, _) = build(primaryLen - mpfTiff) // relative offset of the gain map
        // Fix the primary size field too, then append the gain map.
        val src = primary + gain
        ByteBuffer.wrap(src).order(ByteOrder.BIG_ENDIAN).putInt(mpfTiff + 50 + 4, primaryLen)
        assertEquals(p0.size, primary.size)

        val out = rewrite(src, JpegExif.app1Payload(image(), metadata(), time, null))
        // Locate MPF in the output and resolve the gain map entry.
        var i = 2
        var tiff = -1
        while (i < out.size) {
            val marker = out[i + 1].toInt() and 0xFF
            if (marker == 0xDA) break
            val len = (out[i + 2].toInt() and 0xFF shl 8) or (out[i + 3].toInt() and 0xFF)
            if (marker == 0xE2 && String(out, i + 4, 4, Charsets.ISO_8859_1) == "MPF\u0000") tiff = i + 8
            i += 2 + len
        }
        assertTrue(tiff > 0)
        val b = ByteBuffer.wrap(out).order(ByteOrder.BIG_ENDIAN)
        val primarySize = b.getInt(tiff + 50 + 4)
        val gainAt = tiff + b.getInt(tiff + 50 + 16 + 8)
        assertEquals(out.size - gain.size, gainAt)
        assertEquals(gainAt, primarySize)
        assertArrayEquals(gain, out.copyOfRange(gainAt, out.size))
    }

    /** Set RAWLENS_EXIF_SAMPLE to a real JPEG to write <name>.fixed.jpg beside it for exiftool. */
    @Test fun rewritesRealSampleWhenProvided() {
        val path = System.getenv("RAWLENS_EXIF_SAMPLE") ?: return
        val src = File(path)
        val dst = File(src.parentFile, src.nameWithoutExtension + ".fixed.jpg")
        src.inputStream().use { input -> dst.outputStream().use { JpegExif.rewrite(input, it,
            JpegExif.app1Payload(image("Captured with RawLens"), metadata(), time, null)) } }
    }
}
