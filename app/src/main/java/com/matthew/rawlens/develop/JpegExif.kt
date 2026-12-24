// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Standard EXIF for developed JPEGs, written by us instead of ExifInterface.
 *
 * ExifInterface writes IFD entries in hash order, puts values at odd offsets,
 * leaves out ExifVersion / ComponentsConfiguration / YCbCrPositioning and keeps
 * the JFIF APP0 after its APP1. Lenient readers cope; stricter ones (watermark
 * apps, some galleries) then show no ISO, shutter, focal length or camera.
 * Here every IFD is sorted, values are word-aligned, the EXIF 2.32 required
 * tags are present, and the APP1 sits directly after SOI (EXIF spec 4.5.4).
 * The Ultra HDR MPF directory is patched so its offsets still hit the gain map.
 */
internal object JpegExif {
    private const val TAG_EXIF_IFD = 34665
    private const val TAG_GPS_IFD = 34853
    private const val MAX_APP1_PAYLOAD = 65533
    private val EXIF_HEADER = byteArrayOf(0x45, 0x78, 0x69, 0x66, 0, 0) // "Exif\0\0"

    /** What the developed JPEG says about itself, beyond the capture facts. */
    data class Image(
        val make: String,
        val model: String,
        val software: String,
        val orientation: Int,
        val width: Int,
        val height: Int,
        /** EXIF ColorSpace: 1 = sRGB, 0xFFFF = uncalibrated (Display P3). */
        val colorSpace: Int,
        val description: String?
    )

    /** The APP1 payload ("Exif\0\0" + little-endian TIFF), at most 65533 bytes. */
    fun app1Payload(image: Image, metadata: RawFrameMetadata, timeMillis: Long, gps: GpsLocation?): ByteArray {
        val exif = (DngExifDirectory.fields(metadata, timeMillis) ?: TiffFields()).apply {
            // JPEG EXIF: 2.32 rather than the DNG directory's 3.0, which old readers reject.
            drop(36864)
            undefined(36864, "0232".toByteArray(Charsets.US_ASCII))
            undefined(37121, byteArrayOf(1, 2, 3, 0)) // ComponentsConfiguration: Y Cb Cr
            undefined(40960, "0100".toByteArray(Charsets.US_ASCII)) // FlashpixVersion
            shorts(40961, image.colorSpace)
            longs(40962, image.width)
            longs(40963, image.height)
        }
        val gpsFields = gps?.let(GpsTiffDirectory::fields)
        fun ifd0(description: String?) = TiffFields().apply {
            description?.takeIf { it.isNotEmpty() }?.let { ascii(270, it) }
            ascii(271, image.make)
            ascii(272, image.model)
            shorts(274, image.orientation.coerceIn(1, 8))
            rationals(282, doubleArrayOf(72.0))
            rationals(283, doubleArrayOf(72.0))
            shorts(296, 2) // inches
            ascii(305, image.software)
            ascii(306, DngExifDirectory.dateTime(timeMillis))
            shorts(531, 1) // YCbCrPositioning: centred (JPEG default)
        }
        val full = serialize(ifd0(image.description), exif, gpsFields)
        if (full.size <= MAX_APP1_PAYLOAD) return full
        // Only the free-text description can grow without bound: shorten it, keep the facts.
        val over = full.size - MAX_APP1_PAYLOAD
        val keep = ((image.description?.length ?: 0) - over - 16).coerceAtLeast(0)
        return serialize(ifd0(image.description?.take(keep)), exif, gpsFields)
    }

    private class Ifd(val fields: TiffFields, val pointers: List<Pair<Int, Int>>) {
        /** Sorted entries; pointer tags carry a placeholder until offsets are known. */
        val entries: List<Triple<Int, Int, ByteArray>> = buildList {
            fields.payloads.forEachIndexed { i, bytes ->
                add(Triple(fields.descriptors[i * 3], fields.descriptors[i * 3 + 1], bytes))
            }
            pointers.forEach { (tag, _) -> add(Triple(tag, TiffFields.LONG, ByteArray(4))) }
        }.sortedBy { it.first }.distinctBy { it.first }

        val size: Int get() = 2 + 12 * entries.size + 4 +
            entries.sumOf { (_, _, b) -> if (b.size > 4) align(b.size) else 0 }
    }

    private fun align(n: Int) = (n + 1) and 1.inv()

    private fun serialize(ifd0Fields: TiffFields, exifFields: TiffFields, gpsFields: TiffFields?): ByteArray {
        val exif = Ifd(exifFields, emptyList())
        val gps = gpsFields?.let { Ifd(it, emptyList()) }
        // Placeholder pointers fix IFD0's size; real offsets are filled in below.
        val ifd0 = Ifd(ifd0Fields, buildList {
            add(TAG_EXIF_IFD to 0)
            if (gps != null) add(TAG_GPS_IFD to 0)
        })
        val ifd0At = 8
        val exifAt = ifd0At + ifd0.size
        val gpsAt = exifAt + exif.size
        val total = gpsAt + (gps?.size ?: 0)
        val out = ByteBuffer.allocate(EXIF_HEADER.size + total).order(ByteOrder.LITTLE_ENDIAN)
        out.put(EXIF_HEADER)
        val base = out.position()
        out.put('I'.code.toByte()).put('I'.code.toByte()).putShort(42).putInt(ifd0At)
        val pointerValues = mapOf(TAG_EXIF_IFD to exifAt, TAG_GPS_IFD to gpsAt)
        fun write(ifd: Ifd, at: Int, isIfd0: Boolean) {
            out.position(base + at)
            out.putShort(ifd.entries.size.toShort())
            var valueAt = at + 2 + 12 * ifd.entries.size + 4
            val deferred = ArrayList<Pair<Int, ByteArray>>()
            for ((tag, type, bytes) in ifd.entries) {
                val unit = TiffFields.unitSize(type)
                out.putShort(tag.toShort()).putShort(type.toShort()).putInt(bytes.size / unit)
                val pointer = if (isIfd0) pointerValues[tag]?.takeIf { p -> ifd.pointers.any { it.first == tag } } else null
                when {
                    pointer != null -> out.putInt(pointer)
                    bytes.size <= 4 -> { out.put(bytes); repeat(4 - bytes.size) { out.put(0) } }
                    else -> { out.putInt(valueAt); deferred += valueAt to bytes; valueAt += align(bytes.size) }
                }
            }
            out.putInt(0) // no IFD1 thumbnail
            for ((offset, bytes) in deferred) {
                out.position(base + offset)
                out.put(bytes)
            }
        }
        write(ifd0, ifd0At, true)
        write(exif, exifAt, false)
        gps?.let { write(it, gpsAt, false) }
        return out.array()
    }

    /**
     * Copies the JPEG [input] to [output] with [app1Payload] as the only EXIF,
     * right after SOI. Drops any earlier EXIF APP1 and the JFIF APP0, keeps every
     * other segment (XMP, ICC, ISO 21496, MPF) and the entropy data untouched.
     */
    fun rewrite(input: InputStream, output: OutputStream, app1Payload: ByteArray) {
        require(app1Payload.size <= MAX_APP1_PAYLOAD) { "EXIF APP1 too large: ${app1Payload.size}" }
        val data = java.io.DataInputStream(input.buffered(1 shl 16))
        if (data.readUnsignedShort() != 0xFFD8) throw IOException("Not a JPEG (no SOI)")
        class Segment(val marker: Int, val payload: ByteArray, val oldPayloadAt: Int)
        val kept = ArrayList<Segment>()
        var oldPos = 2
        val scanMarker: Int
        while (true) {
            var marker = data.readUnsignedByte()
            if (marker != 0xFF) throw IOException("JPEG marker expected at $oldPos")
            oldPos++
            while (marker == 0xFF) { marker = data.readUnsignedByte(); oldPos++ } // fill bytes
            if (marker == 0xDA || marker == 0xD9) { scanMarker = marker; break }
            val length = data.readUnsignedShort()
            if (length < 2) throw IOException("Bad JPEG segment length at $oldPos")
            val payload = ByteArray(length - 2).also(data::readFully)
            val payloadAt = oldPos + 2
            oldPos += length
            val isJfif = marker == 0xE0 && payload.startsWith("JFIF\u0000")
            val isExif = marker == 0xE1 && payload.startsWith("Exif\u0000\u0000")
            if (!isJfif && !isExif) kept += Segment(marker, payload, payloadAt)
        }
        val oldHeadLength = oldPos // through the SOS/EOI marker
        val newHeadLength = 2 + (4 + app1Payload.size) + kept.sumOf { 4 + it.payload.size } + 2
        val delta = newHeadLength - oldHeadLength
        val head = ByteArrayOutputStream(newHeadLength)
        fun segment(marker: Int, payload: ByteArray) {
            head.write(0xFF); head.write(marker)
            head.write((payload.size + 2) ushr 8); head.write((payload.size + 2) and 0xFF)
            head.write(payload)
        }
        head.write(0xFF); head.write(0xD8)
        segment(0xE1, app1Payload)
        for (s in kept) {
            if (s.marker == 0xE2 && s.payload.startsWith("MPF\u0000")) {
                // MPF offsets count from the TIFF header just after "MPF\0".
                patchMpf(s.payload, oldTiffAt = s.oldPayloadAt + 4, newTiffAt = head.size() + 4 + 4, delta = delta)
            }
            segment(s.marker, s.payload)
        }
        head.write(0xFF); head.write(scanMarker)
        check(head.size() == newHeadLength)
        output.write(head.toByteArray())
        data.copyTo(output, 1 shl 16)
        output.flush()
    }

    /**
     * MP Entry (0xB002) table, CIPA DC-007: 16 bytes per image = attribute,
     * size, offset (from the MPF TIFF header; 0 for the primary), two
     * dependents. Everything after the head moved by [delta]; the header itself
     * moved from [oldTiffAt] to [newTiffAt]. Patched in place.
     */
    internal fun patchMpf(payload: ByteArray, oldTiffAt: Int, newTiffAt: Int, delta: Int) {
        val t = 4
        if (payload.size < t + 8) return
        val order = when {
            payload[t] == 'M'.code.toByte() && payload[t + 1] == 'M'.code.toByte() -> ByteOrder.BIG_ENDIAN
            payload[t] == 'I'.code.toByte() && payload[t + 1] == 'I'.code.toByte() -> ByteOrder.LITTLE_ENDIAN
            else -> return
        }
        val b = ByteBuffer.wrap(payload).order(order)
        val ifd = t + b.getInt(t + 4)
        if (ifd + 2 > payload.size) return
        val count = b.getShort(ifd).toInt() and 0xFFFF
        for (i in 0 until count) {
            val e = ifd + 2 + 12 * i
            if (e + 12 > payload.size) return
            if ((b.getShort(e).toInt() and 0xFFFF) != 0xB002) continue
            val bytes = b.getInt(e + 4)
            val table = t + b.getInt(e + 8)
            for (k in 0 until bytes / 16) {
                val entry = table + 16 * k
                if (entry + 16 > payload.size) return
                val size = b.getInt(entry + 4).toLong() and 0xFFFFFFFFL
                val offset = b.getInt(entry + 8).toLong() and 0xFFFFFFFFL
                if (offset == 0L) {
                    b.putInt(entry + 4, (size + delta).toInt()) // primary grew by the head change
                } else {
                    b.putInt(entry + 8, (oldTiffAt + offset + delta - newTiffAt).toInt())
                }
            }
        }
    }

    private fun ByteArray.startsWith(prefix: String): Boolean =
        size >= prefix.length && prefix.indices.all { this[it] == prefix[it].code.toByte() }
}
