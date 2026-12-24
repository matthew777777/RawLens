// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.net.Uri
import android.system.Os
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Append capture directories without relocating image data, opcodes, calibration,
 * previews, or unknown vendor tags. The TIFF header switches to the new IFD last.
 * Works for both DngCreator and TinyDNG, including JPEG XL strips.
 */
internal object DngCaptureMetadata {
    fun apply(context: Context, uri: Uri, metadata: RawFrameMetadata, timeMillis: Long, gps: GpsLocation?) {
        context.contentResolver.openFileDescriptor(uri, "rw")!!.use { descriptor ->
            patch(descriptor.fileDescriptor, metadata, timeMillis, gps, OutputCrop.factor(metadata), exif = true)
        }
    }

    /** Crop mode only (DNGs from writers outside [DngSaver]): DefaultCrop of the raw IFD; a factor of 1 leaves the file alone. */
    fun applyCrop(context: Context, uri: Uri, factor: Float) {
        if (factor <= 1.001f) return
        context.contentResolver.openFileDescriptor(uri, "rw")!!.use { descriptor ->
            patch(descriptor.fileDescriptor, null, 0L, null, factor, exif = false)
        }
    }

    /** [applyCrop] on a private file (root-written DNGs before they are published). */
    fun applyCrop(file: java.io.File, factor: Float) {
        if (factor <= 1.001f) return
        java.io.RandomAccessFile(file, "rw").use { patch(it.fd, null, 0L, null, factor, exif = false) }
    }

    private fun patch(fd: java.io.FileDescriptor, metadata: RawFrameMetadata?, timeMillis: Long, gps: GpsLocation?,
                      cropFactor: Float, exif: Boolean) {
        run {
            append(Os.fstat(fd).st_size, { offset, count ->
                ByteArray(count).also { bytes ->
                    var done = 0
                    while (done < count) {
                        val n = Os.pread(fd, bytes, done, count - done, offset + done)
                        require(n > 0) { "Truncated DNG metadata" }
                        done += n
                    }
                }
            }, { offset, bytes ->
                var done = 0
                while (done < bytes.size) {
                    val n = Os.pwrite(fd, bytes, done, bytes.size - done, offset + done)
                    require(n > 0) { "Could not append DNG metadata" }
                    done += n
                }
            }, metadata, timeMillis, gps, cropFactor, exif)
        }
    }

    internal fun append(
        originalSize: Long,
        read: (Long, Int) -> ByteArray,
        write: (Long, ByteArray) -> Unit,
        metadata: RawFrameMetadata?,
        timeMillis: Long,
        gps: GpsLocation?,
        cropFactor: Float = 1f,
        exif: Boolean = true
    ) {
        require(originalSize in 8..0xffff0000L) { "Unsupported DNG size" }
        val header = read(0, 8)
        val order = when (header.take(2)) {
            listOf(73.toByte(), 73.toByte()) -> ByteOrder.LITTLE_ENDIAN
            listOf(77.toByte(), 77.toByte()) -> ByteOrder.BIG_ENDIAN
            else -> error("Invalid TIFF byte order")
        }
        fun buffer(bytes: ByteArray) = ByteBuffer.wrap(bytes).order(order)
        require(buffer(header).getShort(2).toInt() == 42) { "Only classic TIFF is supported" }
        fun uint(b: ByteBuffer, offset: Int) = b.getInt(offset).toLong() and 0xffffffffL
        data class Directory(val entries: MutableMap<Int, ByteArray>, val next: Int,
                             val positions: MutableMap<Int, Long> = mutableMapOf())
        fun directory(offset: Long): Directory {
            if (offset == 0L) return Directory(sortedMapOf(), 0)
            require(offset in 8..originalSize - 2)
            val count = buffer(read(offset, 2)).short.toInt() and 65535
            require(count <= 4096 && offset + 6 + count * 12L <= originalSize)
            val bytes = read(offset + 2, count * 12 + 4)
            val entries = sortedMapOf<Int, ByteArray>()
            val positions = mutableMapOf<Int, Long>()
            repeat(count) { i ->
                val entry = bytes.copyOfRange(i * 12, i * 12 + 12)
                val tag = buffer(entry).short.toInt() and 65535
                require(entries.put(tag, entry) == null) { "Duplicate TIFF tag $tag" }
                positions[tag] = offset + 2 + i * 12L
            }
            return Directory(entries, buffer(bytes).getInt(count * 12), positions)
        }
        val root = directory(uint(buffer(header), 4))
        var end = (originalSize + 1) and -2L
        fun appendBytes(bytes: ByteArray): Long {
            val start = end
            require(start + bytes.size < 0xffffffffL)
            write(start, bytes)
            end = (start + bytes.size + 1) and -2L
            return start
        }
        fun merge(dir: Directory, fields: TiffFields) {
            fields.payloads.forEachIndexed { i, source ->
                val tag = fields.descriptors[i * 3]
                val type = fields.descriptors[i * 3 + 1]
                val count = fields.descriptors[i * 3 + 2]
                val bytes = source.copyOf()
                // Rational payloads are pairs of 32-bit integers, not 64-bit scalars.
                val unit = when (type) { 3 -> 2; 4, 5, 10 -> 4; 12 -> 8; else -> 1 }
                if (order == ByteOrder.BIG_ENDIAN && unit > 1) {
                    for (j in bytes.indices step unit) bytes.reverse(j, j + unit)
                }
                val entry = ByteBuffer.allocate(12).order(order)
                    .putShort(tag.toShort()).putShort(type.toShort()).putInt(count)
                if (bytes.size <= 4) entry.put(bytes) else entry.putInt(appendBytes(bytes).toInt())
                dir.entries[tag] = entry.array()
            }
        }
        fun emit(dir: Directory): Long {
            require(dir.entries.size <= 65535)
            val out = ByteBuffer.allocate(6 + dir.entries.size * 12).order(order)
            out.putShort(dir.entries.size.toShort())
            dir.entries.toSortedMap().values.forEach { out.put(it) }
            out.putInt(dir.next)
            return appendBytes(out.array())
        }
        fun subdirectory(tag: Int, fields: TiffFields?) {
            if (fields == null || fields.isEmpty) return
            val old = root.entries[tag]?.let {
                val b = buffer(it)
                require(b.getShort(2).toInt() == 4 && b.getInt(4) == 1)
                uint(b, 8)
            } ?: 0L
            val dir = directory(old)
            merge(dir, fields)
            merge(root, TiffFields().apply { longs(tag, emit(dir).toInt()) })
        }
        /** SHORT / LONG values of [entry], inline or at their offset; null for other types. */
        fun values(entry: ByteArray?): LongArray? {
            entry ?: return null
            val b = buffer(entry)
            val type = b.getShort(2).toInt()
            val count = b.getInt(4)
            val unit = when (type) { 3 -> 2; 4 -> 4; else -> return null }
            if (count !in 1..16) return null
            val data = if (unit * count <= 4) buffer(entry.copyOfRange(8, 12)) else buffer(read(uint(b, 8), unit * count))
            return LongArray(count) { if (unit == 2) (data.getShort(it * 2).toLong() and 0xffff) else uint(data, it * 4) }
        }
        // Crop mode: DefaultCrop of the raw image IFD (IFD0, or its first SubIFD when IFD0 is a preview), centred in
        // the active area like TinyDngMetadata writes it, so a second pass changes nothing.
        fun cropRect(dir: Directory): IntArray? {
            val active = values(dir.entries[50829])
            val w: Long; val h: Long
            if (active != null && active.size == 4) { h = active[2] - active[0]; w = active[3] - active[1] }
            else { w = values(dir.entries[256])?.firstOrNull() ?: return null; h = values(dir.entries[257])?.firstOrNull() ?: return null }
            return OutputCrop.rect(w.toInt(), h.toInt(), cropFactor)
        }
        /** Overwrites existing 2-value DefaultCrop tags where they are (big files keep IFD0 inside Android's read window). */
        fun cropInPlace(dir: Directory, r: IntArray): Boolean {
            val pairs = listOf(50719 to intArrayOf(r[0], r[1]), 50720 to intArrayOf(r[2], r[3]))
            val plans = pairs.map { (tag, v) ->
                val entry = dir.entries[tag] ?: return false
                val b = buffer(entry)
                val type = b.getShort(2).toInt()
                if (b.getInt(4) != 2) return false
                val data = when (type) {
                    3 -> ByteBuffer.allocate(4).order(order).putShort(v[0].toShort()).putShort(v[1].toShort())
                    4 -> ByteBuffer.allocate(8).order(order).putInt(v[0]).putInt(v[1])
                    5 -> ByteBuffer.allocate(16).order(order).putInt(v[0]).putInt(1).putInt(v[1]).putInt(1)
                    else -> return false
                }.array()
                if (type == 3 && v.any { it > 65535 }) return false
                Triple(tag, entry, data)
            }
            for ((tag, entry, data) in plans) {
                if (data.size <= 4) {
                    data.copyInto(entry, 8)
                    write(dir.positions.getValue(tag) + 8, data)
                } else write(uint(buffer(entry), 8), data)
            }
            return true
        }
        fun cropFields(r: IntArray) = TiffFields().apply { longs(50719, r[0], r[1]); longs(50720, r[2], r[3]) }
        var rootChanged = false
        if (cropFactor > 1.001f) {
            val subType = values(root.entries[254])?.firstOrNull() ?: 0L
            if (subType == 0L) cropRect(root)?.let { r ->
                if (!cropInPlace(root, r)) { merge(root, cropFields(r)); rootChanged = true }
            } else values(root.entries[330])?.takeIf { it.size == 1 }?.let { sub ->
                val dir = directory(sub[0])
                if ((values(dir.entries[254])?.firstOrNull() ?: 0L) == 0L) cropRect(dir)?.let { r ->
                    if (!cropInPlace(dir, r)) {
                        merge(dir, cropFields(r))
                        merge(root, TiffFields().apply { longs(330, emit(dir).toInt()) })
                        rootChanged = true
                    }
                }
            }
        }
        if (!exif || metadata == null) {
            if (!rootChanged) return
            val newRoot = emit(root)
            write(4, ByteBuffer.allocate(4).order(order).putInt(newRoot.toInt()).array())
            return
        }
        subdirectory(34665, DngExifDirectory.fields(metadata, timeMillis))
        subdirectory(34853, gps?.let(GpsTiffDirectory::fields))
        merge(root, TiffFields().apply {
            ascii(306, DngExifDirectory.dateTime(timeMillis))
            ascii(305, "RawLens")
            // Manual ISO past the sensor max: the extra is digital gain, carried
            // as BaselineExposure (unless a merge writer already set one).
            val gainEv = DigitalGain.ev(metadata.digitalGain)
            if (gainEv > 0.0 && 50730 !in root.entries) srationals(50730, doubleArrayOf(gainEv))
            // This names the embedded Camera2 matrices, not a vendor look/profile.
            if (50721 in root.entries && 50936 !in root.entries) {
                ascii(50936, "RawLens Camera2 calibration")
            }
        })
        val newRoot = emit(root)
        write(4, ByteBuffer.allocate(4).order(order).putInt(newRoot.toInt()).array())
    }
}
