// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Embedded JPEG preview for DNGs our own writers produce.
 *
 * Phone galleries (realme/OPPO Photos, many file managers) show a DNG's
 * embedded preview instead of developing the RAW; without one they show
 * black (realme GT 7 Pro packed RAW10 DNGs, 2026-12-06: the file itself
 * rendered fine in LibRaw and Apple RAW). DngCreator files carry a
 * thumbnail; the TinyDNG/HDR+ writers did not.
 *
 * Layout: the preview IFD (NewSubfileType 1, JPEG, PreviewColorSpace sRGB)
 * and a copy of IFD0 plus a SubIFDs tag are appended at the end of the
 * file, and the header points at the new IFD0. The RAW strip and all
 * existing tag data stay where they are, byte for byte.
 */
internal object DngPreview {
    const val LONG_EDGE = 1024

    /** Settings -> General -> "Embed JPEG preview in DNGs". Off: the file stays as its writer left it. */
    const val KEY = "dng_embed_jpeg_preview"

    fun enabled(context: android.content.Context): Boolean =
        context.getSharedPreferences(SettingsBackup.STORE_MAIN, android.content.Context.MODE_PRIVATE).getBoolean(KEY, true)

    /**
     * Quick sRGB render (2x2 bin, white balance, auto exposure, gamma) of
     * a normalized CFA (0 = black, 1 = white). Returns ARGB pixels.
     */
    fun render(cfa: UnpackedRawCfa, neutral: DoubleArray?): Triple<Int, Int, IntArray> {
        val binW = cfa.width / 2
        val binH = cfa.height / 2
        val step = maxOf(1, (maxOf(binW, binH) + LONG_EDGE - 1) / LONG_EDGE)
        val w = binW / step
        val h = binH / step
        val gains = FloatArray(3) { c ->
            val n = neutral?.getOrNull(c)?.takeIf { it > 1e-4 } ?: 1.0
            (1.0 / n).toFloat()
        }
        val g0 = gains[1]
        for (c in 0..2) gains[c] /= g0
        val ox = cfa.sourceCrop.left
        val oy = cfa.sourceCrop.top
        val rgb = FloatArray(w * h * 3)
        val luma = FloatArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val bx = x * step * 2
            val by = y * step * 2
            var r = 0f; var g = 0f; var b = 0f
            for (dy in 0..1) for (dx in 0..1) {
                val v = cfa.values[(by + dy) * cfa.width + bx + dx]
                when (cfa.pattern.colorAt(ox + bx + dx, oy + by + dy)) {
                    CfaColor.RED -> r = v
                    CfaColor.GREEN -> g += v * 0.5f
                    CfaColor.BLUE -> b = v
                }
            }
            val i = y * w + x
            rgb[i * 3] = r * gains[0]; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b * gains[2]
            luma[i] = 0.25f * rgb[i * 3] + 0.5f * g + 0.25f * rgb[i * 3 + 2]
        }
        return Triple(w, h, finish(rgb, luma, w, h))
    }

    /**
     * Same quick look as [render] straight from the sensor codes (single stills through TinyDNG, which
     * writes no thumbnail: OnePlus 13 50 MP 2026-12-10, "file is corrupted" in a viewer, RAW itself fine).
     * Each output pixel averages 2x2 colour cells. Null without levels or a CFA.
     */
    fun renderRaw(view: RawImageView, metadata: RawFrameMetadata): Triple<Int, Int, IntArray>? {
        val cfa = metadata.cfaPattern ?: return null
        val black = metadata.blackLevels?.takeIf { it.size == 4 } ?: return null
        val white = metadata.whiteLevel ?: return null
        val geometry = metadata.bufferGeometry as? RawBufferGeometry.Supported
        val originX = geometry?.sensorOriginX ?: 0
        val originY = geometry?.sensorOriginY ?: 0
        val shift = if (view.quadBayer) 1 else 0
        val cell = 2 shl shift
        val cellsX = view.width / cell
        val cellsY = view.height / cell
        val step = maxOf(2, (maxOf(cellsX, cellsY) + LONG_EDGE - 1) / LONG_EDGE)
        val w = cellsX / step
        val h = cellsY / step
        if (w < 1 || h < 1) return null
        val neutral = metadata.neutralColorPoint?.toDoubleArray()
        val gains = FloatArray(3) { c -> (1.0 / (neutral?.getOrNull(c)?.takeIf { it > 1e-4 } ?: 1.0)).toFloat() }
        val g0 = gains[1]
        for (c in 0..2) gains[c] /= g0
        // Per pixel of one cell: colour and level scale.
        val colour = IntArray(cell * cell)
        val low = FloatArray(cell * cell)
        val scale = FloatArray(cell * cell)
        for (y in 0 until cell) for (x in 0 until cell) {
            val sx = (x shr shift) + originX
            val sy = (y shr shift) + originY
            val i = y * cell + x
            colour[i] = cfa.colorAt(sx, sy).ordinal
            low[i] = black[((sy and 1) shl 1) or (sx and 1)]
            if (white <= low[i]) return null
            // 2x2 cells per output pixel; green has two sites per Bayer cell.
            scale[i] = gains[colour[i]] / ((white - low[i]) * 4 * (1 shl (2 * shift)) * (if (colour[i] == 1) 2 else 1))
        }
        val code = view.pointReader()
        val rgb = FloatArray(w * h * 3)
        val luma = FloatArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val i = y * w + x
            for (dy in 0 until cell * 2) for (dx in 0 until cell * 2) {
                val k = (dy % cell) * cell + dx % cell
                rgb[i * 3 + colour[k]] += (code(x * step * cell + dx, y * step * cell + dy) - low[k]) * scale[k]
            }
            luma[i] = 0.25f * rgb[i * 3] + 0.5f * rgb[i * 3 + 1] + 0.25f * rgb[i * 3 + 2]
        }
        return Triple(w, h, finish(rgb, luma, w, h))
    }

    /**
     * Same quick look as [render] from a merged linear RGB image (interleaved, white = [white]),
     * point-sampled to [LONG_EDGE]: the Linear RGB DNGs (MFSR / LK-R / HDR) had no preview, so
     * phone galleries and messengers decoded the whole 50 MP file to show it (S26 Ultra 2026-12-09:
     * Telegram froze sending a 181 MB LK-R DNG).
     */
    fun renderLinear(width: Int, height: Int, rgb: java.nio.FloatBuffer, neutral: DoubleArray?, white: Float = 1f): Triple<Int, Int, IntArray> {
        val step = maxOf(1, (maxOf(width, height) + LONG_EDGE - 1) / LONG_EDGE)
        val w = width / step
        val h = height / step
        val gains = FloatArray(3) { c -> (1.0 / (neutral?.getOrNull(c)?.takeIf { it > 1e-4 } ?: 1.0)).toFloat() }
        val g0 = gains[1]
        for (c in 0..2) gains[c] /= g0 * white
        val out = FloatArray(w * h * 3)
        val luma = FloatArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val src = 3 * ((y * step + step / 2) * width + x * step + step / 2)
            val i = y * w + x
            for (c in 0..2) {
                val v = rgb.get(src + c)
                out[i * 3 + c] = if (v.isFinite()) v * gains[c] else 0f
            }
            luma[i] = 0.25f * out[i * 3] + 0.5f * out[i * 3 + 1] + 0.25f * out[i * 3 + 2]
        }
        return Triple(w, h, finish(out, luma, w, h))
    }

    /** Auto exposure (median to ~18 % grey, highlights legible) + sRGB gamma -> ARGB. */
    private fun finish(rgb: FloatArray, luma: FloatArray, w: Int, h: Int): IntArray {
        val sorted = luma.copyOf().also { it.sort() }
        val median = sorted[sorted.size / 2].coerceAtLeast(1e-5f)
        val p99 = sorted[(sorted.size * 99) / 100].coerceAtLeast(1e-5f)
        val gain = minOf(0.18f / median, 1.0f / p99 * 1.2f, 16f).coerceAtLeast(1f)
        val out = IntArray(w * h)
        for (i in 0 until w * h) {
            var px = 0xff shl 24
            for (c in 0..2) {
                val v = (rgb[i * 3 + c] * gain).coerceIn(0f, 1f)
                val s = if (v <= 0.0031308f) v * 12.92f else 1.055f * Math.pow(v.toDouble(), 1 / 2.4).toFloat() - 0.055f
                px = px or ((s * 255f + 0.5f).toInt().coerceIn(0, 255) shl (16 - 8 * c))
            }
            out[i] = px
        }
        return out
    }

    /** Android-only: JPEG-encodes [render]. */
    fun jpeg(cfa: UnpackedRawCfa, neutral: DoubleArray?, quality: Int = 85): Triple<Int, Int, ByteArray> =
        jpeg(render(cfa, neutral), quality)

    /** Android-only: JPEG-encodes an ARGB render. */
    fun jpeg(render: Triple<Int, Int, IntArray>, quality: Int = 85): Triple<Int, Int, ByteArray> {
        val (w, h, px) = render
        val bmp = android.graphics.Bitmap.createBitmap(px, w, h, android.graphics.Bitmap.Config.ARGB_8888)
        val bytes = ByteArrayOutputStream().also {
            bmp.compress(android.graphics.Bitmap.CompressFormat.JPEG, quality, it)
        }.toByteArray()
        bmp.recycle()
        return Triple(w, h, bytes)
    }

    /**
     * Appends a JPEG preview IFD to a little- or big-endian classic TIFF/DNG
     * held in [dng]; returns the new file bytes. Throws on BigTIFF, an IFD0
     * that already has SubIFDs, or a malformed header.
     */
    fun append(dng: ByteArray, jpeg: ByteArray, width: Int, height: Int): ByteArray {
        val head = Head.parse(dng.size.toLong()) { offset, n -> dng.copyOfRange(offset.toInt(), offset.toInt() + n) }
        val (base, tail) = tail(head, dng.size.toLong(), jpeg, width, height)
        val out = ByteBuffer.allocate((base + tail.size).toInt()).order(head.order)
        out.put(dng)
        out.position(4); out.putInt(head.newIfd0)
        out.position(base.toInt()); out.put(tail)
        return out.array()
    }

    /**
     * [append] on a file already written (pread / pwrite on [fd]): the image data stays on disk,
     * only IFD0 (a few hundred bytes) is read. Same bytes as [append] would produce.
     */
    fun appendToFile(fd: java.io.FileDescriptor, jpeg: ByteArray, width: Int, height: Int) {
        val size = android.system.Os.fstat(fd).st_size
        fun read(offset: Long, n: Int): ByteArray {
            val bytes = ByteArray(n)
            var done = 0
            while (done < n) {
                val r = android.system.Os.pread(fd, bytes, done, n - done, offset + done)
                if (r <= 0) throw java.io.IOException("DNG preview: short read at ${offset + done}")
                done += r
            }
            return bytes
        }
        fun write(offset: Long, bytes: ByteArray) {
            var done = 0
            while (done < bytes.size) {
                done += android.system.Os.pwrite(fd, bytes, done, bytes.size - done, offset + done)
            }
        }
        appendTo(size, ::read, ::write, jpeg, width, height)
    }

    /** [appendToFile] on any random-access storage of [size] bytes; returns the offset of the new IFD0. */
    internal fun appendTo(size: Long, read: (Long, Int) -> ByteArray, write: (Long, ByteArray) -> Unit,
                          jpeg: ByteArray, width: Int, height: Int): Long {
        val head = Head.parse(size, read)
        // Free zero gap between the directory and the pixel data (writers' extraHead / reserve_head): the
        // preview and the new IFD0 stay in the first few hundred KB, where stream readers look (Android
        // Skia RAW buffers 100 MB; a new IFD0 at the end of a 240 MB file hid Orientation, S26 Ultra x3
        // 2026-12-09). Used only when the whole directory lies before the first strip / tile and the
        // tail fits between its end and that strip; otherwise the tail goes at the end as before.
        val firstData = head.firstDataOffset(read)
        val usedEnd = firstData?.let { head.directoryEnd(read, size) }
        val inGap = firstData != null && usedEnd != null && usedEnd <= firstData &&
            ((usedEnd + 1) and 1L.inv()) + tailBytes(jpeg.size) <= firstData &&
            read(usedEnd, (firstData - usedEnd).coerceAtMost(tailBytes(jpeg.size).toLong()).toInt()).all { it == 0.toByte() }
        val (base, tail) = tail(head, if (inGap) usedEnd!! else size, jpeg, width, height)
        if (!inGap && base > size) write(size, ByteArray((base - size).toInt()))
        write(base, tail)
        // Header last: until here the file is the complete original.
        write(4, ByteBuffer.allocate(4).order(head.order).putInt(head.newIfd0).array())
        return head.newIfd0.toLong()
    }

    /** IFD0 of a classic TIFF, read through [read] (offset, length). */
    private class Head(val order: ByteOrder, val entries: List<ByteArray>, val nextOfIfd0: Int, val ifd0: Long = 0) {
        var newIfd0 = 0
        /**
         * End of everything IFD0 points at (its entries' out-of-line values, EXIF / GPS directories and
         * their values), or null when a pointer leaves the file.
         */
        fun directoryEnd(read: (Long, Int) -> ByteArray, size: Long): Long? {
            fun typeSize(t: Int) = when (t) { 1, 2, 6, 7 -> 1; 3, 8 -> 2; 4, 9, 11, 13 -> 4; 5, 10, 12 -> 8; else -> 1 }
            fun valuesEnd(e: ByteBuffer): Long {
                val bytes = typeSize(e.getShort(2).toInt() and 0xffff).toLong() * (e.getInt(4).toLong() and 0xffffffffL)
                return if (bytes <= 4) 0L else (e.getInt(8).toLong() and 0xffffffffL) + bytes
            }
            var end = ifd0 + 2 + 12L * entries.size + 4
            for (raw in entries) {
                val e = ByteBuffer.wrap(raw).order(order)
                val tag = e.getShort(0).toInt() and 0xffff
                // Strip / tile offset arrays count; the strips they point at are not read here.
                end = maxOf(end, valuesEnd(e))
                if (tag == 34665 || tag == 34853) {
                    val sub = e.getInt(8).toLong() and 0xffffffffL
                    if (sub + 2 > size) return null
                    val n = ByteBuffer.wrap(read(sub, 2)).order(order).short.toInt() and 0xffff
                    if (sub + 2 + 12L * n + 4 > size) return null
                    end = maxOf(end, sub + 2 + 12L * n + 4)
                    val body = ByteBuffer.wrap(read(sub + 2, 12 * n)).order(order)
                    for (i in 0 until n) {
                        val se = ByteArray(12).also { body.position(i * 12); body.get(it) }
                        end = maxOf(end, valuesEnd(ByteBuffer.wrap(se).order(order)))
                    }
                }
            }
            return if (end > size) null else end
        }

        /** First StripOffsets / TileOffsets value (LONG), or null when absent. */
        fun firstDataOffset(read: (Long, Int) -> ByteArray): Long? {
            for (e in entries) {
                val b = ByteBuffer.wrap(e).order(order)
                val tag = b.getShort(0).toInt() and 0xffff
                if (tag != 273 && tag != 324) continue
                val type = b.getShort(2).toInt() and 0xffff
                val n = b.getInt(4)
                if (type != 4 || n < 1) return null
                val v = b.getInt(8).toLong() and 0xffffffffL
                return if (n == 1) v else ByteBuffer.wrap(read(v, 4)).order(order).int.toLong() and 0xffffffffL
            }
            return null
        }
        companion object {
            fun parse(size: Long, read: (Long, Int) -> ByteArray): Head {
                val h = read(0, 8)
                val order = when {
                    h[0] == 'I'.code.toByte() && h[1] == 'I'.code.toByte() -> ByteOrder.LITTLE_ENDIAN
                    h[0] == 'M'.code.toByte() && h[1] == 'M'.code.toByte() -> ByteOrder.BIG_ENDIAN
                    else -> throw IllegalArgumentException("not a TIFF")
                }
                val hb = ByteBuffer.wrap(h).order(order)
                require(hb.getShort(2).toInt() == 42) { "not a classic TIFF" }
                val ifd0 = hb.getInt(4).toLong() and 0xffffffffL
                require(ifd0 + 2 <= size) { "IFD0 past end of file" }
                val count = ByteBuffer.wrap(read(ifd0, 2)).order(order).short.toInt() and 0xffff
                val body = ByteBuffer.wrap(read(ifd0 + 2, count * 12 + 4)).order(order)
                val entries = (0 until count).map { i -> ByteArray(12).also { body.position(i * 12); body.get(it) } }
                require(entries.none { ByteBuffer.wrap(it).order(order).short.toInt() and 0xffff == 330 }) {
                    "IFD0 already has SubIFDs"
                }
                return Head(order, entries, body.getInt(count * 12), ifd0)
            }
        }
    }

    /** Bytes [tail] needs for a [jpegSize] preview beyond IFD0's own entries (a generous bound, even). */
    fun tailBytes(jpegSize: Int): Int = ((jpegSize + 4096) + 1) and 1.inv()

    /** Layout at [size] (word aligned): [preview IFD][BitsPerSample data][JPEG][new IFD0]; returns (base, bytes). */
    private fun tail(head: Head, size: Long, jpeg: ByteArray, width: Int, height: Int): Pair<Long, ByteArray> {
        val base = size + (size and 1)
        require(base + jpeg.size + 4096 < Int.MAX_VALUE) { "DNG too large for a classic TIFF preview" }
        val count = head.entries.size
        val previewTags = 10
        val previewIfdSize = 2 + previewTags * 12 + 4
        val bpsOffset = base + previewIfdSize
        val jpegOffset = bpsOffset + 6
        val ifd0New = jpegOffset + jpeg.size + (jpeg.size and 1)
        val total = ifd0New + 2 + (count + 1) * 12 + 4
        val out = ByteBuffer.allocate((total - base).toInt()).order(head.order)
        fun entry(tag: Int, type: Int, n: Int, value: Int) {
            out.putShort(tag.toShort()); out.putShort(type.toShort()); out.putInt(n)
            if (type == 3 && n == 1) { out.putShort(value.toShort()); out.putShort(0) } else out.putInt(value)
        }
        out.putShort(previewTags.toShort())
        entry(254, 4, 1, 1)                 // NewSubfileType: reduced-resolution preview
        entry(256, 4, 1, width)
        entry(257, 4, 1, height)
        entry(258, 3, 3, bpsOffset.toInt()) // BitsPerSample 8,8,8
        entry(259, 3, 1, 7)                 // JPEG
        entry(262, 3, 1, 6)                 // YCbCr
        entry(273, 4, 1, jpegOffset.toInt()) // StripOffsets
        entry(277, 3, 1, 3)                 // SamplesPerPixel
        entry(279, 4, 1, jpeg.size)         // StripByteCounts
        entry(50970, 4, 1, 2)               // PreviewColorSpace: sRGB
        out.putInt(0)
        out.position((bpsOffset - base).toInt())
        repeat(3) { out.putShort(8) }
        out.position((jpegOffset - base).toInt()); out.put(jpeg)
        // Copy of IFD0 with SubIFDs (330, LONG, 1) inserted in tag order.
        out.position((ifd0New - base).toInt())
        out.putShort((count + 1).toShort())
        var inserted = false
        for (e in head.entries) {
            val tag = ByteBuffer.wrap(e).order(head.order).short.toInt() and 0xffff
            if (!inserted && tag > 330) { entry(330, 4, 1, base.toInt()); inserted = true }
            out.put(e)
        }
        if (!inserted) entry(330, 4, 1, base.toInt())
        out.putInt(head.nextOfIfd0)
        head.newIfd0 = ifd0New.toInt()
        return base to out.array()
    }
}
