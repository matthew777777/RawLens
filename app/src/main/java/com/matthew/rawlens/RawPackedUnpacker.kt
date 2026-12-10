// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Densely packed Bayer formats advertised by Camera2. */
enum class PackedRawFormat(val bitsPerPixel: Int) {
    RAW10(10),
    RAW12(12),
    RAW14(14);

    /** Packed data bytes per row, excluding padding. */
    fun packedRowBytes(width: Int): Int = width * bitsPerPixel / 8

    /** Camera2 stream value for session configuration. */
    fun toImageFormat(): Int = when (this) {
        RAW10 -> android.graphics.ImageFormat.RAW10
        RAW12 -> android.graphics.ImageFormat.RAW12
        RAW14 -> IMAGE_FORMAT_RAW14
    }

    companion object {
        /** Known packed formats by Camera2 stream value; null covers `RAW_SENSOR` and anything refused. */
        fun ofInt(format: Int): PackedRawFormat? = when (format) {
            android.graphics.ImageFormat.RAW10 -> RAW10
            android.graphics.ImageFormat.RAW12 -> RAW12
            IMAGE_FORMAT_RAW14 -> RAW14
            else -> null
        }
    }
}

/**
 * Candidate layouts for comparing vendor RAW14 output with a RAW_SENSOR reference.
 * Bytes 0..3 of each 7-byte group hold the top 8 bits of P0..P3 (per the
 * API documentation); the hypotheses differ only in how the 24 bits of
 * bytes 4..6 map to the four 6-bit tails. Exactly one should reproduce a
 * same-scene `RAW_SENSOR` frame; the derivation probe scores all four.
 */
enum class Raw14Candidate {
    /** Tails concatenated LSB-first: P0 in bits 0..5 up to P3 in 18..23. */
    LSB_FIRST,

    /** Tails concatenated MSB-first: P0 in bits 18..23 down to P3 in 0..5. */
    MSB_FIRST,

    /** Bytes 4..6 read reversed, then LSB-first tails. */
    BYTE_SWAPPED_LSB,

    /** Bytes 4..6 read reversed, then MSB-first tails. */
    BYTE_SWAPPED_MSB
}

object RawPackedUnpacker {
    /**
     * Decodes one packed plane into tight 16-bit codes (`width * height`
     * shorts, left-justified). Reads start at the buffer's current position
     * plus `planeOffset`; rows advance by `rowStrideBytes`.
     *
     * @throws IllegalArgumentException on odd geometry, short strides, or
     * truncated buffers: callers fall back to `RAW_SENSOR` instead.
     */
    fun decodePlaneToShorts(
        source: ByteBuffer,
        width: Int,
        height: Int,
        rowStrideBytes: Int,
        planeOffset: Int = 0,
        format: PackedRawFormat,
        byteOrder: ByteOrder = ByteOrder.nativeOrder()
    ): ShortArray {
        require(width > 0 && height > 0) { "Packed plane must be non-empty" }
        require(width % 4 == 0) { "Packed RAW needs width multiple of 4" }
        val packedBytes = format.packedRowBytes(width)
        require(rowStrideBytes >= packedBytes) {
            "Packed row stride $rowStrideBytes holds only $packedBytes bytes"
        }
        val input = source.duplicate().order(byteOrder)
        val origin = input.position() + planeOffset
        val lastRow = origin + (height - 1).toLong() * rowStrideBytes + packedBytes
        require(lastRow <= input.limit().toLong()) { "Packed buffer truncated for its stride" }

        val output = ShortArray(width * height)
        val shift = 16 - format.bitsPerPixel
        for (y in 0 until height) {
            val offset = y * width
            decodeRow(input, origin + y * rowStrideBytes, output, offset, width, format)
            for (i in offset until offset + width) output[i] = (output[i].toInt() shl shift).toShort()
        }
        return output
    }

    /** Writes tight RAW16 rows in the sensor's native code range. */
    internal fun unpackNativeCodes(
        source: ByteBuffer, width: Int, height: Int, rowStride: Int, format: PackedRawFormat,
        destination: ByteBuffer, crop: RawCrop = RawCrop(0, 0, width, height),
        scratchRow: ShortArray? = null
    ) {
        require(width > 0 && width % 4 == 0 && height > 0)
        val rowBytes = format.packedRowBytes(width)
        require(rowStride >= rowBytes && (height - 1L) * rowStride + rowBytes <= source.remaining())
        require(crop.left >= 0 && crop.top >= 0 &&
            crop.left.toLong() + crop.width <= width && crop.top.toLong() + crop.height <= height)
        val bytes = crop.width.toLong() * crop.height * Short.SIZE_BYTES
        require(bytes <= destination.capacity())
        destination.clear()
        destination.limit(bytes.toInt())
        destination.order(ByteOrder.nativeOrder())
        if (crop == RawCrop(0, 0, width, height) &&
            VfCpuNeon.unpackPacked(source, rowStride, destination, width, height, format)) return
        val row = scratchRow ?: ShortArray(width)
        val shorts = destination.asShortBuffer()
        for (y in crop.top until crop.top + crop.height) {
            decodeRow(source, source.position() + y * rowStride, row, 0, width, format)
            shorts.put(row, crop.left, crop.width)
        }
    }

    /** Reuses a tight, native-code plane for the CPU viewfinder on the camera thread. */
    internal class PreviewPlaneReader {
        private var storage: ByteBuffer? = null
        private var row = ShortArray(0)

        fun unpack(source: ByteBuffer, width: Int, height: Int, rowStride: Int,
                   format: PackedRawFormat): ByteBuffer {
            val bytes = 2L * width * height
            require(bytes in 1..Int.MAX_VALUE)
            val output = storage?.takeIf { it.capacity() >= bytes }
                ?: ByteBuffer.allocateDirect(bytes.toInt()).also { storage = it }
            if (row.size < width) row = ShortArray(width)
            unpackNativeCodes(source, width, height, rowStride, format, output, scratchRow = row)
            QuadCrop.swapIfActive(output, width, height)
            return output
        }
    }

    /**
     * Sparse native-code sampler for metering loops: decodes packed rows on
     * demand and caches the latest even and odd row (a Bayer quad reads both), so histograms and peaking pay per visited
     * row instead of per full frame. Throws like the full entry on bad
     * geometry; out-of-range samples throw [IllegalArgumentException].
     */
    class PackedSampleReader(
        source: ByteBuffer,
        val width: Int,
        val height: Int,
        val rowStrideBytes: Int,
        planeOffset: Int = 0,
        val format: PackedRawFormat,
        byteOrder: ByteOrder = ByteOrder.nativeOrder()
    ) {
        private val input = source.duplicate().order(byteOrder)
        private val origin = input.position() + planeOffset
        private val cachedRows = intArrayOf(-1, -1)
        private val rowCodes = Array(2) { ShortArray(width) }

        init {
            require(width > 0 && height > 0) { "Packed plane must be non-empty" }
            require(width % 4 == 0) { "Packed RAW needs width multiple of 4" }
            val packedBytes = format.packedRowBytes(width)
            require(rowStrideBytes >= packedBytes) {
                "Packed row stride $rowStrideBytes holds only $packedBytes bytes"
            }
            val lastRow = origin + (height - 1).toLong() * rowStrideBytes + packedBytes
            require(lastRow <= input.limit().toLong()) { "Packed buffer truncated for its stride" }
        }

        /** Native (unshifted) sample code at packed-plane coordinates. */
        fun codeAt(x: Int, y: Int): Int {
            require(x in 0 until width && y in 0 until height) {
                "Packed sample ($x, $y) outside ${width}x$height"
            }
            val slot = y and 1
            val codes = rowCodes[slot]
            if (y != cachedRows[slot]) {
                decodeRow(input, origin + y * rowStrideBytes, codes, 0, width, format)
                cachedRows[slot] = y
            }
            return codes[x].toInt() and 0xffff
        }

        /** Native codes of row [y] into [out] (width samples). */
        fun readRow(y: Int, out: ShortArray) {
            require(y in 0 until height && out.size >= width)
            decodeRow(input, origin + y * rowStrideBytes, out, 0, width, format)
        }

        /**
         * One sample decoded on its own: no row cache, so scattered reads (hot-pixel checks
         * read rows y-2..y+2 of scattered points) cost a few byte loads instead of a whole-row
         * unpack per cache miss, and concurrent readers are safe (absolute gets only).
         */
        fun pointCodeAt(x: Int, y: Int): Int {
            val row = origin + y * rowStrideBytes
            return when (format) {
                PackedRawFormat.RAW10 -> {
                    val base = row + (x ushr 2) * 5
                    val i = x and 3
                    ((input.get(base + i).toInt() and 0xff) shl 2) or
                        (((input.get(base + 4).toInt() and 0xff) ushr (2 * i)) and 0x03)
                }
                PackedRawFormat.RAW12 -> {
                    val base = row + (x ushr 1) * 3
                    val i = x and 1
                    ((input.get(base + i).toInt() and 0xff) shl 4) or
                        (((input.get(base + 2).toInt() and 0xff) ushr (4 * i)) and 0x0f)
                }
                PackedRawFormat.RAW14 -> {
                    val base = row + (x ushr 2) * 7
                    val i = x and 3
                    val low = (input.get(base + 4).toInt() and 0xff) or
                        ((input.get(base + 5).toInt() and 0xff) shl 8) or
                        ((input.get(base + 6).toInt() and 0xff) shl 16)
                    ((input.get(base + i).toInt() and 0xff) shl 6) or ((low ushr (6 * i)) and 0x3f)
                }
            }
        }
    }

    private fun decodeRow(
        input: ByteBuffer,
        rowBase: Int,
        output: ShortArray,
        outOffset: Int,
        width: Int,
        format: PackedRawFormat
    ) {
        var base = rowBase
        var out = outOffset
        var x = 0
        when (format) {
            // 4 pixels per 5 bytes: top 8 bits in bytes 0..3, low 2 bits
            // shared in byte 4 (P0 in bits 0..1 through P3 in bits 6..7).
            PackedRawFormat.RAW10 -> while (x < width) {
                val b0 = input.get(base).toInt() and 0xff
                val b1 = input.get(base + 1).toInt() and 0xff
                val b2 = input.get(base + 2).toInt() and 0xff
                val b3 = input.get(base + 3).toInt() and 0xff
                val shared = input.get(base + 4).toInt() and 0xff
                // Native codes (unshifted): callers left-justify.
                output[out++] = ((b0 shl 2) or (shared and 0x03)).toShort()
                output[out++] = ((b1 shl 2) or ((shared shr 2) and 0x03)).toShort()
                output[out++] = ((b2 shl 2) or ((shared shr 4) and 0x03)).toShort()
                output[out++] = ((b3 shl 2) or ((shared shr 6) and 0x03)).toShort()
                base += 5
                x += 4
            }
            // 2 pixels per 3 bytes: top 8 bits in bytes 0..1, low nibbles
            // shared in byte 2 (P0 low in bits 0..3, P1 low in bits 4..7).
            PackedRawFormat.RAW12 -> while (x < width) {
                val b0 = input.get(base).toInt() and 0xff
                val b1 = input.get(base + 1).toInt() and 0xff
                val shared = input.get(base + 2).toInt() and 0xff
                output[out++] = ((b0 shl 4) or (shared and 0x0f)).toShort()
                output[out++] = ((b1 shl 4) or ((shared shr 4) and 0x0f)).toShort()
                base += 3
                x += 2
            }
            // Android 17 RAW14: four high bytes followed by a little-endian
            // 24-bit word containing the six low bits of each pixel.
            PackedRawFormat.RAW14 -> while (x < width) {
                val low = (input.get(base + 4).toInt() and 0xff) or
                    ((input.get(base + 5).toInt() and 0xff) shl 8) or
                    ((input.get(base + 6).toInt() and 0xff) shl 16)
                for (i in 0 until 4) {
                    val high = input.get(base + i).toInt() and 0xff
                    output[out++] = ((high shl 6) or ((low ushr (6 * i)) and 0x3f)).toShort()
                }
                base += 7
                x += 4
            }
        }
    }

    /**
     * RAW14 derivation entry: same geometry rules as the packed formats
     * (width multiple of 4, 7 bytes per 4 pixels). `shiftBits` left-justifies
     * like the main entry; pass 0 to compare native codes against a
     * same-scene `RAW_SENSOR` frame.
     *
     * @throws IllegalArgumentException on odd geometry or truncated buffers.
     */
    internal fun decodeRaw14Plane(
        source: ByteBuffer,
        width: Int,
        height: Int,
        rowStrideBytes: Int,
        planeOffset: Int = 0,
        candidate: Raw14Candidate,
        shiftBits: Int = 2,
        byteOrder: ByteOrder = ByteOrder.nativeOrder()
    ): ShortArray {
        require(width > 0 && height > 0) { "Packed plane must be non-empty" }
        require(width % 4 == 0) { "Packed RAW needs width multiple of 4" }
        val packedBytes = width / 4 * 7
        require(rowStrideBytes >= packedBytes) {
            "Packed row stride $rowStrideBytes holds only $packedBytes bytes"
        }
        val input = source.duplicate().order(byteOrder)
        val origin = input.position() + planeOffset
        val lastRow = origin + (height - 1).toLong() * rowStrideBytes + packedBytes
        require(lastRow <= input.limit().toLong()) { "Packed buffer truncated for its stride" }

        val output = ShortArray(width * height)
        var out = 0
        for (y in 0 until height) {
            var base = origin + y * rowStrideBytes
            var x = 0
            while (x < width) {
                val top = IntArray(4) { input.get(base + it).toInt() and 0xff }
                val b4 = input.get(base + 4).toInt() and 0xff
                val b5 = input.get(base + 5).toInt() and 0xff
                val b6 = input.get(base + 6).toInt() and 0xff
                val word = when (candidate) {
                    Raw14Candidate.LSB_FIRST -> b4 or (b5 shl 8) or (b6 shl 16)
                    Raw14Candidate.MSB_FIRST -> b4 or (b5 shl 8) or (b6 shl 16)
                    Raw14Candidate.BYTE_SWAPPED_LSB -> b6 or (b5 shl 8) or (b4 shl 16)
                    Raw14Candidate.BYTE_SWAPPED_MSB -> b6 or (b5 shl 8) or (b4 shl 16)
                }
                val tails = when (candidate) {
                    Raw14Candidate.LSB_FIRST, Raw14Candidate.BYTE_SWAPPED_LSB ->
                        IntArray(4) { (word shr (6 * it)) and 0x3f }
                    Raw14Candidate.MSB_FIRST, Raw14Candidate.BYTE_SWAPPED_MSB ->
                        IntArray(4) { (word shr (6 * (3 - it))) and 0x3f }
                }
                for (i in 0 until 4) {
                    output[out++] = (((top[i] shl 6) or tails[i]) shl shiftBits).toShort()
                }
                base += 7
                x += 4
            }
        }
        return output
    }

    /**
     * Format-aware unpack for retained frames. Takes raw plane geometry
     * (never a [RawPlaneLayout], which rightly refuses packed strides):
     * `RAW_SENSOR` delegates untouched; known packed formats decode to
     * tight 16-bit samples in the native sensor range and flow through the same normalizer with the same crop
     * coordinates. Unknown formats throw: callers fall back to
     * `RAW_SENSOR` instead.
     */
    fun unpackFrameNormalized(
        source: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        format: Int,
        normalization: RawNormalization,
        sensorOriginX: Int = 0,
        sensorOriginY: Int = 0,
        crop: RawCrop = RawCrop(0, 0, width, height),
        byteOrder: ByteOrder = ByteOrder.nativeOrder()
    ): UnpackedRawCfa {
        if (format == android.graphics.ImageFormat.RAW_SENSOR) {
            return RawSensorUnpacker.unpackNormalized(
                source,
                RawPlaneLayout(width, height, rowStride, pixelStride, sensorOriginX, sensorOriginY),
                normalization, crop, byteOrder
            )
        }
        val packed = PackedRawFormat.ofInt(format)
            ?: throw IllegalArgumentException("Unsupported RAW stream format $format")
        val bytes = ByteBuffer.allocateDirect(Math.multiplyExact(Math.multiplyExact(width, height), Short.SIZE_BYTES))
        unpackNativeCodes(source, width, height, rowStride, packed, bytes)
        val tight = RawPlaneLayout(width, height, width * 2, 2, sensorOriginX, sensorOriginY)
        return RawSensorUnpacker.unpackNormalized(bytes, tight, normalization, crop, ByteOrder.nativeOrder())
    }

    /**
     * Derivation scoring: fraction of native codes within `toleranceCodes`
     * of the reference frame. Same size required; the probe logs one rate
     * per candidate and a human declares the winner.
     */
    internal fun matchRate(a: ShortArray, b: ShortArray, toleranceCodes: Int): Double {
        require(a.size == b.size) { "Frames must match to score" }
        if (a.isEmpty()) return 0.0
        var hits = 0L
        for (i in a.indices) {
            if (kotlin.math.abs(a[i].toInt() - b[i].toInt()) <= toleranceCodes) hits++
        }
        return hits.toDouble() / a.size
    }

}
