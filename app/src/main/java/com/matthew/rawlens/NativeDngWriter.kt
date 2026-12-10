// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CaptureResult
import java.io.OutputStream
import java.nio.ByteBuffer
import kotlin.math.roundToInt

/**
 * Zero-copy predicate for the DNG plane bridge: the plane is already a dense
 * unpacked-16-bit raster (no buffer offset, no row padding, 2-byte pixels).
 * Reference HALs deliver exactly this layout, so DNG writes take the buffer
 * as-is; anything else falls back to the staging repack. File top-level (not
 * an object member) so host tests exercise it without loading the native lib.
 */
internal fun isContiguousUnpackedRaw(
    bufferOffset: Int,
    rowStride: Int,
    pixelStride: Int,
    width: Int
): Boolean = bufferOffset == 0 && rowStride == width * 2 && pixelStride == 2

/** Camera2 metadata/stride bridge into the pinned TinyDNG v3 writer. */
internal object NativeDngWriter {
    @Synchronized
    /**
     * @param jxl store the mosaic as a lossless JPEG XL codestream (DNG 1.7,
     * Compression 52546) instead of raw bytes; implies DNG 1.7 version tags.
     * @param losslessJpeg store original CFA codes in standard lossless JPEG tiles.
     */
    fun write(
        outputStream: OutputStream,
        image: RawImageView,
        metadata: RawFrameMetadata,
        result: CaptureResult,
        overrides: DngMetadataOverrides,
        jxl: Boolean = false,
        losslessJpeg: Boolean = false
    ) {
        overrides.validate()
        val plane = image.buffer?.takeIf { image.planeCount == 1 }
            ?: error("RAW_SENSOR must expose exactly one image plane")
        val packed = PackedRawFormat.ofInt(image.format)
        if (packed == null) {
            require(image.pixelStride >= 2) { "RAW_SENSOR pixel stride cannot hold 16 bits" }
        } else {
            require(losslessJpeg) { "Packed RAW needs the lossless JPEG writer" }
        }

        val geometry = metadata.bufferGeometry as? RawBufferGeometry.Supported
        val originX = geometry?.sensorOriginX ?: 0
        val originY = geometry?.sensorOriginY ?: 0
        val active = geometry?.processingCrop ?: RawCrop(0, 0, image.width, image.height)
        val sensorPattern = metadata.cfaPattern
            ?: error("Camera2 did not report a supported Bayer CFA arrangement")
        val outputPattern = sensorPattern.shifted(originX, originY)

        val declaredBlack = overrides.blackLevels
            ?: metadata.blackLevels?.toList()?.map(Float::toDouble)
            ?: error("Camera2 did not report black levels")
        val black = DoubleArray(4) { outputIndex ->
            val x = outputIndex and 1
            val y = outputIndex shr 1
            val sourceIndex = (((y + originY) and 1) shl 1) or ((x + originX) and 1)
            declaredBlack[sourceIndex]
        }
        val white = (overrides.whiteLevel ?: metadata.whiteLevel?.toDouble()
            ?: error("Camera2 did not report a white level")).roundToInt()
        if (overrides.blackLevels == null && overrides.whiteLevel == null &&
            (metadata.blackLevelSource == BlackLevelSource.SAMPLED ||
                metadata.whiteLevelSource == WhiteLevelSource.SAMPLED)
        ) {
            Log.w("RawLensDng", "DNG levels sampled from frame (HAL-reported levels unusable): " +
                "black=${black.joinToString(",")} white=$white")
        }
        val tags = TinyDngMetadata.create(metadata, overrides, outputPattern,
            black, white, active, dng17 = jxl, quad = image.quadBayer)
        metadata.focalLengthMm?.takeIf { it.isFinite() && it > 0f }?.let {
            tags.reals(37386, doubleArrayOf(it.toDouble()), 5)
        }
        metadata.aperture?.takeIf { it.isFinite() && it > 0f }?.let {
            tags.reals(33437, doubleArrayOf(it.toDouble()), 5)
        }
        val bytes = Math.multiplyExact(Math.multiplyExact(image.width, image.height), 2)
        val mosaic = if (packed == null) contiguousRawBuffer(image, plane) else {
            rawScratch(bytes).also {
                RawPackedUnpacker.unpackNativeCodes(plane, image.width, image.height, image.rowStride, packed, it)
            }
        }
        if (losslessJpeg) {
            require(!jxl)
            val fields = TiffFields().apply {
                tags.payloads.forEachIndexed { i, payload ->
                    val descriptor = tags.descriptors.subList(i * 3, i * 3 + 3)
                    // The tiled writer supplies NewSubfileType itself.
                    if (descriptor[0] != 254) {
                        descriptors.addAll(descriptor)
                        payloads.add(payload)
                    }
                }
            }
            TinyDngImageWriter.writeLosslessCfa(outputStream, image.width, image.height,
                mosaic.duplicate().apply { limit(bytes) }, fields)
            return
        }
        writeNative(mosaic, image.width, image.height,
            tags.descriptors.toIntArray(), tags.payloads.toTypedArray(), outputStream, jxl)
    }

    private external fun writeNative(raw: ByteBuffer, width: Int, height: Int,
        descriptors: IntArray, payloads: Array<ByteArray>, output: OutputStream, jxl: Boolean)

    init { System.loadLibrary("rawLensDng") }

    private fun contiguousRawBuffer(image: RawImageView, plane: ByteBuffer): ByteBuffer {
        val source = plane.duplicate()
        val offset = source.position()
        val required = offset.toLong() + (image.height - 1L) * image.rowStride +
            (image.width - 1L) * image.pixelStride + 2L
        require(required <= source.limit()) { "RAW_SENSOR plane is truncated" }
        if (isContiguousUnpackedRaw(offset, image.rowStride, image.pixelStride, image.width)) {
            source.position(0)
            return source
        }
        val requiredBytes = Math.multiplyExact(Math.multiplyExact(image.width, image.height), 2)
        val output = rawScratch(requiredBytes)
        output.clear()
        output.limit(requiredBytes)
        for (y in 0 until image.height) {
            for (x in 0 until image.width) {
                val index = offset + y * image.rowStride + x * image.pixelStride
                output.put(source.get(index))
                output.put(source.get(index + 1))
            }
        }
        output.flip()
        return output
    }

    // Camera RAW buffers commonly have padded rows. Reuse one direct staging allocation instead
    // of allocating ~width*height*2 native bytes for every DNG. JNI DNG writing is synchronous,
    // and write() is synchronized so the shared staging storage cannot be overwritten concurrently.
    private var rawScratch: ByteBuffer? = null

    private fun rawScratch(bytes: Int): ByteBuffer =
        rawScratch?.takeIf { it.capacity() >= bytes }
            ?: ByteBuffer.allocateDirect(bytes).also { rawScratch = it }

}
