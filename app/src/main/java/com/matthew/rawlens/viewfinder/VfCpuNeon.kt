// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer

/**
 * Fast native CPU fallback for the RAW viewfinder: one aligned Bayer quad per
 * display texel into canonical R/Gr/Gb/B order, normalized in Q6 fixed-point
 * integer exactly like the zero-copy GPU tiers ([VfLevels]).
 *
 * The old Kotlin sampler is gone: per-sample `ByteBuffer.getShort` bounds
 * checks cost ~100+ ms per frame. This path runs in
 * `app/src/main/cpp/viewfinder/vf_cpu_neon.cpp` (scalar integer core, threaded row
 * bands, no allocation and no per-sample checks) — single-digit milliseconds
 * for a 1080px frame.
 *
 * Both buffers must be direct: the camera plane and the viewfinder's
 * `Frame.pixels` already are. Arguments are validated in Kotlin (same contract
 * as the old sampler) so unit tests cover the contract without the native lib;
 * pixel parity is covered by the instrumented test on device.
 */
internal object VfCpuNeon {
    const val OK = 0
    const val BAD_ARGUMENT = 1
    const val OVERFLOW = 2
    const val NOT_DIRECT = 3

    /** Maximum VF long edge, shared with the viewfinder's reusable buffers. */
    const val MAX_EDGE = 1080

    val available: Boolean

    init {
        var loaded = false
        try {
            System.loadLibrary("rawLensVfEgl")
            loaded = true
        } catch (_: UnsatisfiedLinkError) {
            loaded = false
        }
        available = loaded
    }

    /**
     * Native packed RAW unpack to tight native-order 16-bit codes. False (nothing
     * usable written) when the library or direct buffers are missing: the caller
     * decodes in Kotlin. Geometry and [source] size are validated by the caller.
     */
    fun unpackPacked(
        source: ByteBuffer, rowStride: Int, destination: ByteBuffer,
        width: Int, height: Int, format: PackedRawFormat
    ): Boolean = available && source.isDirect && destination.isDirect && unpackNative(
        source, source.position(), rowStride, destination, width, height, format.bitsPerPixel
    ) == OK

    private external fun unpackNative(
        source: ByteBuffer, sourceOffset: Int, rowStride: Int, destination: ByteBuffer,
        width: Int, height: Int, bits: Int
    ): Int

    fun describe(code: Int): String = when (code) {
        OK -> "ok"
        BAD_ARGUMENT -> "bad-argument"
        OVERFLOW -> "overflow"
        NOT_DIRECT -> "not-direct"
        else -> "code-$code"
    }

    /**
     * Copy one aligned Bayer quad per display texel into [destination] as
     * canonical R/Gr/Gb/B samples (bytes, or IEEE half floats when
     * [halfOutput] is true). Live viewfinders use half floats so shading and WB
     * do not amplify early byte rounding. Mirrors the sampler geometry:
     * even [left]/[top]/[step], [step] >= 2, 1..[MAX_EDGE] extents.
     *
     * [packed]: [source] holds the camera's packed rows; only the shown samples are decoded and
     * [pixelStride] is ignored.
     *
     * @throws IllegalArgumentException on bad geometry, short buffers, or
     * non-direct buffers (checked before the native call, so host unit tests
     * exercise the contract without the .so).
     * @throws IllegalStateException when the native library or call fails.
     */
    fun copy(
        source: ByteBuffer, rowStride: Int, pixelStride: Int, left: Int, top: Int,
        width: Int, height: Int, step: Int, channels: IntArray, black: FloatArray,
        white: Float, destination: ByteBuffer, halfOutput: Boolean = false,
        packed: PackedRawFormat? = null
    ) {
        require(left % 2 == 0 && top % 2 == 0 && step >= 2 && step % 2 == 0) {
            "Unaligned quad geometry left=$left top=$top step=$step"
        }
        require(width > 0 && height > 0 && width <= MAX_EDGE && height <= MAX_EDGE) {
            "Bad VF extent ${width}x$height"
        }
        require(channels.size == 4 && black.size == 4) { "channels/black must have 4 entries" }
        require(channels.all { it in 0..3 }) { "channels must be sensor sites 0..3" }
        require(rowStride > 0 && pixelStride > 0) { "Bad strides row=$rowStride px=$pixelStride" }
        require(white.isFinite() && white > 0f && black.all { it.isFinite() }) {
            "Bad levels white=$white"
        }
        require(source.isDirect && destination.isDirect) { "VfCpuNeon needs direct buffers" }
        val needOut = width * height * (if (halfOutput) 8 else 4)
        require(destination.remaining() >= needOut) {
            "destination holds ${destination.remaining()}, needs $needOut"
        }
        val lastX = left.toLong() + (width - 1).toLong() * step + 1
        val lastY = top.toLong() + (height - 1).toLong() * step + 1
        require(lastX >= 0 && lastY >= 0) { "Quad geometry overflows" }
        if (packed != null) {
            val rowBytes = packed.bytesThrough(lastX)
            require(rowBytes <= rowStride) { "Packed row stride $rowStride holds less than $rowBytes" }
            require(source.remaining().toLong() >= lastY * rowStride + rowBytes) {
                "source holds ${source.remaining()}, needs ${lastY * rowStride + rowBytes}"
            }
        } else if (pixelStride == 2 && rowStride % 2 == 0) {
            val shortsPerRow = rowStride / 2
            val needShorts = lastY * shortsPerRow + lastX + 1
            require(source.remaining().toLong() >= needShorts * 2) {
                "source holds ${source.remaining()}, needs ${needShorts * 2}"
            }
        } else {
            val needSrc = lastY * rowStride + lastX * pixelStride + 2
            require(source.remaining().toLong() >= needSrc) {
                "source holds ${source.remaining()}, needs $needSrc"
            }
        }
        if (!available) throw IllegalStateException("vf native library unavailable")
        val (blackQ, denQ) = VfLevels.toFixedQ6(black, white)
        val levels = IntArray(8) { i -> if (i < 4) blackQ[i] else denQ[i - 4] }
        val srcOffset = source.position()
        val dstOffset = destination.position()
        val code = try {
            if (packed != null) copyPackedNative(
                source, srcOffset, rowStride, packed.bitsPerPixel, left, top,
                width, height, step, channels, levels,
                destination, dstOffset, halfOutput
            ) else copyNative(
                source, srcOffset, rowStride, pixelStride, left, top,
                width, height, step, channels, levels,
                destination, dstOffset, halfOutput
            )
        } catch (e: UnsatisfiedLinkError) {
            throw IllegalStateException("vf native sampler missing", e)
        }
        if (code != OK) throw IllegalStateException("vf native sampler failed: ${describe(code)}")
        destination.position(dstOffset + needOut)
        destination.flip()
    }

    /**
     * @param levels Q6 fixed-point [blackQ0..3, denQ0..3] from [VfLevels] (the
     * native core is pure integer; blackQ >= 0, 1 <= denQ <= 65535*64).
     */
    external fun copyNative(
        source: ByteBuffer, srcOffset: Int, rowStride: Int, pixelStride: Int,
        left: Int, top: Int, width: Int, height: Int, step: Int,
        channels: IntArray, levels: IntArray,
        destination: ByteBuffer, dstOffset: Int, halfOutput: Boolean = false
    ): Int

    /** [copyNative] on camera-packed RAW10/12/14 rows ([bits]), decoding only the shown samples. */
    private external fun copyPackedNative(
        source: ByteBuffer, srcOffset: Int, rowStride: Int, bits: Int,
        left: Int, top: Int, width: Int, height: Int, step: Int,
        channels: IntArray, levels: IntArray,
        destination: ByteBuffer, dstOffset: Int, halfOutput: Boolean
    ): Int

    /** Merge staging ([MergeInputStaging]): uninitialised malloc buffer, free with SrpBridge.nativeFreeDirect. */
    external fun stageAlloc(bytes: Long): ByteBuffer?

    /** [bytes] of the open file [fd] as a shared mapping ([MergeSpool]); null = no space. Free with [spoolUnmap]. */
    external fun spoolMap(fd: Int, bytes: Long): ByteBuffer?
    external fun spoolUnmap(buffer: ByteBuffer)

    /** Largest RAW16 sample of the plane ([offset] bytes in, [rowStridePx] samples per row); -1 = bad arguments. */
    external fun stageMax(source: ByteBuffer, offset: Int, rowStridePx: Int, width: Int, height: Int): Int

    /** RAW16 plane into [destination]: bits 16 = tight RAW16 rows, 10/12 = MIPI RAW10/RAW12. [OK] or an error code. */
    external fun stageCopy(
        source: ByteBuffer, offset: Int, rowStridePx: Int, width: Int, height: Int, bits: Int, destination: ByteBuffer
    ): Int
}
