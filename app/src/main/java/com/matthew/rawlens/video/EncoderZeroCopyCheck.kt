// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.DataSpace
import android.hardware.HardwareBuffer
import android.media.Image
import android.media.ImageWriter
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.os.Build
import android.util.Log
import android.view.Surface
import androidx.annotation.RequiresApi
import java.nio.ByteOrder
import java.time.Duration
import kotlin.math.abs

/** Where an encoder picture keeps its planes, in bytes. Measured once per take. */
internal data class EncoderLayout(val yStrideB: Int, val uvStrideB: Int, val uvBaseB: Int, val eightBit: Boolean = false) {
    /** For the native calls. The last value tells P010 (10) from NV12 (8). */
    fun strides(width: Int, height: Int) = intArrayOf(yStrideB, uvStrideB, width, height, uvBaseB, if (eightBit) 8 else 10)

    companion object {
        /** Our own buffer holding tight NV12. */
        fun ownNv12(width: Int, height: Int) = EncoderLayout(width, width, width * height, eightBit = true)

        /** From Android's plane view; only luma followed by U,V,U,V samples (P010, NV12) can be written by our shaders. */
        fun of(yStride: Int, uvStride: Int, pixelStrides: List<Int>, uOffset: Long, vOffset: Long, width: Int, height: Int,
               eightBit: Boolean = false): EncoderLayout {
            val b = if (eightBit) 1 else 2
            check(pixelStrides == listOf(b, 2 * b, 2 * b) && vOffset == uOffset + b) { "not ${if (eightBit) "NV12" else "P010"}: $pixelStrides, U $uOffset, V $vOffset" }
            check(yStride >= width * b && uvStride >= width * b && yStride % 4 == 0 && uvStride % 4 == 0) { "rows $yStride / $uvStride" }
            check(uOffset % 4 == 0L && uOffset >= yStride.toLong() * height && uOffset < 1L shl 25) { "colour plane at $uOffset" }
            return EncoderLayout(yStride, uvStride, uOffset.toInt(), eightBit)
        }
    }
}

/** An encoder picture the GPU may write straight into. Close it, or queue [image] and close only [buffer]. */
internal class EncoderTarget(val image: Image, val buffer: HardwareBuffer) {
    fun close() {
        try { buffer.close() } catch (_: Exception) {}
        try { image.close() } catch (_: Exception) {}
    }

    companion object {
        /**
         * 8-bit pictures say "JPEG colours" (BT.601, full range) by default, and encoders write that into the
         * file; ours are BT.709 limited. 10-bit ones keep the colours the encoder was configured with.
         * [fullRange] is the tag of a full-range take, for either kind.
         */
        @RequiresApi(33)
        fun tagged(image: Image, fullRange: Int? = null): Image = image.apply {
            if (fullRange != null) dataSpace = fullRange
            else if (format == ImageFormat.YUV_420_888) dataSpace = DataSpace.DATASPACE_BT709
        }

        /** Next free encoder picture, ready to be written; waits while the encoder still holds them all. */
        fun next(writer: ImageWriter, fullRange: Int? = null): EncoderTarget {
            if (Build.VERSION.SDK_INT < 33) error("Needs Android 13+")
            val image = tagged(writer.dequeueInputImage(), fullRange)
            var buffer: HardwareBuffer? = null
            try {
                // getHardwareBuffer does not wait for the encoder's last read; getPlanes would.
                image.fence.use { fence ->
                    check(!fence.isValid || fence.await(Duration.ofSeconds(1))) { "Encoder buffer acquire fence timed out" }
                }
                buffer = image.hardwareBuffer ?: error("Encoder picture has no hardware buffer")
                return EncoderTarget(image, buffer)
            } catch (e: Exception) {
                buffer?.close()
                image.close()
                throw e
            }
        }
    }
}

/**
 * Proves that the GPU can write the encoder's own pictures: draws a coloured ramp into one
 * and into our plain P010 buffer, then compares what Android's own plane view reads back.
 * The planes are where Android says they are: some makers pad the picture height.
 */
internal object EncoderZeroCopyCheck {
    private const val GRID = 16
    private const val SRC = 64

    fun layoutOf(writer: ImageWriter, width: Int, height: Int, eightBit: Boolean): EncoderLayout =
        writer.dequeueInputImage().use { image ->
            val p = image.planes
            check(p.size == 3) { "${p.size} planes" }
            val o = checkNotNull(VfEglImport.planeOffsets(p[0].buffer, p[1].buffer, p[2].buffer)) { "planes not readable" }
            EncoderLayout.of(p[0].rowStride, p[1].rowStride, p.map { it.pixelStride }, o[0], o[1], width, height, eightBit)
        }

    /** Layout of the encoder's pictures, or throws with the reason they cannot be used. Nothing gets encoded.
     *  The develop pipelines must already be the ones for [eightBit]. */
    fun verify(writer: ImageWriter, width: Int, height: Int, eightBit: Boolean): EncoderLayout {
        val t0 = System.nanoTime()
        val layout = layoutOf(writer, width, height, eightBit)
        val target = EncoderTarget.next(writer)
        try {
            HardwareBuffer.create(SRC, SRC, HardwareBuffer.RGBA_FP16, 1,
                // No GPU_DATA_BUFFER: allocators before gralloc 4.1 refuse it on pictures.
                HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT or
                    HardwareBuffer.USAGE_CPU_WRITE_OFTEN).use { ramp ->
                check(VfEglImport.fillHalfGradient(ramp, SRC, SRC, 7) > 0) { "test picture not writable" }
                checkNotNull(VfEglImport.createLinearP010(width, height)) { "no reference buffer" }.use { reference ->
                    // Unequal gains: colour planes must differ from each other and from grey.
                    val (dims, params) = VfVideoGrade.packGrade(intArrayOf(width, height), floatArrayOf(0.9f, 0.6f, 0.6f, 0.3f),
                        VfVideoGrade.IDENTITY_CCM, 0f, false, profile = EncodedVideoProfile.BT709)
                    fun draw(into: HardwareBuffer, strides: IntArray) {
                        val rc = VfVideoGrade.gradeYuvBlockingNative(ramp, into, dims, intArrayOf(SRC, SRC), params, strides, 0, 1)
                        check(rc == VfVulkan.OK) { "GPU cannot write it ($rc)" }
                    }
                    // Twice: some drivers read a picture the processor just wrote as empty the first time.
                    repeat(2) { draw(reference, if (eightBit) EncoderLayout.ownNv12(width, height).strides(width, height)
                        else intArrayOf(width * 2, width * 2, width, height)) }
                    draw(target.buffer, layout.strides(width, height))
                    val expected = checkNotNull(if (eightBit) VfEglImport.sampleLinearNv12Grid(reference, width, height, GRID, GRID)
                        else VfEglImport.sampleLinearP010Grid(reference, width, height, GRID, GRID))
                    val planes = target.image.planes
                    check(planes.size == 3) { "${planes.size} planes" }
                    val bytes = planes.map { it.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN) }
                    compare(expected, width, height, if (eightBit) 1 else 64) { channel, x, y ->
                        val p = planes[channel]
                        val at = y * p.rowStride + x * p.pixelStride
                        if (eightBit) bytes[channel].get(at).toInt() and 0xff else bytes[channel].getShort(at).toInt() and 0xffff
                    }
                }
            }
            Log.i("EncodedVideo", "zero-copy check passed ${width}x$height $layout " +
                "in ${(System.nanoTime() - t0) / 1_000_000} ms")
            return layout
        } finally {
            target.close()
        }
    }

    /**
     * Sends a few test pictures through an encoder of its own: some encoders accept such
     * pictures and stop on the first one. Throws unless video comes out.
     */
    fun trial(name: String, colors: EncodedVideoProbe.Target, eightBit: Boolean = false) {
        if (Build.VERSION.SDK_INT < 33) error("Needs Android 13+")
        val (w, h) = colors.width to colors.height
        val encoder = MediaCodec.createByCodecName(name)
        var surface: Surface? = null
        var writer: ImageWriter? = null
        try {
            EncodedVideoProbe.configureRecording(encoder, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            surface = encoder.createInputSurface()
            writer = newWriter(surface, w, h, eightBit)
            encoder.start()
            verify(writer, w, h, eightBit)
            val out = writer
            EncoderTrial.pictures(encoder, colors.fps) { ptsNs ->
                val target = EncoderTarget.next(out)
                target.buffer.close()
                target.image.timestamp = ptsNs
                out.queueInputImage(target.image)
            }
        } finally {
            runCatching { writer?.close() }
            runCatching { encoder.release() }
            runCatching { surface?.release() }
        }
    }

    @RequiresApi(33)
    fun newWriter(surface: Surface, width: Int, height: Int, eightBit: Boolean): ImageWriter {
        // Asked here, so an encoder never sees a failed allocation.
        val usage = EncodedVideoProbe.ZERO_COPY_USAGES.firstOrNull {
            HardwareBuffer.isSupported(width, height, if (eightBit) HardwareBuffer.YCBCR_420_888 else HardwareBuffer.YCBCR_P010, 1, it)
        } ?: error("this phone has no such pictures")
        Log.i("EncodedVideo", "zero-copy pictures usage=0x${usage.toString(16)}")
        return ImageWriter.Builder(surface)
            .setImageFormat(if (eightBit) ImageFormat.YUV_420_888 else ImageFormat.YCBCR_P010)
            .setMaxImages(EncodedVideoProbe.WRITER_MAX_IMAGES)
            .setUsage(usage)
            .build()
    }

    /** [expected] = Y, U, V words per grid point, row by row; [read] takes plane coordinates. Pure. */
    internal fun compare(expected: IntArray, width: Int, height: Int, step: Int = 64, read: (channel: Int, x: Int, y: Int) -> Int) {
        var n = 0
        val seen = Array(3) { HashSet<Int>() }
        for (gy in 0 until GRID) for (gx in 0 until GRID) {
            val x = ((width - 2) * gx / (GRID - 1)) and -2
            val y = ((height - 2) * gy / (GRID - 1)) and -2
            for (channel in 0..2) {
                val want = expected[n++]
                val got = if (channel == 0) read(0, x, y) else read(channel, x / 2, y / 2)
                seen[channel].add(want)
                // One [step] (a 10-bit code is 64) for rounding; anything more is a different place in memory.
                check(abs(got - want) <= step) { "plane $channel differs at $x,$y: $got, expected $want" }
            }
        }
        check(seen.all { it.size > 2 }) { "test picture too flat to prove anything" }
    }
}

/** Which takes hand 8-bit pictures over without a copy, and the names their trials are remembered by. */
internal object ZeroCopyPlan {
    /** "2": the first name also holds failures that were only a take without a camera, so every encoder is tried anew. */
    const val KEY = "zero_copy2_"
    fun key(codec: String, eightBit: Boolean) = "$KEY$codec" + if (eightBit) "_8bit" else ""

    /** A guess for loading the right shaders early; a wrong one costs only their late loading. */
    fun expects8Bit(ctx: android.content.Context, codec: VideoCodec, force8Bit: Boolean, profile: EncodedVideoProfile,
                    width: Int, height: Int, fps: Int, asked: Boolean? = null,
                    direct: Boolean = true): Boolean {
        val avc = codec == VideoCodec.H264
        if (!avc && codec != VideoCodec.HEVC) return false
        if (profile != EncodedVideoProfile.BT709 && profile != EncodedVideoProfile.ACES) return false
        if (!avc && !force8Bit && !EncodedVideoRecorder.Hevc10Quirk.hevc10Broken(ctx)) return false
        val name = (if (avc) EncodedVideoProbe.preferredAvcEncoderAt(width, height, fps)
            else EncodedVideoProbe.preferredMain8EncoderAt(width, height, fps)) ?: return false
        return EncodedVideoProbe.writerPathAvailable() &&
            EncodedVideoProbe.zeroCopyWanted(asked, direct, EncoderMemory.failed(ctx, key(name, true)))
    }
}
