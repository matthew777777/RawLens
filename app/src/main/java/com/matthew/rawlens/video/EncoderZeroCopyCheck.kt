// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.HardwareBuffer
import android.media.Image
import android.media.ImageWriter
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import androidx.annotation.RequiresApi
import java.nio.ByteOrder
import java.time.Duration
import kotlin.math.abs

/** Where an encoder picture keeps its planes, in bytes. Measured once per take. */
internal data class EncoderLayout(val yStrideB: Int, val uvStrideB: Int, val uvBaseB: Int) {
    fun strides(width: Int, height: Int) = intArrayOf(yStrideB, uvStrideB, width, height, uvBaseB)

    companion object {
        /** From Android's plane view; only luma followed by U,V,U,V 16-bit words can be written by our shaders. */
        fun of(yStride: Int, uvStride: Int, pixelStrides: List<Int>, uOffset: Long, vOffset: Long, width: Int, height: Int): EncoderLayout {
            check(pixelStrides == listOf(2, 4, 4) && vOffset == uOffset + 2) { "not P010: $pixelStrides, U $uOffset, V $vOffset" }
            check(yStride >= width * 2 && uvStride >= width * 2 && yStride % 4 == 0 && uvStride % 4 == 0) { "rows $yStride / $uvStride" }
            check(uOffset % 4 == 0L && uOffset >= yStride.toLong() * height && uOffset < 1L shl 25) { "colour plane at $uOffset" }
            return EncoderLayout(yStride, uvStride, uOffset.toInt())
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
        /** Next free encoder picture, ready to be written; waits while the encoder still holds them all. */
        fun next(writer: ImageWriter): EncoderTarget {
            if (Build.VERSION.SDK_INT < 33) error("Needs Android 13+")
            val image = writer.dequeueInputImage()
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
    private const val TRIAL_FRAMES = 4

    private fun layoutOf(writer: ImageWriter, width: Int, height: Int): EncoderLayout =
        writer.dequeueInputImage().use { image ->
            val p = image.planes
            check(p.size == 3) { "${p.size} planes" }
            val o = checkNotNull(VfEglImport.planeOffsets(p[0].buffer, p[1].buffer, p[2].buffer)) { "planes not readable" }
            EncoderLayout.of(p[0].rowStride, p[1].rowStride, p.map { it.pixelStride }, o[0], o[1], width, height)
        }

    /** Layout of the encoder's pictures, or throws with the reason they cannot be used. Nothing gets encoded. */
    fun verify(writer: ImageWriter, width: Int, height: Int): EncoderLayout {
        val t0 = System.nanoTime()
        val layout = layoutOf(writer, width, height)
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
                    repeat(2) { draw(reference, intArrayOf(width * 2, width * 2, width, height)) }
                    draw(target.buffer, layout.strides(width, height))
                    val expected = checkNotNull(VfEglImport.sampleLinearP010Grid(reference, width, height, GRID, GRID))
                    val planes = target.image.planes
                    check(planes.size == 3) { "${planes.size} planes" }
                    val bytes = planes.map { it.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN) }
                    compare(expected, width, height) { channel, x, y ->
                        val p = planes[channel]
                        bytes[channel].getShort(y * p.rowStride + x * p.pixelStride).toInt() and 0xffff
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
    fun trial(name: String, colors: EncodedVideoProbe.Target) {
        if (Build.VERSION.SDK_INT < 33) error("Needs Android 13+")
        val (w, h) = colors.width to colors.height
        val encoder = MediaCodec.createByCodecName(name)
        var surface: Surface? = null
        var writer: ImageWriter? = null
        try {
            EncodedVideoProbe.configureRecording(encoder, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            surface = encoder.createInputSurface()
            writer = newWriter(surface, w, h)
            encoder.start()
            verify(writer, w, h)
            repeat(TRIAL_FRAMES) { n ->
                val target = EncoderTarget.next(writer)
                target.buffer.close()
                target.image.timestamp = n * 1_000_000_000L / colors.fps
                writer.queueInputImage(target.image)
            }
            encoder.signalEndOfInputStream()
            val info = MediaCodec.BufferInfo()
            val until = SystemClock.elapsedRealtime() + 2_000
            var frames = 0
            while (frames < TRIAL_FRAMES) {
                check(SystemClock.elapsedRealtime() < until) { "only $frames of $TRIAL_FRAMES test pictures came out" }
                val i = encoder.dequeueOutputBuffer(info, 20_000)
                if (i < 0) continue
                if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) frames++
                encoder.releaseOutputBuffer(i, false)
            }
        } finally {
            runCatching { writer?.close() }
            runCatching { encoder.release() }
            runCatching { surface?.release() }
        }
    }

    @RequiresApi(33)
    fun newWriter(surface: Surface, width: Int, height: Int): ImageWriter {
        // Asked here, so an encoder never sees a failed allocation.
        val usage = EncodedVideoProbe.ZERO_COPY_USAGES.firstOrNull {
            HardwareBuffer.isSupported(width, height, HardwareBuffer.YCBCR_P010, 1, it)
        } ?: error("this phone has no such pictures")
        Log.i("EncodedVideo", "zero-copy pictures usage=0x${usage.toString(16)}")
        return ImageWriter.Builder(surface)
            .setImageFormat(ImageFormat.YCBCR_P010)
            .setMaxImages(EncodedVideoProbe.WRITER_MAX_IMAGES)
            .setUsage(usage)
            .build()
    }

    /** [expected] = Y, U, V words per grid point, row by row; [read] takes plane coordinates. Pure. */
    internal fun compare(expected: IntArray, width: Int, height: Int, read: (channel: Int, x: Int, y: Int) -> Int) {
        var n = 0
        val seen = Array(3) { HashSet<Int>() }
        for (gy in 0 until GRID) for (gx in 0 until GRID) {
            val x = ((width - 2) * gx / (GRID - 1)) and -2
            val y = ((height - 2) * gy / (GRID - 1)) and -2
            for (channel in 0..2) {
                val want = expected[n++]
                val got = if (channel == 0) read(0, x, y) else read(channel, x / 2, y / 2)
                seen[channel].add(want)
                // One 10-bit step (64) for rounding; anything more is a different place in memory.
                check(abs(got - want) <= 64) { "plane $channel differs at $x,$y: $got, expected $want" }
            }
        }
        check(seen.all { it.size > 2 }) { "test picture too flat to prove anything" }
    }
}

/** What this phone's encoders did with zero-copy pictures. Forgotten after a system update. */
internal object ZeroCopyMemory {
    private const val TRYING = "trying"
    private const val OK = "ok"
    private const val FAILED = "failed"
    private fun prefs(ctx: Context) = ctx.getSharedPreferences("encoded_video_quirks", Context.MODE_PRIVATE)
    private fun get(ctx: Context, key: String) = prefs(ctx).getString("zero_copy_$key", null)
        ?.takeIf { it.endsWith("|" + Build.FINGERPRINT) }?.substringBefore('|')
    // commit: the note must be on disk before a driver can take the app down.
    private fun put(ctx: Context, key: String, state: String) {
        prefs(ctx).edit().putString("zero_copy_$key", "$state|${Build.FINGERPRINT}").commit()
    }

    fun failed(ctx: Context, codec: String) = get(ctx, codec) == FAILED
    fun markFailed(ctx: Context, codec: String) = put(ctx, codec, FAILED)

    /** True once test pictures of this size went through; the first call runs them, a crash or failure counts as no. */
    fun proven(ctx: Context, codec: String, colors: EncodedVideoProbe.Target): Boolean {
        val key = "${codec}_${colors.width}x${colors.height}"
        val known = get(ctx, key)
        if (known != null) return known == OK
        put(ctx, key, TRYING)
        val t0 = SystemClock.elapsedRealtime()
        val problem = try { EncoderZeroCopyCheck.trial(codec, colors); null } catch (e: Exception) { e.message ?: e.javaClass.simpleName }
        put(ctx, key, if (problem == null) OK else FAILED)
        Log.i("EncodedVideo", "zero-copy trial $key: ${problem ?: "ok"} in ${SystemClock.elapsedRealtime() - t0} ms")
        return problem == null
    }
}
