// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.HardwareBuffer
import android.media.Image
import android.media.ImageWriter
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Zero copy without a camera or light: the GPU draws moving coloured ramps into the
 * encoder's own pictures, the video is encoded, decoded and compared with what was drawn.
 *
 * Opt-in: `-e rawlensZeroCopy true`. Every size reports; only a wrong picture or a broken
 * encoder fails, a refusal by the start check does not (the app copies then).
 */
@RunWith(AndroidJUnit4::class)
class EncoderZeroCopyDeviceTest {
    private fun say(text: String) = Log.i("ZeroCopyTest", text)

    @Test fun drawnPicturesSurviveTheEncoder() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("rawlensZeroCopy") == "true")
        assumeTrue(Build.VERSION.SDK_INT >= 33)
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        fun spv(name: String) = context.assets.open("shaders/vf/$name.spv").use { it.readBytes() }
        check(VfVulkan.initNative(spv("vf_superpixel_linear")) == VfVulkan.OK)
        check(VfVulkan.initF16Native(spv("vf_superpixel_f16")) == VfVulkan.OK)
        check(VfVideoGrade.initGradeNative(spv("vf_videograde")) == VfVulkan.OK)
        check(VfVideoGrade.initGradeYuvNative(spv("vf_gradeyuv")) == VfVulkan.OK)
        check(VfVideoGrade.gradeLutUploadNative(VfVideoGrade.bakeLut(VfVideoGrade.DEFAULT_CONTRAST)) == VfVulkan.OK)
        say("phone ${Build.MANUFACTURER} ${Build.MODEL} ${Build.HARDWARE} soc=${Build.SOC_MODEL} sdk=${Build.VERSION.SDK_INT}")
        val bad = ArrayList<String>()
        for ((w, h) in listOf(3840 to 2160, 2560 to 1440, 1920 to 1080, 3840 to 1608)) {
            val result = try { oneSize(w, h) } catch (e: Throwable) { "FAILED ${e.javaClass.simpleName}: ${e.message}" }
            say("RESULT ${w}x$h $result")
            if (result.startsWith("FAILED")) bad += "${w}x$h $result"
        }
        assertTrue(bad.joinToString("; "), bad.isEmpty())
    }

    private fun oneSize(w: Int, h: Int): String {
        if (Build.VERSION.SDK_INT < 33) return "SKIPPED"
        val name = EncodedVideoProbe.preferredHwEncoderAt(w, h, 30) ?: EncodedVideoProbe.preferredForce10EncoderAt(w, h, 30)
            ?: return "SKIPPED no hardware encoder"
        val encoder = MediaCodec.createByCodecName(name)
        var writer: ImageWriter? = null
        var decoder: MediaCodec? = null
        try {
            val target = EncodedVideoProfile.BT709.targetColors().copy(width = w, height = h, fps = 30, bitrate = 60_000_000)
            EncodedVideoProbe.configureRecording(encoder, target, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            val surface = encoder.createInputSurface()
            writer = try { EncoderZeroCopyCheck.newWriter(surface, w, h) } catch (e: Exception) { return "REFUSED $name: ${e.message}" }
            encoder.start()
            val layout = try { EncoderZeroCopyCheck.verify(writer, w, h) } catch (e: Exception) { return "REFUSED $name: ${e.message}" }

            val truth = ArrayList<IntArray>()
            val packets = ArrayList<Pair<ByteArray, MediaCodec.BufferInfo>>()
            var ownMs = 0.0
            var directMs = 0.0
            var broke: Exception? = null
            val drain = Thread { try {
                val info = MediaCodec.BufferInfo()
                val until = SystemClock.elapsedRealtime() + 8_000
                while (SystemClock.elapsedRealtime() < until) {
                    val i = encoder.dequeueOutputBuffer(info, 20_000)
                    if (i < 0) continue
                    val bytes = ByteArray(info.size).also { encoder.getOutputBuffer(i)!!.apply { position(info.offset) }.get(it) }
                    packets += bytes to MediaCodec.BufferInfo().apply { set(0, bytes.size, info.presentationTimeUs, info.flags) }
                    encoder.releaseOutputBuffer(i, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                }
            } catch (e: Exception) { broke = e } }.apply { start() }
            try { HardwareBuffer.create(SRC, SRC, HardwareBuffer.RGBA_FP16, 1, HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
                HardwareBuffer.USAGE_GPU_COLOR_OUTPUT or HardwareBuffer.USAGE_CPU_WRITE_OFTEN).use { ramp ->
                VfEglImport.createLinearP010(w, h)!!.use { own ->
                    for (n in 0 until FRAMES) {
                        check(VfEglImport.fillHalfGradient(ramp, SRC, SRC, n * 3) > 0)
                        val (dims, params) = VfVideoGrade.packGrade(intArrayOf(w, h), floatArrayOf(0.9f, 0.6f, 0.6f, 0.3f),
                            VfVideoGrade.IDENTITY_CCM, 0f, false, profile = EncodedVideoProfile.BT709)
                        fun draw(into: HardwareBuffer, strides: IntArray): Double {
                            val t = System.nanoTime()
                            val rc = VfVideoGrade.gradeYuvBlockingNative(ramp, into, dims, intArrayOf(SRC, SRC), params, strides, n % 3, 1)
                            check(rc == VfVulkan.OK) { "draw $rc" }
                            return (System.nanoTime() - t) / 1e6
                        }
                        val tight = intArrayOf(w * 2, w * 2, w, h)
                        draw(own, tight)
                        ownMs += draw(own, tight)
                        truth += VfEglImport.sampleLinearP010Grid(own, w, h, GRID, GRID)!!
                        val t = EncoderTarget.next(writer)
                        directMs += draw(t.buffer, layout.strides(w, h))
                        t.image.timestamp = n * 33_333_333L
                        writer.queueInputImage(t.image)
                        t.buffer.close()
                    }
                }
            }
            encoder.signalEndOfInputStream()
            } catch (e: Exception) { broke = broke ?: e }
            drain.join()
            // Expected on Snapdragon 8 Gen 1: the app's own trial must notice and keep the copy.
            broke?.let { e ->
                val trial = try { EncoderZeroCopyCheck.trial(name, target); "MISSED" } catch (t: Exception) { "caught" }
                return (if (trial == "caught") "BREAKS, trial caught it" else "FAILED, trial missed it") + " $name: ${e.javaClass.simpleName} ${e.message}"
            }
            val video = packets.filter { it.second.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0 && it.first.isNotEmpty() }
            check(video.size == FRAMES) { "${video.size} of $FRAMES frames came out" }

            decoder = MediaCodec.createDecoderByType(EncodedVideoProbe.MIME)
            decoder.configure(MediaFormat.createVideoFormat(EncodedVideoProbe.MIME, w, h).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010)
            }, null, null, 0)
            decoder.start()
            var sent = 0
            var seen = 0
            var worst = 0.0
            val info = MediaCodec.BufferInfo()
            val until = SystemClock.elapsedRealtime() + 8_000
            while (seen < FRAMES && SystemClock.elapsedRealtime() < until) {
                if (sent < packets.size) decoder.dequeueInputBuffer(5_000).takeIf { it >= 0 }?.let { i ->
                    val (bytes, p) = packets[sent++]
                    decoder.getInputBuffer(i)!!.put(bytes)
                    decoder.queueInputBuffer(i, 0, bytes.size, p.presentationTimeUs, p.flags)
                }
                val i = decoder.dequeueOutputBuffer(info, 5_000)
                if (i < 0) continue
                if (info.size > 0) {
                    val n = ((info.presentationTimeUs + 16_000) / 33_333).toInt()
                    decoder.getOutputImage(i)!!.use { worst = maxOf(worst, difference(it, truth[n], w, h)) }
                    seen++
                }
                decoder.releaseOutputBuffer(i, false)
            }
            val text = "$name $layout difference=${"%.1f".format(worst)}/1023 drawOwn=${"%.1f".format(ownMs / FRAMES)}ms " +
                "drawEncoder=${"%.1f".format(directMs / FRAMES)}ms decoded=$seen"
            return if (seen == FRAMES && worst < 12) "OK $text" else "FAILED $text"
        } finally {
            runCatching { decoder?.release() }
            runCatching { writer?.close() }
            runCatching { encoder.release() }
        }
    }

    /** Mean difference in 10-bit steps over the grid, worst plane. Decoders may hand out 8 or 10 bit. */
    private fun difference(image: Image, truth: IntArray, w: Int, h: Int): Double {
        val ten = image.format == ImageFormat.YCBCR_P010
        val planes = image.planes
        val data: List<ByteBuffer> = planes.map { it.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN) }
        val sum = DoubleArray(3)
        var n = 0
        for (gy in 0 until GRID) for (gx in 0 until GRID) for (c in 0..2) {
            val x = (((w - 2) * gx / (GRID - 1)) and -2) / if (c == 0) 1 else 2
            val y = (((h - 2) * gy / (GRID - 1)) and -2) / if (c == 0) 1 else 2
            val at = y * planes[c].rowStride + x * planes[c].pixelStride
            val got = if (ten) (data[c].getShort(at).toInt() and 0xffff) shr 6 else (data[c].get(at).toInt() and 0xff) * 4
            sum[c] += abs(got - (truth[n++] shr 6)).toDouble()
        }
        return sum.max() / (GRID * GRID)
    }

    private companion object {
        const val FRAMES = 12
        const val GRID = 16
        const val SRC = 64
    }
}
