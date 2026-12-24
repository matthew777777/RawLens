package com.matthew.rawlens

import android.graphics.ImageFormat
import android.media.ImageWriter
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Hardware APV check (Firebase Test Lab / any Android 16 phone): per APV
 * encoder, the APV_ANDROID configure (422-10, VBR, intra, 3.7 bpp) through
 * direct P010 buffers and through ImageWriter P010 over the input Surface;
 * 4K30 synthetic frames, encode fps, sample sizes, and the LOG colour patch
 * on the real csd-0 + access units. Results: logcat tag ApvHwTest.
 */
@RunWith(AndroidJUnit4::class)
class ApvHardwareDeviceTest {
    private val tag = "ApvHwTest"
    private val w = 3840
    private val h = 2160
    private val fps = 30
    private val frames = 90

    @Test
    fun hardwareApvEncoders() {
        assumeTrue("Android 16 needed", Build.VERSION.SDK_INT >= 36)
        Log.i(tag, "device ${Build.MANUFACTURER} ${Build.MODEL} soc=${Build.SOC_MODEL} sdk=${Build.VERSION.SDK_INT}")
        val infos = ApvEncoderPool.encoders()
        Log.i(tag, "APV encoders: ${infos.joinToString { "${it.name}(hw=${ApvEncoderPool.isHardware(it)})" }}" +
            " hasHardware=${ApvEncoderPool.hasHardwareEncoder()}")
        assumeTrue("no APV encoder", infos.isNotEmpty())
        for (info in infos) {
            val caps = info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_APV)
            val vc = caps.videoCapabilities
            Log.i(tag, "${info.name}: colorFormats=${caps.colorFormats.joinToString()} " +
                "profiles=${caps.profileLevels.joinToString { "${it.profile}/${it.level}" }} " +
                "bitrate=${vc?.bitrateRange} widths=${vc?.supportedWidths} heights=${vc?.supportedHeights} " +
                "4K30=${vc?.areSizeAndRateSupported(w, h, 30.0)} 4K60=${vc?.areSizeAndRateSupported(w, h, 60.0)} " +
                "1080p60=${vc?.areSizeAndRateSupported(1920, 1080, 60.0)}")
            for (surface in listOf(false, true)) {
                val fmt = if (surface) MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
                    else MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010
                if (fmt !in caps.colorFormats) {
                    Log.i(tag, "${info.name} ${mode(surface)}: colour format not listed"); continue
                }
                runCatching { encode(info.name, surface, vc?.bitrateRange?.clamp(bitrate()) ?: bitrate()) }
                    .onFailure { Log.w(tag, "${info.name} ${mode(surface)}: FAILED ${it.javaClass.simpleName}: ${it.message}") }
            }
        }
    }

    private fun mode(surface: Boolean) = if (surface) "imagewriter" else "direct-p010"
    private fun bitrate() = ApvVideoEncoder.Quality.HIGH.platformBitrate(w, h, fps)

    private fun encode(name: String, surface: Boolean, br: Int) {
        val t = EncodedVideoProfile.SLOG3.targetColors().copy(
            mime = MediaFormat.MIMETYPE_VIDEO_APV, width = w, height = h, fps = fps, bitrate = br,
            profile = MediaCodecInfo.CodecProfileLevel.APVProfile422_10,
            bitrateMode = MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR, iFrameIntervalS = 0f)
        val c = MediaCodec.createByCodecName(name)
        val realtime = EncodedVideoProbe.configureRecording(c, t,
            if (surface) MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
            else MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010)
        var writer: ImageWriter? = null
        val inSurface = if (surface) c.createInputSurface() else null
        if (inSurface != null) writer = ImageWriter.Builder(inSurface)
            .setImageFormat(ImageFormat.YCBCR_P010).setMaxImages(4).build()
        c.start()
        val info = MediaCodec.BufferInfo()
        var queued = 0
        var outFrames = 0
        var outBytes = 0L
        var csdPatched = -1
        var auPatched = 0
        var auSig = ""
        var sawEos = false
        val t0 = SystemClock.elapsedRealtime()
        val deadline = t0 + 60_000
        while (!sawEos && SystemClock.elapsedRealtime() < deadline) {
            if (queued < frames) {
                val pts = queued * 1_000_000L / fps
                if (writer != null) {
                    val img = writer.dequeueInputImage()
                    fill(img.planes[0].buffer, img.planes[0].rowStride, h, queued)
                    fill(img.planes[1].buffer, img.planes[1].rowStride, h / 2, queued + 7)
                    img.timestamp = pts * 1000
                    writer.queueInputImage(img)
                    queued++
                    if (queued == frames) c.signalEndOfInputStream()
                } else {
                    val idx = c.dequeueInputBuffer(2_000)
                    if (idx >= 0) {
                        val buf = c.getInputBuffer(idx)!!
                        val last = queued == frames - 1
                        val size = w * h * 3
                        buf.clear()
                        if (buf.capacity() >= size) {
                            fill(buf, w * 2, h, queued); buf.position(w * 2 * h)
                            fill(buf, w * 2, h / 2, queued + 7)
                        }
                        c.queueInputBuffer(idx, 0, minOf(size, buf.capacity()), pts,
                            if (last) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0)
                        queued++
                    }
                }
            }
            val o = c.dequeueOutputBuffer(info, 2_000)
            if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                c.outputFormat.getByteBuffer("csd-0")?.let { b ->
                    val bytes = ByteArray(b.remaining()).also { b.duplicate().get(it) }
                    Log.i(tag, "$name csd-0 ${bytes.size} B: ${bytes.take(24).joinToString(" ") { "%02x".format(it) }}")
                    csdPatched = ApvColourPatch.patchConfigRecord(bytes)
                }
            } else if (o >= 0) {
                if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) {
                    outFrames++; outBytes += info.size
                    if (outFrames <= 3) {
                        val b = c.getOutputBuffer(o)!!.duplicate()
                        b.position(info.offset).limit(info.offset + info.size)
                        val bytes = ByteArray(info.size).also { b.get(it) }
                        auSig = bytes.take(8).joinToString(" ") { "%02x".format(it) }
                        auPatched += ApvColourPatch.patchAccessUnit(bytes, bytes.size)
                    }
                }
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) sawEos = true
                c.releaseOutputBuffer(o, false)
            }
        }
        val ms = SystemClock.elapsedRealtime() - t0
        Log.i(tag, "RESULT $name ${mode(surface)} realtime=$realtime ${w}x$h@$fps br=${br / 1_000_000}Mbps " +
            "frames=$outFrames/$frames eos=$sawEos ${"%.1f".format(outFrames * 1000.0 / ms)} fps " +
            "avg=${if (outFrames > 0) outBytes / outFrames / 1024 else 0} KiB " +
            "-> ${"%.0f".format(outBytes * 8.0 * fps / maxOf(outFrames, 1) / 1e6)} Mbps " +
            "auHead=[$auSig] logPatch csd=$csdPatched au=$auPatched")
        runCatching { c.stop() }; c.release(); writer?.close(); inSurface?.release()
    }

    /** Moving gradient + noise in 10-bit MSB-aligned P010 words. */
    private fun fill(buf: java.nio.ByteBuffer, stride: Int, rows: Int, seed: Int) {
        val start = buf.position()
        val row = ByteArray(stride)
        var r = seed * 2654435761L.toInt()
        for (y in 0 until rows) {
            var x = 0
            while (x + 1 < stride) {
                r = r * 1103515245 + 12345
                val v = (((x / 2 + y + seed * 8) and 1023) + ((r ushr 24) and 31)) and 1023
                val word = v shl 6
                row[x] = word.toByte(); row[x + 1] = (word shr 8).toByte()
                x += 2
            }
            if (buf.remaining() < stride) break
            buf.put(row)
        }
        buf.position(start + minOf(stride * rows, buf.position() - start))
    }
}
