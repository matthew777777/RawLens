// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.HardwareBuffer
import android.media.ImageWriter
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import androidx.annotation.RequiresApi
import java.nio.ByteBuffer
import kotlin.math.roundToInt

/** Native packing of a Bayer frame into a 10-bit video picture (cpp/craw/raw_lite.h). */
internal object RawLitePack {
    external fun pack(
        src: ByteBuffer, srcStride: Int, left: Int, top: Int, width: Int, height: Int,
        black: Float, white: Float, curveTop: Float,
        luma: ByteBuffer, lumaStride: Int, chroma: ByteBuffer, chromaStride: Int
    ): Int

    /** Where this frame's curve should end (at most 1023); measures its noise when [noise] asks for it. */
    external fun curveTop(
        src: ByteBuffer, srcStride: Int, left: Int, top: Int, width: Int, height: Int, bitDepth: Int, noise: DoubleArray
    ): Float
}

/** The part of the sensor frame a RAW Lite take stores; all values even, so the Bayer pattern keeps its phase. */
internal data class RawLiteWindow(val left: Int, val top: Int, val width: Int, val height: Int) {
    companion object {
        /** Centre of a crop [cropTop], [cropHeight] of full-width rows, cut to what the encoder takes. */
        fun of(sensorWidth: Int, cropTop: Int, cropHeight: Int, maxWidth: Int, maxHeight: Int): RawLiteWindow {
            val w = minOf(sensorWidth, maxWidth) / 32 * 32
            val h = minOf(cropHeight, maxHeight) / 16 * 16
            require(w > 0 && h > 0) { "RAW Lite: no picture fits ${sensorWidth}x$cropHeight" }
            return RawLiteWindow((sensorWidth - w) / 4 * 2, cropTop + (cropHeight - h) / 4 * 2, w, h)
        }
    }
}

/**
 * Hands out numbers in capture order and lets their owners pass one at a time in that order.
 * Video frames build on each other, so they must enter the encoder as they were shot although
 * several workers prepare them.
 */
internal class RawLiteTurns {
    private val lock = Object()
    private var issued = 0L
    private var next = 0L
    private val done = HashSet<Long>()

    fun take(): Long = synchronized(lock) { issued++ }

    /** Waits until every earlier ticket is finished. */
    fun await(ticket: Long, timeoutMs: Long) = synchronized(lock) {
        val until = System.nanoTime() + timeoutMs * 1_000_000
        while (next < ticket) {
            val left = (until - System.nanoTime()) / 1_000_000
            check(left > 0) { "RAW Lite: frame ${ticket - next} places ahead is stuck" }
            lock.wait(left)
        }
    }

    /** Also for a frame that never got to the encoder. Safe to call twice. */
    fun finish(ticket: Long) = synchronized(lock) {
        if (ticket >= next && done.add(ticket)) {
            while (done.remove(next)) next++
            lock.notifyAll()
        }
    }
}

/** The curve end in use. It moves only for a clear change in noise, because each move costs a key frame. */
internal class RawLiteLevel {
    var top = 0
        private set

    /** Returns whether the level changed. More detail is followed sooner than more noise. */
    fun follow(wanted: Float): Boolean {
        val next = wanted.roundToInt().coerceIn(40, 1023)
        if (top != 0 && next < top * 1.1f && next > top * 0.87f && !(next == 1023 && top != 1023)) return false
        return (next != top).also { top = next }
    }
}

/**
 * RAW Lite (experimental): camera RAW compressed by the phone's video chip. Each Bayer frame is
 * rearranged into one 10-bit HEVC picture; the packets go into the CRAW container in place of a
 * CRAW frame, with the usual sound, motion and lens data. Lossy: the error stays below the sensor
 * noise. The noisier a frame, the coarser its curve, or the chip would spend most space on noise.
 *
 * Measured 2026-12-26 on MediaTek MT6878 (3840x2032, daylight): error below the sensor noise,
 * 22-33 ms from picture to packet, one packet per picture and no reordering.
 */
@RequiresApi(33)
internal class RawLiteEncoder(
    private val codecName: String, val window: RawLiteWindow, fps: Int,
    private val black: Float, private val white: Float, private val bitDepth: Int
) {
    /** Bytes written and the curve end the frame was packed with; a reader needs both. */
    class Result(val bytes: Int, val top: Int)

    private class Packet(val bytes: ByteArray, val key: Boolean)

    private val turns = RawLiteTurns()
    private val packets = HashMap<Long, Packet>()
    private val packetLock = Object()
    private var pictures = 0L
    private val level = RawLiteLevel()
    // Qualcomm caps the bitrate per second of video: told a third of the rate, it gives each frame three times the room.
    private val slow = if (codecName.contains("qti", ignoreCase = true)) 3 else 1
    private val periodNs = 1_000_000_000L * slow / fps
    @Volatile private var config = ByteArray(0)
    @Volatile private var failure: Throwable? = null
    @Volatile private var closing = false
    @Volatile var packMs = 0f
        private set

    private val codec: MediaCodec = MediaCodec.createByCodecName(codecName)
    private val surface: Surface
    private val writer: ImageWriter
    private val drain: Thread

    init {
        var s: Surface? = null
        var w: ImageWriter? = null
        try {
            codec.configure(MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_HEVC, window.width, window.height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.HEVCProfileMain10)
                setInteger(MediaFormat.KEY_BIT_RATE, BITRATE)
                setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR)
                setInteger(MediaFormat.KEY_FRAME_RATE, (fps.toFloat() / slow).roundToInt())
                setFloat(MediaFormat.KEY_I_FRAME_INTERVAL, slow.toFloat())
                // MediaTek drops fine grain at any bitrate without this; it works though it is not advertised.
                setInteger(MediaFormat.KEY_VIDEO_QP_MIN, 1)
                setInteger(MediaFormat.KEY_VIDEO_QP_MAX, QP_MAX)
                setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
                setInteger(MediaFormat.KEY_PRIORITY, 0)
                setInteger(MediaFormat.KEY_OPERATING_RATE, fps)
                // Full range and one fixed colour tag: the numbers are RAW, nothing may convert them.
                setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_FULL)
                setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT709)
                setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO)
            }, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            s = codec.createInputSurface()
            w = ImageWriter.Builder(s).setImageFormat(ImageFormat.YCBCR_P010).setMaxImages(PICTURES).setUsage(
                HardwareBuffer.USAGE_CPU_WRITE_OFTEN or HardwareBuffer.USAGE_CPU_READ_OFTEN or HardwareBuffer.USAGE_VIDEO_ENCODE).build()
            codec.start()
        } catch (e: Exception) {
            runCatching { w?.close() }
            runCatching { codec.release() }
            runCatching { s?.release() }
            throw IllegalStateException("RAW Lite: $codecName refused ${window.width}x${window.height}: ${e.message}", e)
        }
        surface = s
        writer = w
        drain = Thread(::drainLoop, "RawLiteDrain").apply { start() }
        Log.i(TAG, "RAW Lite $codecName ${window.width}x${window.height}+${window.left}+${window.top} at $fps fps, black $black white $white")
    }

    /** What a reader needs to turn the pictures back into RAW; stored in the container's metadata. */
    fun json(): String = "{\"version\":1,\"video\":\"hevc\",\"layout\":\"quadrants\",\"curve\":\"sqrt\"," +
        "\"floor\":-0.02,\"black\":$black,\"white\":$white,\"width\":${window.width},\"height\":${window.height}}"

    /** Call in capture order. Every ticket must end in [finish]. */
    fun ticket(): Long = turns.take()

    fun finish(ticket: Long) = turns.finish(ticket)

    /** Encodes one frame into [out]. [top] is the window's first row inside [src]. */
    fun encode(ticket: Long, src: ByteBuffer, srcStride: Int, top: Int, out: ByteBuffer, noise: CrawNoiseTracker.Frame?): Result {
        val number: Long
        val curveTop: Int
        val wanted = try {
            noise?.let { RawLitePack.curveTop(src, srcStride, window.left, top, window.width, window.height, bitDepth, it.native) } ?: 1023f
        } finally {
            noise?.finish()
        }
        turns.await(ticket, TURN_MS)
        try {
            failure?.let { throw IllegalStateException("RAW Lite encoder stopped: ${it.message}", it) }
            // Frames on different curves do not resemble each other, so a new curve starts a new key frame.
            if (level.follow(wanted) && pictures > 0) runCatching {
                codec.setParameters(android.os.Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) })
            }
            curveTop = level.top
            val image = writer.dequeueInputImage()
            try {
                val t = SystemClock.elapsedRealtimeNanos()
                val (y, uv) = image.planes.let { it[0] to it[1] }
                check(y.pixelStride == 2 && uv.pixelStride == 4) { "RAW Lite: encoder pictures are not P010" }
                val rc = RawLitePack.pack(src, srcStride, window.left, top, window.width, window.height,
                    black, white, curveTop.toFloat(), y.buffer, y.rowStride, uv.buffer, uv.rowStride)
                check(rc == 0) { "RAW Lite packing failed ($rc)" }
                val ms = (SystemClock.elapsedRealtimeNanos() - t) / 1e6f
                packMs = if (packMs == 0f) ms else packMs * 0.95f + ms * 0.05f
                number = pictures
                image.timestamp = number * periodNs
                writer.queueInputImage(image)
                pictures++
            } catch (e: Exception) {
                runCatching { image.close() }
                throw e
            }
        } finally {
            turns.finish(ticket)
        }
        val packet = synchronized(packetLock) {
            val until = SystemClock.elapsedRealtime() + PACKET_MS
            while (packets[number] == null && failure == null) {
                val left = until - SystemClock.elapsedRealtime()
                if (left <= 0) break
                packetLock.wait(left)
            }
            packets.remove(number)
        } ?: throw IllegalStateException("RAW Lite: no video for frame $number" + (failure?.let { ", ${it.message}" } ?: ""))
        // Decoders can start at any key frame.
        val head = if (packet.key) config else ByteArray(0)
        val size = head.size + packet.bytes.size
        check(size <= out.remaining()) { "RAW Lite frame of $size bytes does not fit" }
        out.put(head).put(packet.bytes)
        return Result(size, curveTop)
    }

    private fun drainLoop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY)
        val info = MediaCodec.BufferInfo()
        try {
            while (!closing) {
                val i = codec.dequeueOutputBuffer(info, 20_000)
                if (i < 0) continue
                val bytes = ByteArray(info.size)
                codec.getOutputBuffer(i)!!.apply { position(info.offset) }.get(bytes)
                val flags = info.flags
                val number = Math.round(info.presentationTimeUs * 1000.0 / periodNs)
                codec.releaseOutputBuffer(i, false)
                if (flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) config = bytes
                else if (bytes.isNotEmpty()) synchronized(packetLock) {
                    packets[number] = Packet(bytes, flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0)
                    packetLock.notifyAll()
                }
            }
        } catch (e: Exception) {
            if (!closing) {
                Log.w(TAG, "RAW Lite encoder stopped", e)
                synchronized(packetLock) { failure = e; packetLock.notifyAll() }
            }
        }
    }

    /** After the last worker has left [encode]. */
    fun close() {
        closing = true
        runCatching { drain.join(1_000) }
        Log.i(TAG, "RAW Lite closed: $pictures pictures, packing ${"%.1f".format(packMs)} ms")
        runCatching { writer.close() }
        runCatching { codec.release() }
        runCatching { surface.release() }
    }

    companion object {
        private const val TAG = "RawLite"
        private const val BITRATE = 400_000_000
        private const val QP_MAX = 6
        private const val PICTURES = 4
        private const val TURN_MS = 1_000L
        private const val PACKET_MS = 1_000L

        internal class Hardware(val name: String, val maxWidth: Int, val maxHeight: Int)

        /** The phone's own HEVC encoder that takes 10-bit pictures, or null. Slow the first time. */
        val hardware: Hardware? by lazy {
            if (Build.VERSION.SDK_INT < 33) null else try {
                MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.firstNotNullOfOrNull { info ->
                    if (!info.isEncoder || !info.isHardwareAccelerated || info.isAlias || info.name.endsWith(".secure") ||
                        info.supportedTypes.none { it.equals(MediaFormat.MIMETYPE_VIDEO_HEVC, true) }) return@firstNotNullOfOrNull null
                    val caps = info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_HEVC)
                    // Asked by colour format: some MediaTek encoders take 10 bit but list only the 8-bit profile.
                    if (MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010 !in caps.colorFormats) return@firstNotNullOfOrNull null
                    val video = caps.videoCapabilities ?: return@firstNotNullOfOrNull null
                    val width = minOf(video.supportedWidths.upper, 8192)
                    if (width < 1920) null else Hardware(info.name, width, video.getSupportedHeightsFor(width).upper)
                }
            } catch (e: Exception) {
                Log.w(TAG, "no RAW Lite encoder: ${e.message}")
                null
            }
        }
    }
}
