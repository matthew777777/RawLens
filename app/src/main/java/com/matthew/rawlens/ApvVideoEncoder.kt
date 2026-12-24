// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.hardware.HardwareBuffer
import android.media.MediaFormat
import java.nio.ByteBuffer

/**
 * APV 422-10 encoder (RFC 9924) on our own Vulkan compute shaders
 * (tools/video/apv-vk). Input: the recorder's tight P010 staging (4:2:0 chroma is
 * row-repeated to 4:2:2). Output: one MP4 sample per frame (au_size + access
 * unit, intra-only, every sample a sync sample) for Media3's `video/apv` track.
 * Not thread-confined: two frames can be in flight, a third submit waits.
 */
class ApvVideoEncoder private constructor(
    private var handle: Long,
    val width: Int,
    val height: Int,
) : AutoCloseable {

    /**
     * One-frame output buffer: raw P010 size + 1 MiB. Far above any sane APV
     * frame (4K QP 14 natural content is ~4 MB); larger frames fail (rc -4) and drop.
     */
    private val outCapacity = width.toLong() * height * 3 + (1 shl 20)

    fun newOutputBuffer(): ByteBuffer = ByteBuffer.allocateDirect(outCapacity.toInt())

    /** Encodes one P010 frame into [out] (position 0); returns the sample size or a negative code. */
    fun encode(p010: HardwareBuffer, yStrideB: Int, uvStrideB: Int, qp: Int, out: ByteBuffer): Int {
        val slot = submit(p010, yStrideB, uvStrideB, qp)
        return if (slot < 0) slot else finish(slot, out)
    }

    /**
     * First half of [encode]: hands the frame to the GPU, returns at once with
     * the slot for [finish] (called exactly once), or a negative code. With
     * [waitFd] (sync fence of the GPU work that fills [p010], stays the
     * caller's) the encode starts on the GPU right after that work;
     * [NEEDS_COMPLETE_INPUT] = not possible here, wait for the fence and submit
     * without it. [p010] must stay untouched until [finish] returns.
     */
    fun submit(p010: HardwareBuffer, yStrideB: Int, uvStrideB: Int, qp: Int, waitFd: Int = -1): Int {
        val h = handle
        check(h != 0L) { "APV encoder closed" }
        return nativeSubmit(h, p010, yStrideB, uvStrideB, qp, waitFd)
    }

    /** Waits for a submitted frame; sample size or a negative code. Null [out]: give the frame up. */
    fun finish(slot: Int, out: ByteBuffer?): Int {
        val n = nativeFinish(handle, slot, out)
        if (n > 0 && out != null) { out.position(0); out.limit(n) }
        return n
    }

    /**
     * [GPU ms, encode wall ms] running averages, then a stats window that
     * resets per call: frames, contended, slots, avg wait/upload/encode/out/gpu,
     * max wait/upload/encode/out/gpu (ms).
     */
    fun times(): FloatArray = if (handle != 0L) nativeTimes(handle) else floatArrayOf(0f, 0f)

    /** MP4 track format: Media3 writes `apv1` + `apvC` (FullBox header + csd-0). */
    fun mediaFormat(fps: Int): MediaFormat =
        MediaFormat.createVideoFormat(MIME, width, height).apply {
            setByteBuffer("csd-0", ByteBuffer.wrap(nativeDecoderConfig(width, height)))
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
        }

    /** Zero-copy input (AHB imported into Vulkan) on by default; false = lock + CPU upload. */
    fun setZeroCopyInput(on: Boolean) { if (handle != 0L) nativeSetZeroCopyInput(handle, on) }

    override fun close() {
        val h = handle
        handle = 0L
        if (h != 0L) nativeDestroy(h)
    }

    /**
     * User quality presets. Our Vulkan encoder: [qp] is the best quality used
     * and [bpp] (bits per pixel per frame) caps each frame ([ApvRateControl]
     * raises QP on content that would exceed it, e.g. heavy noise). Hardware /
     * platform APV: [bpp] is the bitrate, as rawr's 17U fork: 3.7 ~ the stock
     * camera's APV rate (4K30 ~0.92 Gb/s, 4K60 ~1.84 Gb/s), capped 2.1 Gb/s.
     */
    enum class Quality(val label: String, val qp: Int, val bpp: Double) {
        STANDARD("Standard", 26, 2.0),
        HIGH("High", 20, 3.7),
        VERY_HIGH("Very high", 14, 5.0);

        /** Platform-encoder bitrate for [w]x[h]@[fps], 10 Mb/s .. 2.1 Gb/s. */
        fun platformBitrate(w: Int, h: Int, fps: Int): Int =
            (bpp * w * h * fps).toLong().coerceIn(10_000_000L, 2_100_000_000L).toInt()

        companion object {
            fun fromPreference(value: String?): Quality = entries.firstOrNull { it.name == value } ?: HIGH
        }
    }

    companion object {
        const val MIME = "video/apv"
        const val NEEDS_COMPLETE_INPUT = -5

        /** A/B switches for the device tests; the defaults are what the app uses. */
        @Volatile internal var gpuFenceWait = true
        /** Off: on a Mali-G615 a 4K take then froze the UI for 0.4-3.2 s; the recorder's low priority gains as much. */
        @Volatile internal var highPriority = false
        @Volatile internal var pipelineCache = true

        init { System.loadLibrary("rawLensApv") }

        /** Throws IllegalStateException when the device cannot run it (no Vulkan compute, bad size). */
        /**
         * [chroma422]: the staging is P210 (one interleaved UV row per luma
         * row, true 4:2:2 from the fused record shader); else P010 4:2:0 with
         * chroma rows repeated by the encoder.
         */
        fun open(context: Context, width: Int, height: Int, chroma422: Boolean = false): ApvVideoEncoder {
            require(width % 16 == 0 && width > 0 && height > 0) { "APV needs width % 16 == 0 (got ${width}x$height)" }
            val h = nativeCreate(context.assets, width, height, chroma422,
                if (pipelineCache) VulkanPipelineCache.pathFor(context.cacheDir, VulkanPipelineCache.HOST_APV) else null,
                highPriority)
            check(h != 0L) { "APV encoder init failed" }
            return ApvVideoEncoder(h, width, height)
        }

        @JvmStatic private external fun nativeCreate(assets: android.content.res.AssetManager, width: Int, height: Int, chroma422: Boolean, cachePath: String?, highPriority: Boolean): Long
        @JvmStatic private external fun nativeSubmit(h: Long, p010: HardwareBuffer, yStrideB: Int, uvStrideB: Int, qp: Int, waitFd: Int): Int
        @JvmStatic private external fun nativeFinish(h: Long, slot: Int, out: ByteBuffer?): Int
        @JvmStatic private external fun nativeTimes(h: Long): FloatArray
        @JvmStatic private external fun nativeDecoderConfig(width: Int, height: Int): ByteArray
        @JvmStatic private external fun nativeDestroy(h: Long)
        @JvmStatic private external fun nativeSetZeroCopyInput(h: Long, on: Boolean)
    }
}

/** Encoded-video codec (Settings → Video). HEVC stays the default. */
enum class VideoCodec(private val baseLabel: String) {
    HEVC("HEVC (hardware)"),
    /** Hardware H.264/AVC, always 8-bit (BT.709 SDR); widest compatibility. */
    H264("H.264 8-bit (hardware)"),
    APV("APV 4:2:2 10-bit"),
    /** Android 16+ hardware APV encoder (c2.qti.apv or other HW); offered only where one exists. */
    APV_ANDROID("APV 10-bit (hardware)"),
    /** GoPro CineForm 4:2:2 10-bit on our Vulkan encoder, QuickTime .mov. */
    CINEFORM("CineForm 4:2:2 10-bit (.mov)");

    val label: String get() = baseLabel

    val isApv get() = this == APV || this == APV_ANDROID

    /** Our own Vulkan encoder: constant quality, no MediaCodec bitrate. */
    val isOwnGpu get() = this == APV || this == CINEFORM

    /** Take file: QuickTime for CineForm (MP4 cannot carry it), else MP4. */
    val fileExtension get() = if (this == CINEFORM) "mov" else "mp4"
    val fileMime get() = if (this == CINEFORM) "video/quicktime" else "video/mp4"

    companion object {
        /** Saved hardware APV on a phone without one (e.g. old backup) falls back to our Vulkan APV. */
        fun fromPreference(value: String?): VideoCodec =
            (entries.firstOrNull { it.name == value } ?: HEVC).let {
                if (it == APV_ANDROID && ApvEncoderPool.encoders().isEmpty()) APV else it
            }

        /** Codecs offered: hardware Android APV only where the phone has one. */
        fun offered(): List<VideoCodec> =
            entries.filter { it != APV_ANDROID || ApvEncoderPool.encoders().isNotEmpty() }
    }
}
