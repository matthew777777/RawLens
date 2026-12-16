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
 * Not thread-confined: encode() serializes natively.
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
        val h = handle
        check(h != 0L) { "APV encoder closed" }
        val n = nativeEncode(h, p010, yStrideB, uvStrideB, qp, out)
        if (n > 0) { out.position(0); out.limit(n) }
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

    override fun close() {
        val h = handle
        handle = 0L
        if (h != 0L) nativeDestroy(h)
    }

    /** User quality presets -> fixed QP (intra-only, no rate control yet). */
    enum class Quality(val label: String, val qp: Int) {
        STANDARD("Standard", 26),
        HIGH("High", 20),
        VERY_HIGH("Very high", 14);

        companion object {
            fun fromPreference(value: String?): Quality = entries.firstOrNull { it.name == value } ?: HIGH
        }
    }

    companion object {
        const val MIME = "video/apv"

        init { System.loadLibrary("rawLensApv") }

        /** Throws IllegalStateException when the device cannot run it (no Vulkan compute, bad size). */
        /**
         * [chroma422]: the staging is P210 (one interleaved UV row per luma
         * row, true 4:2:2 from the fused record shader); else P010 4:2:0 with
         * chroma rows repeated by the encoder.
         */
        fun open(context: Context, width: Int, height: Int, chroma422: Boolean = false): ApvVideoEncoder {
            require(width % 16 == 0 && width > 0 && height > 0) { "APV needs width % 16 == 0 (got ${width}x$height)" }
            val h = nativeCreate(context.assets, width, height, chroma422)
            check(h != 0L) { "APV encoder init failed" }
            return ApvVideoEncoder(h, width, height)
        }

        @JvmStatic private external fun nativeCreate(assets: android.content.res.AssetManager, width: Int, height: Int, chroma422: Boolean): Long
        @JvmStatic private external fun nativeEncode(h: Long, p010: HardwareBuffer, yStrideB: Int, uvStrideB: Int, qp: Int, out: ByteBuffer): Int
        @JvmStatic private external fun nativeTimes(h: Long): FloatArray
        @JvmStatic private external fun nativeDecoderConfig(width: Int, height: Int): ByteArray
        @JvmStatic private external fun nativeDestroy(h: Long)
    }
}

/** Encoded-video codec (Settings → Video). HEVC stays the default. */
enum class VideoCodec(val label: String) {
    HEVC("HEVC (hardware)"),
    /** Hardware H.264/AVC, always 8-bit (BT.709 SDR); widest compatibility. */
    H264("H.264 8-bit (hardware)"),
    APV("APV 4:2:2 10-bit"),
    /** Android 16+ platform APV encoder (software c2.android.apv.encoder on most phones). */
    APV_ANDROID("APV 10-bit (Android encoder)");

    val isApv get() = this == APV || this == APV_ANDROID

    companion object {
        fun fromPreference(value: String?): VideoCodec = entries.firstOrNull { it.name == value } ?: HEVC
    }
}
