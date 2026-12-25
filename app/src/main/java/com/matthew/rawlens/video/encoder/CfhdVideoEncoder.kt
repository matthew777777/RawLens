// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.hardware.HardwareBuffer
import android.media.MediaFormat
import java.nio.ByteBuffer

/**
 * CineForm (GoPro CFHD) YUV 4:2:2 10-bit encoder on our own Vulkan compute
 * shaders (tools/video/cfhd-vk). Input: the recorder's tight P210 staging (true
 * 4:2:2 from the fused record shader) or P010 (chroma rows repeated). Output:
 * one intra CFHD sample per frame for [MovTakeMuxer] (MP4 muxers do not carry
 * CineForm). Constant quality: no rate control, the file size follows the
 * picture. Not thread-confined: encode() serializes natively.
 */
class CfhdVideoEncoder private constructor(
    private var handle: Long,
    val width: Int,
    val height: Int,
) : AutoCloseable {

    /** One-frame output buffer: 3 B/pixel + 1 MiB (4K noise at Film Scan 3 is ~2.4 B/pixel); larger frames drop (rc -4). */
    private val outCapacity = width.toLong() * height * 3 + (1 shl 20)

    fun newOutputBuffer(): ByteBuffer = ByteBuffer.allocateDirect(outCapacity.toInt())

    /**
     * Encodes one staging frame into [out] (position 0); returns the sample size
     * or a negative code. [inputDone] is counted down as soon as [frame] may be
     * reused (GPU read done), before the encode finishes.
     */
    fun encode(frame: HardwareBuffer, yStrideB: Int, uvStrideB: Int, quality: Quality, out: ByteBuffer,
               inputDone: java.util.concurrent.CountDownLatch? = null): Int {
        val h = handle
        check(h != 0L) { "CineForm encoder closed" }
        val n = nativeEncode(h, frame, yStrideB, uvStrideB, quality.level, out, inputDone)
        if (n > 0) { out.position(0); out.limit(n) }
        return n
    }

    /**
     * [GPU ms, wall ms] running averages, then a window that resets per call:
     * frames, contended, slots, avg wait/upload/encode/gpu, max wait/upload/
     * encode/gpu (ms), then [13..19] avg GPU ms per stage (see [stageSummary]).
     */
    fun times(): FloatArray = if (handle != 0L) nativeTimes(handle) else floatArrayOf(0f, 0f)

    /** MOV track format; colour fields become the `colr` box (none = unspecified, the S-Log3 case). */
    fun mediaFormat(fps: Int, profile: EncodedVideoProfile): MediaFormat =
        MediaFormat.createVideoFormat(MIME, width, height).apply {
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            if (profile != EncodedVideoProfile.SLOG3) {
                val c = profile.targetColors()
                setInteger(MediaFormat.KEY_COLOR_STANDARD, c.colorStandard)
                setInteger(MediaFormat.KEY_COLOR_TRANSFER, c.colorTransfer)
            }
        }

    /** Zero-copy input (AHB imported into Vulkan) on by default; false = lock + CPU upload. */
    fun setZeroCopyInput(on: Boolean) { if (handle != 0L) nativeSetZeroCopyInput(handle, on) }

    override fun close() {
        val h = handle
        handle = 0L
        if (h != 0L) nativeDestroy(h)
    }

    /** CineForm SDK quality levels (the same quantizer tables as GoPro's encoder). */
    enum class Quality(val label: String, val level: Int) {
        LOW("Low", 1),
        MEDIUM("Medium", 2),
        HIGH("High", 3),
        FILM_SCAN_1("Film Scan 1", 4),
        FILM_SCAN_2("Film Scan 2", 5),
        FILM_SCAN_3("Film Scan 3", 6);

        companion object {
            fun fromPreference(value: String?): Quality = entries.firstOrNull { it.name == value } ?: FILM_SCAN_1
        }
    }

    companion object {
        const val MIME = MovTakeMuxer.MIME_CFHD

        /** "gpu wavelet 11.3 count 6.2 scan 0.1 zl 0.5 write 6.2" from [times]. */
        fun stageSummary(t: FloatArray): String {
            if (t.size < 20) return ""
            val wavelet = t[13] + t[14] + t[15]
            return "gpu wavelet %.1f count %.1f scan %.1f zl %.1f write %.1f".format(wavelet, t[16], t[17], t[18], t[19])
        }

        init { System.loadLibrary("rawLensCfhd") }

        /**
         * [chroma422]: P210 staging (one interleaved UV row per luma row), else
         * P010 4:2:0. Throws IllegalStateException when the device cannot run
         * it (no Vulkan compute, failed GPU self-test, bad size).
         */
        fun open(context: Context, width: Int, height: Int, chroma422: Boolean): CfhdVideoEncoder {
            require(width % 16 == 0 && height % 8 == 0 && width >= 48 && height >= 48) {
                "CineForm needs width % 16 == 0 and height % 8 == 0 (got ${width}x$height)"
            }
            val h = nativeCreate(context.assets, width, height, chroma422,
                VulkanPipelineCache.pathFor(context.cacheDir, VulkanPipelineCache.HOST_CFHD))
            check(h != 0L) { "CineForm encoder init failed" }
            return CfhdVideoEncoder(h, width, height)
        }

        @JvmStatic private external fun nativeCreate(assets: android.content.res.AssetManager, width: Int, height: Int, chroma422: Boolean, cachePath: String): Long
        @JvmStatic private external fun nativeEncode(h: Long, frame: HardwareBuffer, yStrideB: Int, uvStrideB: Int, quality: Int, out: ByteBuffer,
                                                     inputDone: java.util.concurrent.CountDownLatch?): Int
        @JvmStatic private external fun nativeTimes(h: Long): FloatArray
        @JvmStatic private external fun nativeDestroy(h: Long)
        @JvmStatic private external fun nativeSetZeroCopyInput(h: Long, on: Boolean)
    }
}
