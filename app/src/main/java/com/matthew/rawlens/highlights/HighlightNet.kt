// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.util.Log
import java.nio.ByteBuffer
import java.nio.FloatBuffer

/**
 * Highlight recovery with a small network (cpp/highlight, tools/models/highlight), one for every kind of picture: merged RGB
 * (MFSRv2, LK-R) and Bayer frames. The network sees the whole photo in small and chooses which nearby colours to trust for the
 * clipped pixels; the detail comes from the channels that did not clip.
 */
object HighlightNet {
    private const val LOG_TAG = "RawLensCamera"
    private const val ASSET = "models/highlight/hlnet.bin"

    /** [white]: level that holds all but 0.01 % of the samples, at least 1. */
    data class Result(val changed: Boolean, val white: Float)

    @Volatile private var ready: Boolean? = null

    /** Loads the weights once. False: library or weights missing, the caller keeps its older method. */
    @Synchronized fun load(context: Context): Boolean = ready ?: runCatching {
        System.loadLibrary("rawLensHighlight")
        nativeLoad(context.applicationContext.assets.open(ASSET).use { it.readBytes() })
    }.onFailure { Log.w(LOG_TAG, "highlight network unavailable: ${it.message}") }.getOrDefault(false).also { ready = it }

    /** Interleaved camera RGB in place, before lens shading. [clip]: sensor clip in its units. Null: nothing was done. */
    fun rgb(rgb: ByteBuffer, width: Int, height: Int, wb: FloatArray, clip: Float): Result? =
        result("RGB ${width}x$height", nativeRgb(rgb, width, height, wb, clip))

    /** Bayer samples in place, before lens shading gains. Only sites of [mask] change; null: sites at [clip]. */
    fun bayer(values: FloatArray, width: Int, height: Int, cells: IntArray, wb: FloatArray, clip: Float, mask: CfaHighlightClipping?): Result? =
        result("Bayer ${width}x$height", nativeBayer(values, width, height, cells, wb, clip, mask?.let(::packed)))

    /** The network's answer per block of [block] sensor pixels; [rgba] is empty when nothing is clipped. */
    class Guide(val block: Int, val width: Int, val height: Int, val rgba: FloatArray)

    /** For the GPU develop: looks at the sensor codes, shaders/raw/highlight_net.glsl rebuilds the pixels. Null: use the older method. */
    fun look(raw: ByteBuffer, byteOffset: Long, rowStride: Int, width: Int, height: Int, black: FloatArray, white: Float, cells: IntArray,
             wb: FloatArray, clip: Float): Guide? {
        val t0 = android.os.SystemClock.elapsedRealtime()
        val v = nativeLook(raw, byteOffset, rowStride / 2, width, height, black, white, cells, wb, clip) ?: return null
        val g = Guide(v[0].toInt(), v[1].toInt(), v[2].toInt(), v.copyOfRange(3, v.size))
        Log.i(LOG_TAG, "highlight network RAW ${width}x$height: ${if (g.rgba.isEmpty()) "nothing clipped" else "guide ${g.width}x${g.height}"} " +
            "in ${android.os.SystemClock.elapsedRealtime() - t0} ms")
        return g
    }

    /** One bit per site without row padding, 64 per word. */
    internal fun packed(mask: CfaHighlightClipping): LongArray {
        val out = LongArray((mask.width.toLong() * mask.height + 63).toInt() / 64)
        for (y in 0 until mask.height) for (k in 0 until mask.wordsPerRow) {
            var word = mask.words[y * mask.wordsPerRow + k]
            while (word != 0) {
                val x = k * 32 + Integer.numberOfTrailingZeros(word)
                word = word and (word - 1)
                if (x >= mask.width) continue
                val i = y * mask.width + x
                out[i shr 6] = out[i shr 6] or (1L shl (i and 63))
            }
        }
        return out
    }

    /** [Result.white] of samples that lens shading has scaled since. */
    fun whiteOf(rgb: FloatBuffer, samples: Int): Float {
        val bins = java.util.concurrent.atomic.AtomicIntegerArray(BINS)
        ShardWorkers.forEachShard(samples / CHUNK + 1) { a, b ->
            val local = IntArray(BINS)
            for (i in a * CHUNK until minOf(b * CHUNK, samples)) {
                val v = rgb.get(i)
                if (v > 1f) local[minOf(((v - 1f) * BINS_PER_UNIT).toInt(), BINS - 1)]++
            }
            for (k in 0 until BINS) if (local[k] != 0) bins.addAndGet(k, local[k])
        }
        var left = maxOf(16, samples / 10_000)
        for (k in BINS - 1 downTo 0) {
            left -= bins.get(k)
            if (left <= 0) return 1f + (k + 1) / BINS_PER_UNIT
        }
        return 1f
    }
    private const val BINS_PER_UNIT = 256f
    private const val BINS = 16384          // up to 65 x the clip
    private const val CHUNK = 1 shl 16

    private fun result(what: String, v: FloatArray?): Result? {
        if (v == null) { Log.w(LOG_TAG, "highlight network: $what refused"); return null }
        Log.i(LOG_TAG, "highlight network $what: ${if (v[0] != 0f) "rebuilt, white %.2f".format(v[1]) else "nothing clipped"} " +
            "(look %.0f, network %.0f, rebuild %.0f ms)".format(v[2], v[3], v[4]))
        return Result(v[0] != 0f, v[1])
    }

    @JvmStatic private external fun nativeLoad(weights: ByteArray): Boolean
    @JvmStatic private external fun nativeLook(raw: ByteBuffer, byteOffset: Long, strideSamples: Int, width: Int, height: Int, black: FloatArray,
                                               white: Float, cells: IntArray, wb: FloatArray, clip: Float): FloatArray?
    /** changed, white, ms of the statistics, the network and the pixels. */
    @JvmStatic private external fun nativeRgb(rgb: ByteBuffer, width: Int, height: Int, wb: FloatArray, clip: Float): FloatArray?
    @JvmStatic private external fun nativeBayer(values: FloatArray, width: Int, height: Int, cells: IntArray, wb: FloatArray, clip: Float,
                                                mask: LongArray?): FloatArray?
}
