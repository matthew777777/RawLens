// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.graphics.Rect
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Add-on for in-sensor crop lenses whose every frame is a 2x2 Quad mosaic (rawr sensorLayout
 * block 2: OPPO X9U 2x/6x/20x). Off ([activeOrder] = -1) for every other lens, so nothing changes
 * there. Viewfinder: a cheap 4x4 swap on its own unpacked copy. Photos and merges: the HGF-U learned
 * remosaic (rawr's when the GPU cannot run it) on a copy, through the photo-binning hook. Camera buffers are never written.
 */
internal object QuadCrop {
    private val library by lazy { System.loadLibrary("rawLensFullSizeRaw") }

    /** Camera2 CFA order of the open Quad crop lens; -1 = off. */
    @Volatile var activeOrder: Int = -1

    /** Settings -> Remosaic "Quad Bayer DNG": keep the sensor's 2x2 Quad samples (4x4-CFA DNG, Quad demosaic). */
    const val QUAD_DNG_KEY = "quad_bayer_dng"
    @Volatile var saveQuad: Boolean = false
    /** Static black / white of the open Quad crop lens, for the sub-pixel gain flattening; black < 0 = off. */
    @Volatile var black: Float = -1f
    @Volatile var white: Float = 0f

    /**
     * For a crop mode nobody has seen the pixels of: three clear readings in a row decide. The first frames of a
     * session may still come from the normal mode, so they do not count.
     */
    class Check {
        private var last = 0
        private var same = 0
        fun due(frame: Int): Boolean = frame >= 30 && frame % 10 == 0
        /** [block] = same-colour block of a frame, 0 = unclear. True: Quad, false: ordinary Bayer, null: not yet known. */
        fun add(block: Int): Boolean? {
            if (block != 1 && block != 2) return null
            same = if (block == last) same + 1 else 1
            last = block
            return if (same >= 3) block == 2 else null
        }
    }

    /** In place on an app-owned tight RAW16 buffer (the viewfinder's unpacked RAW10). */
    fun swapIfActive(buffer: ByteBuffer, width: Int, height: Int) {
        if (activeOrder < 0) return
        library
        nativeSwap(buffer, width, height)
    }

    /**
     * Remosaiced RAW16 copy of [view]; free with [PhotoBinning.free]. Null when the input is not RAW10/RAW16.
     * [keepOriginal] (LK-R block-CFA merge): the result also carries a tight RAW16 copy of the Quad samples
     * themselves in [RawImageView.original] (freed with it). [keepQuad] (single photos with Quad Bayer DNG on):
     * no remosaic, the Quad samples themselves as a quadBayer view. [levelBlack] / [levelWhite]: levels of [view]
     * for the learned remosaic (negative = unknown: rawr). [learnedOnly]: null instead of the rawr fallback.
     * [noiseScale]: noise removal of single photos ([HgfNoise]); merges average the noise themselves and keep 1.
     * [wantRgb]: also the network's RGB for one-step development ([RawImageView.networkRgb]; null when it did not run).
     */
    fun remosaic(view: RawImageView, order: Int, keepOriginal: Boolean = false, keepQuad: Boolean = false,
                 levelBlack: Float = black, levelWhite: Float = white, learnedOnly: Boolean = false,
                 wantRgb: Boolean = false, noiseScale: Float = 1f): RawImageView? {
        val src = view.buffer?.duplicate()?.also { it.rewind() } ?: return null
        val packed10 = when {
            view.format == ImageFormat.RAW10 -> true
            view.pixelStride == 2 -> false
            else -> return null
        }
        library
        val t0 = android.os.SystemClock.elapsedRealtime()
        if (keepQuad && !keepOriginal) {
            // Quad Bayer DNG: a tight, gain-flattened copy of the Quad samples, no remosaic.
            val quad = nativeRemosaic(src, view.rowStride, view.width, view.height, packed10, -1, black, white, -1f, 0f, false)
                ?.order(ByteOrder.LITTLE_ENDIAN) ?: return null
            android.util.Log.i("RawLensCamera", "quad crop kept as Quad ${view.width}x${view.height} in " +
                "${android.os.SystemClock.elapsedRealtime() - t0} ms")
            return view.copy(format = ImageFormat.RAW_SENSOR, buffer = quad, rowStride = view.width * 2,
                pixelStride = 2, cropRect = view.cropRect?.let(::Rect), quadBayer = true)
        }
        if (keepOriginal) {
            val original = nativeRemosaic(src, view.rowStride, view.width, view.height, packed10, -1, black, white, -1f, 0f, false)
                ?.order(ByteOrder.LITTLE_ENDIAN) ?: return null
            val out = try {
                // Already flattened in the original copy.
                nativeRemosaic(original.duplicate().also { it.rewind() }, view.width * 2, view.width, view.height, false, order, -1f, 0f,
                    levelBlack, levelWhite, learnedOnly)
            } catch (failure: Throwable) { null }
            if (out == null) { PhotoBinning.freeBuffer(original); return null }
            android.util.Log.i("RawLensCamera", "quad crop remosaic + original ${view.width}x${view.height} in " +
                "${android.os.SystemClock.elapsedRealtime() - t0} ms")
            return view.copy(format = ImageFormat.RAW_SENSOR, buffer = out.order(ByteOrder.LITTLE_ENDIAN),
                rowStride = view.width * 2, pixelStride = 2, cropRect = view.cropRect?.let(::Rect),
                original = original, cfaBlock = 2)
        }
        val rgb = if (wantRgb) arrayOfNulls<ByteBuffer>(1) else null
        val out = nativeRemosaic(src, view.rowStride, view.width, view.height, packed10, order, black, white,
            levelBlack, levelWhite, learnedOnly, rgb, noiseScale)
            ?.order(ByteOrder.LITTLE_ENDIAN) ?: return null
        android.util.Log.i("RawLensCamera", "quad crop remosaic ${view.width}x${view.height} in " +
            "${android.os.SystemClock.elapsedRealtime() - t0} ms")
        return view.copy(format = ImageFormat.RAW_SENSOR, buffer = out, rowStride = view.width * 2,
            pixelStride = 2, cropRect = view.cropRect?.let(::Rect), networkRgb = rgb?.get(0))
    }

    @JvmStatic private external fun nativeSwap(buffer: ByteBuffer, width: Int, height: Int)
    @JvmStatic private external fun nativeRemosaic(
        plane: ByteBuffer, rowStride: Int, width: Int, height: Int, packed10: Boolean, order: Int,
        black: Float, white: Float, netBlack: Float, netWhite: Float, learnedOnly: Boolean,
        rgb: Array<ByteBuffer?>? = null, noiseScale: Float = 1f
    ): ByteBuffer?
}
