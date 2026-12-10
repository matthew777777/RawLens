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
 * there. Viewfinder: a cheap 4x4 swap on its own unpacked copy. Photos and merges: rawr's remosaic
 * on a copy, through the photo-binning hook. Camera buffers are never written.
 */
internal object QuadCrop {
    private val library by lazy { System.loadLibrary("rawLensFullSizeRaw") }

    /** Camera2 CFA order of the open Quad crop lens; -1 = off. */
    @Volatile var activeOrder: Int = -1

    /** In place on an app-owned tight RAW16 buffer (the viewfinder's unpacked RAW10). */
    fun swapIfActive(buffer: ByteBuffer, width: Int, height: Int) {
        if (activeOrder < 0) return
        library
        nativeSwap(buffer, width, height)
    }

    /**
     * Remosaiced RAW16 copy of [view]; free with [PhotoBinning.free]. Null when the input is not RAW10/RAW16.
     * [keepOriginal] (LK-R block-CFA merge): the result also carries a tight RAW16 copy of the Quad samples
     * themselves in [RawImageView.original] (freed with it).
     */
    fun remosaic(view: RawImageView, order: Int, keepOriginal: Boolean = false): RawImageView? {
        val src = view.buffer?.duplicate()?.also { it.rewind() } ?: return null
        val packed10 = when {
            view.format == ImageFormat.RAW10 -> true
            view.pixelStride == 2 -> false
            else -> return null
        }
        library
        val t0 = android.os.SystemClock.elapsedRealtime()
        if (keepOriginal) {
            val original = nativeRemosaic(src, view.rowStride, view.width, view.height, packed10, -1)
                ?.order(ByteOrder.LITTLE_ENDIAN) ?: return null
            val out = try {
                nativeRemosaic(original.duplicate().also { it.rewind() }, view.width * 2, view.width, view.height, false, order)
            } catch (failure: Throwable) { null }
            if (out == null) { PhotoBinning.freeBuffer(original); return null }
            android.util.Log.i("RawLensCamera", "quad crop remosaic + original ${view.width}x${view.height} in " +
                "${android.os.SystemClock.elapsedRealtime() - t0} ms")
            return view.copy(format = ImageFormat.RAW_SENSOR, buffer = out.order(ByteOrder.LITTLE_ENDIAN),
                rowStride = view.width * 2, pixelStride = 2, cropRect = view.cropRect?.let(::Rect),
                original = original, cfaBlock = 2)
        }
        val out = nativeRemosaic(src, view.rowStride, view.width, view.height, packed10, order)
            ?.order(ByteOrder.LITTLE_ENDIAN) ?: return null
        android.util.Log.i("RawLensCamera", "quad crop remosaic ${view.width}x${view.height} in " +
            "${android.os.SystemClock.elapsedRealtime() - t0} ms")
        return view.copy(format = ImageFormat.RAW_SENSOR, buffer = out, rowStride = view.width * 2,
            pixelStride = 2, cropRect = view.cropRect?.let(::Rect))
    }

    @JvmStatic private external fun nativeSwap(buffer: ByteBuffer, width: Int, height: Int)
    @JvmStatic private external fun nativeRemosaic(
        plane: ByteBuffer, rowStride: Int, width: Int, height: Int, packed10: Boolean, order: Int
    ): ByteBuffer?
}
