// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.ImageFormat
import android.graphics.Rect
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 2x photo binning for every still path (single RAW, ZSL, HDR+, MFSR, LK-R,
 * vendor full-size 200 MP): the RAW video binning kernel (edge-weighted RGB
 * bin at block centres, remosaiced to half-resolution Bayer, same CFA phase).
 * Output stays Bayer, so DNG, merges and develop run unchanged on a quarter of
 * the pixels with ~2x lower noise per pixel and none of a plain bin's fringes.
 */
internal object PhotoBinning {
    private const val LOG_TAG = "RawLensBinning"
    const val PREFERENCE_KEY = "photo_binning"
    const val DEFAULT = false

    private val library by lazy { System.loadLibrary("rawLensCraw") }

    /** Binnable: one RAW16 plane, Bayer CFA (Camera2 0..3), big enough. */
    fun supports(view: RawImageView, cfa: Int?): Boolean =
        !view.binned && cfa != null && cfa in 0..3 && view.planeCount == 1 && view.buffer != null &&
            view.pixelStride == 2 && view.rowStride % 2 == 0 && view.width >= 16 && view.height >= 16 &&
            (view.format == ImageFormat.RAW_SENSOR || view.format == ImageFormat.RAW_PRIVATE || view.format == 0x20)

    /** Binned copy of [view] (free with [free]), or null to keep the original. */
    fun bin(view: RawImageView, cfa: Int?, whiteLevel: Int?): RawImageView? {
        if (!supports(view, cfa)) return null
        library
        val white = (whiteLevel ?: 1023).coerceAtLeast(255)
        val bits = (32 - Integer.numberOfLeadingZeros(white)).coerceIn(8, 16)
        val src = view.buffer!!.duplicate().also { it.rewind() }
        val t0 = android.os.SystemClock.elapsedRealtime()
        val out = try {
            nativeBinBayer(src, view.width, view.height, view.rowStride, cfa!!, bits)
        } catch (e: Throwable) {
            Log.w(LOG_TAG, "bin failed", e); null
        } ?: return null
        val w = (view.width and 3.inv()) / 2
        val h = (view.height and 3.inv()) / 2
        Log.i(LOG_TAG, "${view.width}x${view.height} -> ${w}x$h cfa=$cfa bits=$bits " +
            "${android.os.SystemClock.elapsedRealtime() - t0}ms")
        return RawImageView(w, h, view.format, view.timestamp, Rect(0, 0, w, h),
            out.order(ByteOrder.LITTLE_ENDIAN), w * 2, 2, 1, binned = true)
    }

    fun free(view: RawImageView) {
        library
        view.buffer?.let(::nativeFree)
        view.original?.let(::nativeFree)
        view.networkRgb?.let(::nativeFree)
    }

    /** One malloc'd direct buffer of this library family (free()). */
    fun freeBuffer(buffer: ByteBuffer) { library; nativeFree(buffer) }

    @JvmStatic private external fun nativeBinBayer(src: ByteBuffer, w: Int, h: Int, stride: Int, cfa: Int, bitDepth: Int): ByteBuffer?
    @JvmStatic private external fun nativeFree(buffer: ByteBuffer)
}
