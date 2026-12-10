// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.ImageFormat
import android.graphics.Rect
import com.rawlens.srpipeline.SrpBridge
import java.nio.ByteOrder

/**
 * Catches a full-size RAW16 (RAW_SENSOR) buffer that the HAL filled with a *packed* MIPI frame.
 *
 * OnePlus 13 Quad Res (vendor mode 32777 + qcamera3 IdealRAW / XCFA / RawCb keys, logcat
 * 2026-12-09, ultrawide 8192x6144): the HAL wrote RAW10 (4 px in 5 bytes, 10240-byte rows) into
 * the 16384-byte-row RAW16 buffer. Read as 16-bit samples, only the top 5/8 of the rows hold data
 * (RAW10 / RAW16 = 1.25 / 2 bytes per pixel), each buffer row carries 1.6 real rows (sheared,
 * repeated bands) and the bottom 3/8 is black. The buffer still says RAW_SENSOR (Android refuses
 * an Image whose buffer format differs from the reader's), so only the bytes tell.
 *
 * [detect] finds where the data ends and matches it to RAW10 / RAW12 / RAW14 (5/8, 3/4, 7/8 of
 * the buffer); [unpack] copies the frame out as tight RAW16 native codes (the camera buffer is
 * never written: it can be mapped read-only). Null = the buffer is an ordinary RAW16 frame.
 */
internal object PackedInRaw16Guard {
    /** Codes below this are "empty" (10-bit black is ~64; the HAL leaves zeros past the data). */
    private const val EMPTY_CODE = 8

    data class Layout(val format: PackedRawFormat, val rowStride: Int)

    fun detect(view: RawImageView): Layout? {
        if (view.format != ImageFormat.RAW_SENSOR || view.planeCount != 1 || view.pixelStride != 2) return null
        if (view.width.toLong() * view.height < 30_000_000L || view.width % 4 != 0) return null
        if (view.rowStride != view.width * 2) return null
        val buffer = view.buffer ?: return null
        val pixels = buffer.duplicate().order(ByteOrder.nativeOrder())
        val origin = pixels.position()
        if (pixels.remaining().toLong() < view.rowStride.toLong() * view.height) return null
        fun emptyShare(y: Int): Double {
            var empty = 0; var total = 0
            var x = 3
            while (x < view.width) {
                if ((pixels.getShort(origin + y * view.rowStride + x * 2).toInt() and 0xffff) < EMPTY_CODE) empty++
                total++
                x += 61
            }
            return empty.toDouble() / total
        }
        fun region(y0: Int, y1: Int, rows: Int = 32): Double =
            (0 until rows).sumOf { emptyShare(y0 + (y1 - y0 - 1) * it / (rows - 1)) } / rows
        for (format in PackedRawFormat.values()) {
            val packed = format.packedRowBytes(view.width)
            // Last RAW16 row that the packed frame reaches.
            val end = ((packed.toLong() * view.height + view.rowStride - 1) / view.rowStride).toInt()
            if (end + 8 >= view.height || end < 16) continue
            if (region(0, end - 2) > 0.05) continue
            if (region(end + 2, view.height) < 0.99) continue
            return Layout(format, packed)
        }
        return null
    }

    /** Tight RAW16 copy (native codes) of the packed frame; free with [free]. */
    fun unpack(view: RawImageView, layout: Layout): RawImageView {
        val source = requireNotNull(view.buffer).duplicate()
        SrpBridge.loadLibrary()
        val out = SrpBridge.nativeAllocDirect(view.width.toLong() * view.height * 2)
            ?: throw OutOfMemoryError("PackedInRaw16Guard: no native buffer for ${view.width}x${view.height}")
        try {
            RawPackedUnpacker.unpackNativeCodes(source, view.width, view.height, layout.rowStride, layout.format, out)
        } catch (failure: Throwable) {
            SrpBridge.nativeFreeDirect(out)
            throw failure
        }
        out.clear()
        return RawImageView(view.width, view.height, ImageFormat.RAW_SENSOR, view.timestamp,
            Rect(0, 0, view.width, view.height), out, view.width * 2, 2, 1)
    }

    fun free(view: RawImageView) {
        view.buffer?.let(SrpBridge::nativeFreeDirect)
    }
}
