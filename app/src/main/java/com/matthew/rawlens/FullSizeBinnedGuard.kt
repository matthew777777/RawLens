// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.ImageFormat
import android.graphics.Rect
import java.nio.ByteOrder

/**
 * Catches a full-size RAW16 buffer that the HAL filled from a binned sensor mode.
 *
 * OnePlus 13 (logcat 2026-12-09): with a 50 MP (8192x6144) reader and a sensor mode that is
 * really 4096x3072, the HAL writes the binned frame tightly (4096 px rows) into the big buffer:
 * the top quarter holds the whole picture (each 8192-px row = two binned rows, so it develops
 * as two squeezed, wrongly coloured copies) and the rest stays black. Developed as 50 MP that
 * is a black frame with a pink/purple strip.
 *
 * [check] samples the buffer; when the lower half is empty and the top quarter is not, it
 * returns the same bytes read as the binned frame (half width, half height, half the row
 * stride), flagged [RawImageView.binned] like a [PhotoBinning] copy. Null = buffer is fine.
 */
internal object FullSizeBinnedGuard {
    /** Codes below this are "empty" (10-bit black is ~64; the HAL leaves zeros). */
    private const val EMPTY_CODE = 8

    fun check(view: RawImageView): RawImageView? {
        if (view.format != ImageFormat.RAW_SENSOR || view.planeCount != 1 || view.pixelStride != 2) return null
        if (view.width.toLong() * view.height < 30_000_000L || view.width % 4 != 0 || view.height % 4 != 0) return null
        // Tight rows only: then the binned rows sit at exactly half the stride.
        if (view.rowStride != view.width * 2) return null
        val buffer = view.buffer ?: return null
        val pixels = buffer.duplicate().order(ByteOrder.nativeOrder())
        val origin = pixels.position()
        fun code(x: Int, y: Int) = pixels.getShort(origin + y * view.rowStride + x * 2).toInt() and 0xffff
        fun emptyShare(y0: Int, y1: Int): Double {
            var empty = 0; var total = 0
            val rows = 48
            for (r in 0 until rows) {
                val y = y0 + (y1 - y0 - 1) * r / (rows - 1)
                var x = 3
                while (x < view.width) {
                    if (code(x, y) < EMPTY_CODE) empty++
                    total++
                    x += 61
                }
            }
            return empty.toDouble() / total
        }
        val top = emptyShare(0, view.height / 4)
        if (top > 0.05) return null
        val bottom = emptyShare(view.height / 2, view.height)
        if (bottom < 0.99) return null
        val w = view.width / 2
        val h = view.height / 2
        return view.copy(width = w, height = h, cropRect = Rect(0, 0, w, h), rowStride = view.rowStride / 2,
            binned = true)
    }
}
