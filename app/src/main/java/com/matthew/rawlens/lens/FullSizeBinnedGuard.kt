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
 *
 * POCO F7 (2026-12-13 screenshot): MiCam at mode 0 wrote the binned frame into the top-left
 * *quadrant* instead — full-width rows, data in the left half for the top half of the rows,
 * literal zeros elsewhere. The tight-packed check samples across the full width and fails
 * open on that. [checkQuadrant] recognises the quadrant layout (three of four quadrants
 * unwritten) and returns the same shared buffer read as the binned frame at the full row
 * stride; every consumer reads through the stride-aware view readers.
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
        fun emptyShare(y0: Int, y1: Int, x0: Int = 0, x1: Int = view.width): Double {
            var empty = 0; var total = 0
            val rows = 48
            for (r in 0 until rows) {
                val y = y0 + (y1 - y0 - 1) * r / (rows - 1)
                var x = x0 + 3
                while (x < x1) {
                    if (code(x, y) < EMPTY_CODE) empty++
                    total++
                    x += 61
                }
            }
            return if (total == 0) 1.0 else empty.toDouble() / total
        }
        val top = emptyShare(0, view.height / 4)
        if (top <= 0.05) {
            // Tight-packed: the top quarter of the rows holds the whole binned frame.
            val bottom = emptyShare(view.height / 2, view.height)
            if (bottom >= 0.99) {
                val w = view.width / 2
                val h = view.height / 2
                return view.copy(networkRgb = null, width = w, height = h, cropRect = Rect(0, 0, w, h), rowStride = view.rowStride / 2,
                    binned = true)
            }
        }
        // Quadrant-packed (POCO F7): only the top-left quadrant is written. Genuine dark
        // areas still carry black-level codes (~64+), so literal zeros in the other three
        // quadrants cannot be a real full-size frame.
        val hw = view.width / 2
        val hh = view.height / 2
        if (emptyShare(0, hh, 0, hw) < 0.05 &&
            emptyShare(0, hh, hw, view.width) > 0.99 &&
            emptyShare(hh, view.height, 0, hw) > 0.99 &&
            emptyShare(hh, view.height, hw, view.width) > 0.99) {
            return view.copy(networkRgb = null, width = hw, height = hh, cropRect = Rect(0, 0, hw, hh),
                binned = true)
        }
        return null
    }
}
