// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Strip merge geometry for HDR+ (rawr's StripMerge, adapted): a burst whose merge does not fit memory is merged in
 * overlapping horizontal row windows, each small enough to fit, and stitched with a crossfade in the middle of each
 * overlap. Every native buffer of the merge scales with the window's rows, so the window, not the frame, sets the
 * GPU peak. Windows start on [ROW_ALIGN] rows: even (CFA phase kept) and whole 32 px strength-map cells.
 */
internal object HdrPlusStrips {
    /** Window start alignment: 2x the strength-map block, so map rows slice exactly. */
    const val ROW_ALIGN = 64
    /** Minimum rows shared by neighbours: alignment and tile edges settle well inside it. */
    const val MIN_OVERLAP = 384
    /** Crossfade band, centred in each overlap (>= 128 rows from either window's edge). */
    const val BLEND_ROWS = 128
    /** Smallest window: below it the re-merged overlap costs more than the memory it saves. */
    const val MIN_ROWS = 1024

    /** Window [y0, y0 + rows); it writes [writeBegin, writeEnd), crossfading [writeBegin, blendEnd) with the previous. */
    data class Window(val y0: Int, val rows: Int, val writeBegin: Int, val blendEnd: Int, val writeEnd: Int)

    /** Windows of at most [maxRows] covering [height]; one window when it fits. */
    fun windows(height: Int, maxRows: Int): List<Window> {
        require(height > 0 && height % 2 == 0) { "strip height must be even and positive" }
        // Fit test before the ROW_ALIGN rounding: a height that is not a multiple of it must not split.
        if (maxRows >= height) return listOf(Window(0, height, 0, 0, height))
        var rows = maxRows / ROW_ALIGN * ROW_ALIGN
        if (rows <= MIN_OVERLAP + ROW_ALIGN) return listOf(Window(0, height, 0, 0, height))
        // Rounding each start down to ROW_ALIGN can widen a gap by up to ROW_ALIGN - 2 rows: plan with that slack.
        val overlap = MIN_OVERLAP + ROW_ALIGN
        val count = (height - overlap + (rows - overlap) - 1) / (rows - overlap)
        if (count <= 1) return listOf(Window(0, height, 0, 0, height))
        // Balanced: the shortest windows that still cover the frame with the overlap.
        val needed = (height + (count - 1) * overlap + count - 1) / count
        rows = minOf(rows, (needed + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN)
        val starts = IntArray(count) { k ->
            (k.toLong() * (height - rows) / (count - 1)).toInt() / ROW_ALIGN * ROW_ALIGN
        }
        val heights = IntArray(count) { k -> if (k == count - 1) height - starts[k] else rows }
        val begin = IntArray(count)
        val blendEnd = IntArray(count)
        for (k in 1 until count) {
            val overlapBegin = starts[k]
            val overlapEnd = starts[k - 1] + heights[k - 1]
            check(overlapEnd - overlapBegin >= MIN_OVERLAP) { "strip overlap ${overlapEnd - overlapBegin} < $MIN_OVERLAP" }
            val band = minOf(BLEND_ROWS, (overlapEnd - overlapBegin) / 2) and 1.inv()
            val mid = ((overlapBegin + overlapEnd) / 2) and 1.inv()
            begin[k] = mid - band / 2
            blendEnd[k] = begin[k] + band
        }
        return List(count) { k ->
            Window(starts[k], heights[k], begin[k], blendEnd[k], if (k + 1 < count) blendEnd[k + 1] else height)
        }
    }

    /**
     * Tallest window rows (a multiple of [ROW_ALIGN], at least [MIN_ROWS] or the frame) whose [needBytes] fits
     * [budgetBytes]; [height] when the whole frame fits, null when not even [MIN_ROWS] does.
     */
    fun fitRows(height: Int, budgetBytes: Double, needBytes: (rows: Int) -> Double): Int? {
        if (needBytes(height) <= budgetBytes) return height
        val lo = minOf(MIN_ROWS, height)
        if (lo >= height || needBytes(lo) > budgetBytes) return null
        var good = lo / ROW_ALIGN * ROW_ALIGN
        var bad = height
        while (bad - good > ROW_ALIGN) {
            val mid = (good + (bad - good) / 2) / ROW_ALIGN * ROW_ALIGN
            if (mid <= good) break
            if (needBytes(mid) <= budgetBytes) good = mid else bad = mid
        }
        return good
    }

    /** Rows [w.y0, w.y0 + w.rows) of [cellsPerFrame]-sized per-frame maps (mw columns, 32 px cells): the window's maps. */
    fun sliceMaps(maps: FloatArray, frames: Int, mw: Int, mh: Int, w: Window, block: Int): FloatArray {
        require(w.y0 % block == 0) { "strip start ${w.y0} not on a $block px map cell" }
        val cy0 = w.y0 / block
        val rowsCells = (w.rows + block - 1) / block
        require(cy0 + rowsCells <= mh) { "strip maps exceed the frame grid" }
        val out = FloatArray(frames * rowsCells * mw)
        for (f in 0 until frames) {
            System.arraycopy(maps, f * mh * mw + cy0 * mw, out, f * rowsCells * mw, rowsCells * mw)
        }
        return out
    }

    /** Writes window [w]'s merged rows ([strip], w.rows x [width]) into [full], crossfading its blend band. */
    fun write(full: FloatArray, width: Int, w: Window, strip: FloatArray) {
        for (y in w.writeBegin until w.writeEnd) {
            val src = (y - w.y0) * width
            val dst = y * width
            if (y >= w.blendEnd) {
                System.arraycopy(strip, src, full, dst, width)
                continue
            }
            val t = ((y - w.writeBegin) + 0.5f) / (w.blendEnd - w.writeBegin)
            for (x in 0 until width) full[dst + x] += (strip[src + x] - full[dst + x]) * t
        }
    }
}
