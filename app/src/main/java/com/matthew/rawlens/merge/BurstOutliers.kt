// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Finds whole frames of a burst that show another scene (camera swung away, hand over the lens)
 * before the reference is chosen. The per-pixel rejection of the merges would throw such a frame out
 * anyway, but only after spending its time, and it must never become the reference.
 *
 * The idea of a whole-frame vote comes from RawLUX (`LucidSelection`, koboltzz/RawLUX R1.0); the
 * measure here is our own. Each frame becomes a coarse grid of mean green levels plus the noise of
 * those means, measured on the frame. Two frames agree when their grids, shifted by up to
 * [MAX_SHIFT] cells and matched in brightness, correlate after the noise is taken out. Where the
 * scene has no structure above the noise nothing can be told, and the frames count as agreeing.
 */
internal object BurstOutliers {
    const val COLUMNS = 24
    const val ROWS = 18
    /** A cell is over 100 px wide, far beyond the hand shake inside one burst. */
    private const val MAX_SHIFT = 2
    private const val ROWS_PER_CELL = 4

    /** [means] per cell (black-subtracted) and [noise] = variance of one such mean. */
    class Grid(val means: DoubleArray, val noise: Double)

    /** [readRow] fills native codes of one row; [green] and [black] indexed by ((y & 1) shl 1) or (x & 1). */
    fun grid(width: Int, height: Int, green: BooleanArray, black: FloatArray, readRow: (Int, ShortArray) -> Unit): Grid {
        val means = DoubleArray(COLUMNS * ROWS)
        val row = ShortArray(width)
        var noise = 0.0
        for (cy in 0 until ROWS) {
            val sum = DoubleArray(COLUMNS)
            val diff = DoubleArray(COLUMNS)
            val count = IntArray(COLUMNS)
            for (k in 0 until ROWS_PER_CELL) {
                val y = ((cy + (k + 0.5) / ROWS_PER_CELL) * height / ROWS).toInt().coerceIn(0, height - 1)
                readRow(y, row)
                val p = (y and 1) shl 1
                val x0 = if (green[p]) 0 else 1
                for (cx in 0 until COLUMNS) {
                    var x = (cx * width / COLUMNS and 1.inv()) + x0
                    val end = minOf((cx + 1) * width / COLUMNS, width) - 2
                    while (x < end) {
                        val a = (row[x].toInt() and 0xffff) - black[p or (x and 1)].toDouble()
                        val b = (row[x + 2].toInt() and 0xffff) - black[p or (x and 1)].toDouble()
                        sum[cx] += a + b
                        // Neighbour difference: noise plus fine texture, so it errs on the side of keeping frames.
                        diff[cx] += (a - b) * (a - b) / 2.0
                        count[cx] += 2
                        x += 4
                    }
                }
            }
            for (cx in 0 until COLUMNS) {
                val n = count[cx].coerceAtLeast(1)
                means[cy * COLUMNS + cx] = sum[cx] / n
                noise += diff[cx] / (n / 2.0).coerceAtLeast(1.0) / n
            }
        }
        return Grid(means, noise / means.size)
    }

    /** True unless the two frames clearly show different scenes. */
    fun agree(a: Grid, b: Grid): Boolean {
        var tellable = false
        for (dy in -MAX_SHIFT..MAX_SHIFT) for (dx in -MAX_SHIFT..MAX_SHIFT) {
            var n = 0; var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0
            for (y in maxOf(0, -dy) until minOf(ROWS, ROWS - dy)) for (x in maxOf(0, -dx) until minOf(COLUMNS, COLUMNS - dx)) {
                val u = a.means[y * COLUMNS + x]
                val v = b.means[(y + dy) * COLUMNS + x + dx]
                n++; sa += u; sb += v; saa += u * u; sbb += v * v; sab += u * v
            }
            val va = saa / n - (sa / n) * (sa / n)
            val vb = sbb / n - (sb / n) * (sb / n)
            // Structure of the scene itself; at or below the noise there is nothing to compare.
            val ta = va - a.noise
            val tb = vb - b.noise
            if (ta <= a.noise || tb <= b.noise) {
                // One flat and one structured frame (hand over the lens) still differ; two flat ones cannot be told.
                if (ta <= a.noise && tb <= b.noise) return true
                val flat = if (ta <= a.noise) a else b
                val (flatVar, otherVar) = if (flat === a) va to tb else vb to ta
                val (flatMean, otherMean) = if (flat === a) sa / n to sb / n else sb / n to sa / n
                // Relative contrast: near the noise limit the two may still be the same scene.
                val flatContrast = (flatVar + flat.noise) / (flatMean * flatMean)
                val otherContrast = otherVar / (otherMean * otherMean)
                if (!(otherContrast > 4.0 * flatContrast)) return true
                tellable = true
                continue
            }
            tellable = true
            val shared = sab / n - (sa / n) * (sb / n)
            // Same scene = the shared structure is most of what the frames hold: correlation above one half.
            if (shared > 0.0 && shared * shared > 0.25 * ta * tb) return true
        }
        return !tellable
    }

    /**
     * Indices to merge, in order. Frames that disagree with the majority's best-connected frame go;
     * without a clear majority, or with fewer than [minimum] left, every frame stays.
     */
    fun keep(grids: List<Grid>, minimum: Int): List<Int> {
        val all = grids.indices.toList()
        if (grids.size < 3) return all
        val agrees = Array(grids.size) { BooleanArray(grids.size) { true } }
        for (i in grids.indices) for (j in 0 until i) agree(grids[i], grids[j]).let { agrees[i][j] = it; agrees[j][i] = it }
        val centre = all.maxByOrNull { i -> agrees[i].count { it } } ?: return all
        val kept = all.filter { agrees[centre][it] }
        return if (kept.size * 2 > grids.size && kept.size >= minimum) kept else all
    }
}
