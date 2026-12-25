// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Holds the photo viewfinder still on long lenses: follows the scene from frame to frame in twelve small patches and
 * moves the shown part along, within a margin of 5 %. Photos do not change. After RawLUX R2.0's LuxSteadyPreview.
 *
 * It reads about 100 000 single sensor values per frame in place and copies nothing. Camera thread only.
 */
internal class SteadyView {
    /** Brightness (0..1, black removed) of the green pixels around an even sensor position. */
    fun interface Greens { fun at(x: Int, y: Int): Float }

    /** Shift of the shown part, in fractions of the area given to [next]. */
    var dx = 0f
        private set
    var dy = 0f
        private set

    private var coarse = FloatArray(TILES * AREA * 2)
    private var coarseBefore = FloatArray(coarse.size)
    private var fine = FloatArray(coarse.size)
    private var fineBefore = FloatArray(coarse.size)
    private val light = FloatArray(AREA)
    private val scores = FloatArray(SPAN * SPAN)
    private val xs = FloatArray(TILES)
    private val ys = FloatArray(TILES)
    private val sorted = FloatArray(TILES)
    private var lastMs = -1L
    private var lastKey: Any? = null
    private var stepX = 0f
    private var stepY = 0f

    fun reset() { lastMs = -1L; lastKey = null; dx = 0f; dy = 0f }

    /**
     * The next frame. [left], [top], [width], [height]: the area on the sensor that fills the screen. [key] changes
     * whenever two frames cannot be compared (lens, zoom, size).
     */
    fun next(left: Int, top: Int, width: Int, height: Int, nowMs: Long, key: Any, greens: Greens) {
        if (width < MIN_SIDE || height < MIN_SIDE) return reset()
        val dt = nowMs - lastMs
        val follows = lastMs >= 0 && key == lastKey && dt in 1..MAX_GAP_MS
        lastMs = nowMs
        lastKey = key
        val pitch = max(2, (width / GRID / 2f).roundToInt() * 2)
        val finePitch = max(2, pitch / 6 * 2)
        coarse = coarseBefore.also { coarseBefore = coarse }
        fine = fineBefore.also { fineBefore = fine }
        sample(left, top, width, height, pitch, greens, coarse)
        if (finePitch < pitch) sample(left, top, width, height, finePitch, greens, fine)
        if (!follows) { dx = 0f; dy = 0f; return }

        // The wide grid finds large steps, the narrow one measures small ones to a fraction of a screen pixel.
        var known = agree(coarseBefore, coarse, pitch)
        var mx = stepX
        var my = stepY
        if (finePitch < pitch && (!known || max(abs(mx), abs(my)) <= RANGE * finePitch * 0.9f) &&
            agree(fineBefore, fine, finePitch) && (!known || max(abs(stepX - mx), abs(stepY - my)) <= 0.8f * pitch)) {
            known = true
            mx = stepX
            my = stepY
        }
        val sx = if (known) mx / width else 0f
        val sy = if (known) my / height else 0f
        val travel = max(abs(sx), abs(sy))
        // A pan must lead the picture, not drag it behind; a scene that cannot be followed lets go just as fast.
        val pan = if (known) ((travel - 0.006f) / 0.008f).coerceIn(0f, 1f) else 1f
        val tremor = if (known) ((0.003f - travel) / 0.0015f).coerceIn(0f, 1f) else 0f
        val keep = exp(-dt / (280f + 720f * tremor - 208f * pan))
        val bound = 0.5f - 0.5f / ZOOM
        dx = ((dx + sx * (1f - pan)) * keep).coerceIn(-bound, bound)
        dy = ((dy + sy * (1f - pan)) * keep).coerceIn(-bound, bound)
    }

    /** Brightness slopes of every patch, on a logarithmic scale so that an exposure change does not count. */
    private fun sample(left: Int, top: Int, width: Int, height: Int, pitch: Int, greens: Greens, out: FloatArray) {
        val half = max(2, pitch / 4 * 2)   // four pixels per sample, or noise would look like movement
        for (tile in 0 until TILES) {
            val x0 = (left + (tile % COLUMNS * 2 + 1) * width / (2 * COLUMNS) - SIDE / 2 * pitch) and 1.inv()
            val y0 = (top + (tile / COLUMNS * 2 + 1) * height / (2 * ROWS) - SIDE / 2 * pitch) and 1.inv()
            for (y in 0 until SIDE) for (x in 0 until SIDE) {
                // A float's bits are a good logarithm: 1 per doubling once divided by 2^23.
                val sx = x0 + x * pitch
                val sy = y0 + y * pitch
                val mean = 0.25f * (greens.at(sx, sy) + greens.at(sx + half, sy) + greens.at(sx, sy + half) + greens.at(sx + half, sy + half))
                light[y * SIDE + x] = mean.coerceIn(FLOOR, 1f).toRawBits() * LOG_STEP
            }
            val base = tile * AREA * 2
            for (y in 1 until SIDE - 1) for (x in 1 until SIDE - 1) {
                val i = y * SIDE + x
                val a = light[i + SIDE + 1] - light[i - SIDE - 1]
                val b = light[i - SIDE + 1] - light[i + SIDE - 1]
                out[base + 2 * i] = a + b + 2f * (light[i + 1] - light[i - 1])
                out[base + 2 * i + 1] = a - b + 2f * (light[i + SIDE] - light[i - SIDE])
            }
        }
    }

    /** Most patches must have moved the same way; then [stepX], [stepY] hold that move in sensor pixels. */
    private fun agree(before: FloatArray, now: FloatArray, pitch: Int): Boolean {
        var n = 0
        for (tile in 0 until TILES) if (match(tile, before, now, n)) n++
        stepX = 0f
        stepY = 0f
        if (n < 4) return false
        val cx = median(xs, n)
        val cy = median(ys, n)
        var sx = 0f
        var sy = 0f
        var xx = 0f
        var yy = 0f
        var votes = 0
        for (i in 0 until n) if (abs(xs[i] - cx) < 0.75f && abs(ys[i] - cy) < 0.75f) {
            sx += xs[i]
            sy += ys[i]
            xx += xs[i] * xs[i]
            yy += ys[i] * ys[i]
            votes++
        }
        if (votes < 4 || votes * 2 <= n) return false
        stepX = certain(sx, xx, votes) * pitch
        stepY = certain(sy, yy, votes) * pitch
        return true
    }

    /** The patches' mean, or 0 when it is within what their disagreement (noise) explains: a still scene stays still. */
    private fun certain(sum: Float, squares: Float, n: Int): Float {
        val mean = sum / n
        val error = sqrt(((squares - sum * mean) / (n - 1) / n).coerceAtLeast(0f))
        // The 99 % limit of Student's t: four patches that agree by chance prove less than twelve.
        val d = n - 1f
        val limit = 2.58f * (1f + 1.9f / d + 5.6f / (d * d))
        return if (abs(mean) < max(0.07f, limit * error)) 0f else mean
    }

    /** Where the middle of the patch went. False for flat, repeating or changed patches. */
    private fun match(tile: Int, before: FloatArray, now: FloatArray, slot: Int): Boolean {
        val start = tile * AREA * 2 + 2 * (SIDE + 1) * (RANGE + 1)
        var energy = 0f
        for (v in 0..10 step 2) for (u in 0..10 step 2) {
            val i = start + 2 * (v * SIDE + u)
            energy += before[i] * before[i] + before[i + 1] * before[i + 1]
        }
        if (energy < MIN_ENERGY) return false
        var best = -1
        var peak = 0.5f
        for (y in 0 until SPAN) for (x in 0 until SPAN) {
            val shift = 2 * ((y - RANGE) * SIDE + x - RANGE)
            var dot = 0f
            var other = 0f
            for (v in 0..10 step 2) for (u in 0..10 step 2) {
                val i = start + 2 * (v * SIDE + u)
                val a = now[i + shift]
                val b = now[i + shift + 1]
                dot += a * before[i] + b * before[i + 1]
                other += a * a + b * b
            }
            val score = if (dot > 0f && other > 0f) dot * dot / (energy * other) else 0f
            scores[y * SPAN + x] = score
            if (score > peak) { peak = score; best = y * SPAN + x }
        }
        if (best < 0) return false
        val bx = best % SPAN
        val by = best / SPAN
        if (bx == 0 || by == 0 || bx == SPAN - 1 || by == SPAN - 1) return false
        for (i in scores.indices)
            if ((abs(i % SPAN - bx) > 1 || abs(i / SPAN - by) > 1) && scores[i] > peak * 0.91f) return false
        xs[slot] = bx - RANGE + between(best, 1)
        ys[slot] = by - RANGE + between(best, SPAN)
        return true
    }

    /** Top of the parabola through the best score and its two neighbours. */
    private fun between(best: Int, step: Int): Float {
        val a = scores[best - step]
        val b = scores[best + step]
        return (0.5f * (b - a) / max(1e-6f, 2 * scores[best] - a - b)).coerceIn(-0.5f, 0.5f)
    }

    private fun median(values: FloatArray, n: Int): Float {
        values.copyInto(sorted, 0, 0, n)
        java.util.Arrays.sort(sorted, 0, n)
        return 0.5f * (sorted[n / 2] + sorted[(n - 1) / 2])
    }

    companion object {
        const val PREF = "steady_viewfinder"
        /** From this full-frame focal length on, digital zoom included. */
        const val MIN_FOCAL_MM = 55f
        const val ZOOM = 1.05f
        private const val COLUMNS = 4
        private const val ROWS = 3
        private const val TILES = COLUMNS * ROWS
        private const val SIDE = 23
        private const val AREA = SIDE * SIDE
        private const val RANGE = 5
        private const val SPAN = 2 * RANGE + 1
        private const val GRID = 340f
        private const val MIN_SIDE = 320
        private const val MAX_GAP_MS = 190L
        private const val FLOOR = 1f / 512f
        private const val LOG_STEP = 1f / (1 shl 23)
        private const val MIN_ENERGY = 36f * 0.1875f * 0.1875f
    }
}
