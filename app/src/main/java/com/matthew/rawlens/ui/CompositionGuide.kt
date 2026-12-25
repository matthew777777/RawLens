// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Composition guides drawn over the viewfinder, matching the common sets in darktable and
 * RawTherapee. [label] is the full name, [tileLabel] the one on the
 * quick-control tile, [shortLabel] the one in the option strip.
 */
enum class CompositionGuide(val label: String, val tileLabel: String, val shortLabel: String) {
    THIRDS("Rule of thirds (3×3)", "THIRDS", "Thirds"),
    GRID_4X4("Grid 4×4", "4×4", "4×4"),
    GRID_6X6("Grid 6×6", "6×6", "6×6"),
    GRID_8X8("Grid 8×8", "8×8", "8×8"),
    CROSSHAIR("Centre cross", "CENTRE", "Centre"),
    SQUARE("Centred square", "SQUARE", "Square"),
    GOLDEN_SECTIONS("Golden ratio", "GOLDEN", "Golden"),
    DIAGONALS("Diagonals", "DIAGONALS", "Diagonals"),
    DIAGONAL_METHOD("Diagonal method (45°)", "45°", "45°"),
    TRIANGLES_1("Golden triangles 1", "TRIANGLE 1", "Triangle 1"),
    TRIANGLES_2("Golden triangles 2", "TRIANGLE 2", "Triangle 2"),
    SPIRAL_1("Golden spiral 1", "SPIRAL 1", "Spiral 1"),
    SPIRAL_2("Golden spiral 2", "SPIRAL 2", "Spiral 2"),
    SPIRAL_3("Golden spiral 3", "SPIRAL 3", "Spiral 3"),
    SPIRAL_4("Golden spiral 4", "SPIRAL 4", "Spiral 4");

    /** Polylines (x0, y0, x1, y1, ...) for a [w] x [h] frame with its origin at the top left. */
    fun polylines(w: Float, h: Float): List<FloatArray> {
        if (w <= 0f || h <= 0f) return emptyList()
        return when (this) {
            THIRDS -> grid(w, h, 1f / 3f, 2f / 3f)
            GRID_4X4 -> evenGrid(w, h, 4)
            GRID_6X6 -> evenGrid(w, h, 6)
            GRID_8X8 -> evenGrid(w, h, 8)
            CROSSHAIR -> grid(w, h, .5f)
            SQUARE -> {
                val half = min(w, h) / 2f
                val x = w / 2f
                val y = h / 2f
                // On the long axis only: the other two sides are the frame edges.
                val sides = if (w >= h) listOf(
                    floatArrayOf(x - half, 0f, x - half, h), floatArrayOf(x + half, 0f, x + half, h)
                ) else listOf(
                    floatArrayOf(0f, y - half, w, y - half), floatArrayOf(0f, y + half, w, y + half)
                )
                val arm = half / 8f
                sides + listOf(floatArrayOf(x - arm, y, x + arm, y), floatArrayOf(x, y - arm, x, y + arm))
            }
            GOLDEN_SECTIONS -> grid(w, h, 1f - 1f / PHI, 1f / PHI)
            DIAGONALS -> listOf(floatArrayOf(0f, 0f, w, h), floatArrayOf(w, 0f, 0f, h))
            DIAGONAL_METHOD -> {
                val m = min(w, h)
                listOf(
                    floatArrayOf(0f, 0f, m, m), floatArrayOf(w, 0f, w - m, m),
                    floatArrayOf(0f, h, m, h - m), floatArrayOf(w, h, w - m, h - m)
                )
            }
            TRIANGLES_1 -> triangles(w, h)
            TRIANGLES_2 -> triangles(w, h).map { mirror(it, w, h, flipX = true, flipY = false) }
            SPIRAL_1 -> spiral(w, h)
            SPIRAL_2 -> spiral(w, h).map { mirror(it, w, h, flipX = true, flipY = false) }
            SPIRAL_3 -> spiral(w, h).map { mirror(it, w, h, flipX = true, flipY = true) }
            SPIRAL_4 -> spiral(w, h).map { mirror(it, w, h, flipX = false, flipY = true) }
        }
    }

    companion object {
        private val PHI = (1f + sqrt(5f)) / 2f
        private const val SPIRAL_TURNS = 10
        private const val ARC_STEPS = 24

        fun fromPreference(value: String?): CompositionGuide =
            entries.firstOrNull { it.name == value } ?: THIRDS

        private fun evenGrid(w: Float, h: Float, cells: Int) =
            grid(w, h, *FloatArray(cells - 1) { (it + 1f) / cells })

        private fun grid(w: Float, h: Float, vararg at: Float): List<FloatArray> =
            at.map { floatArrayOf(w * it, 0f, w * it, h) } + at.map { floatArrayOf(0f, h * it, w, h * it) }

        /** One diagonal, with perpendiculars dropped onto it from the two other corners. */
        private fun triangles(w: Float, h: Float): List<FloatArray> {
            val a = w * w / (w * w + h * h)
            val b = 1f - a
            return listOf(
                floatArrayOf(0f, 0f, w, h),
                floatArrayOf(w, 0f, w * a, h * a),
                floatArrayOf(0f, h, w * b, h * b)
            )
        }

        /**
         * Quarter arcs in the squares cut from a golden rectangle (left, top, right, bottom, ...),
         * stretched to the frame with the long sides matched.
         */
        private fun spiral(w: Float, h: Float): List<FloatArray> {
            var x = 0.0
            var y = 0.0
            var rw = (1.0 + sqrt(5.0)) / 2.0
            val full = rw
            var rh = 1.0
            val points = ArrayList<Float>()
            for (turn in 0 until SPIRAL_TURNS) {
                val s = min(rw, rh)
                val cx: Double
                val cy: Double
                when (turn % 4) {
                    0 -> { cx = x + s; cy = y + rh; x += s; rw -= s }
                    1 -> { cx = x; cy = y + s; y += s; rh -= s }
                    2 -> { cx = x + rw - s; cy = y; rw -= s }
                    else -> { cx = x + rw; cy = y + rh - s; rh -= s }
                }
                // Each arc continues the last: a quarter turn from its own start angle.
                val start = PI + turn * PI / 2
                for (i in (if (turn == 0) 0 else 1)..ARC_STEPS) {
                    val angle = start + i * PI / 2 / ARC_STEPS
                    val u = ((cx + s * cos(angle)) / full).toFloat()
                    val v = (cy + s * sin(angle)).toFloat()
                    points += if (w >= h) u * w else v * w
                    points += if (w >= h) v * h else u * h
                }
            }
            return listOf(points.toFloatArray())
        }

        private fun mirror(line: FloatArray, w: Float, h: Float, flipX: Boolean, flipY: Boolean) =
            FloatArray(line.size) { i ->
                if (i % 2 == 0) { if (flipX) w - line[i] else line[i] }
                else if (flipY) h - line[i] else line[i]
            }
    }
}
