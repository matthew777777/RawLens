// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.media.Image
import java.nio.ByteOrder

/** Detail at the tapped spot in one RAW frame: [fine] at CFA-quad scale, [wide] at 4x4 quads (survives strong blur). */
internal data class TapSharpness(val fine: Double, val wide: Double)

/**
 * Contrast check of a HAL tap focus, for routes whose HAL ignores the tap region.
 *
 * Galaxy S26 Ultra 3x/5x bound to logical camera 0 (tester log 2026-12-17): every tap scanned and
 * reported FOCUSED_LOCKED, but always on the same near object, whatever the region. Manual focus moves
 * both lenses. So after the HAL verdict the lens is stepped over its manual range, near to far, then
 * finely around the best step, and the RAW detail at the tap decides. The HAL position stays unless
 * another one beats it by more than the frame-to-frame noise measured at that position, so a tap on a
 * flat surface changes nothing.
 *
 * Pure and single-threaded: images and results arrive in either order and are paired by timestamp.
 */
internal class TapFocusSweep(private val maxDiopters: Float) {
    sealed interface Step
    /** Nothing to do until the next frame. */
    data object Wait : Step
    data class Move(val diopters: Float) : Step
    /** Hold [diopters]; null = nothing was clearly sharper than the HAL's own position. */
    data class Done(val diopters: Float?) : Step

    private class Target(val diopters: Float) { var score: TapSharpness? = null }

    private val images = MeteringResultWindow<TapSharpness>()
    private val distances = MeteringResultWindow<Float>()
    private var lastPaired = Long.MIN_VALUE
    private val baseline = ArrayList<TapSharpness>()
    private var targets: List<Target> = emptyList()
    private var fine = false
    private var index = 0
    private var framesAtIndex = 0
    private val tolerance = maxDiopters / (COARSE_STEPS * FINE_PER_STEP * 2)

    fun onImage(timestamp: Long, score: TapSharpness): Step {
        images.put(timestamp, score)
        return pair(timestamp)
    }

    fun onDistance(timestamp: Long, diopters: Float?): Step {
        distances.put(timestamp, diopters ?: return Wait)
        return pair(timestamp)
    }

    private fun pair(timestamp: Long): Step {
        if (timestamp <= lastPaired) return Wait
        val score = images[timestamp] ?: return Wait
        val distance = distances[timestamp] ?: return Wait
        lastPaired = timestamp
        return onFrame(distance, score)
    }

    private fun onFrame(distance: Float, score: TapSharpness): Step {
        if (targets.isEmpty()) {
            baseline += score
            if (baseline.size < BASELINE_FRAMES) return Wait
            return begin((COARSE_STEPS downTo 0).map { maxDiopters * it / COARSE_STEPS })
        }
        // Commands run ahead of the pipeline, so a frame belongs to the distance it reports. The
        // newest frame of a step overwrites the earlier ones, taken while the lens still moved.
        targets.minByOrNull { kotlin.math.abs(it.diopters - distance) }
            ?.takeIf { kotlin.math.abs(it.diopters - distance) <= tolerance }?.score = score
        framesAtIndex++
        if (index < targets.lastIndex) {
            if (framesAtIndex < FRAMES_PER_STEP) return Wait
            framesAtIndex = 0
            return Move(targets[++index].diopters)
        }
        if (framesAtIndex < FRAMES_PER_STEP + PIPELINE_FRAMES) return Wait
        val scored = targets.filter { it.score != null }
        // A HAL that clamps or drops the requests leaves nothing to compare.
        if (scored.size * 2 <= targets.size) return Done(null)
        if (!fine) {
            val best = scored.maxBy { it.score!!.wide }.diopters
            val step = maxDiopters / COARSE_STEPS
            fine = true
            return begin((FINE_PER_STEP downTo -FINE_PER_STEP)
                .map { best + step * it / FINE_PER_STEP }.filter { it in 0f..maxDiopters })
        }
        val best = scored.maxBy { it.score!!.fine }
        val base = baseline.map { it.fine }
        val noise = base.max() - base.min()
        return Done(best.diopters.takeIf { best.score!!.fine > base.max() + NOISE_MARGIN * noise })
    }

    private fun begin(distances: List<Float>): Step {
        targets = distances.map(::Target)
        index = 0
        framesAtIndex = 0
        return Move(targets.first().diopters)
    }

    companion object {
        const val BASELINE_FRAMES = 5
        const val COARSE_STEPS = 8
        const val FINE_PER_STEP = 3
        /** Frames each distance is held: the lens settles, the last frame is scored. */
        const val FRAMES_PER_STEP = 3
        /** Request-to-result delay of a repeating request (5 frames on the S26 Ultra). */
        const val PIPELINE_FRAMES = 6
        const val NOISE_MARGIN = 2.0
        /** Side of the scored window as a share of the frame, like the HAL tap region. */
        const val REGION_SHARE = 0.1f

        /** Scores the window around sensor point ([u], [v]) (0..1); null when the frame cannot be read. */
        fun score(image: Image, c: CameraCharacteristics, u: Float, v: Float): TapSharpness? {
            val plane = image.planes.singleOrNull() ?: return null
            val cfa = c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: return null
            if (cfa !in 0..3) return null
            val black = c.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
                ?.let { p -> (0..3).sumOf { p.getOffsetForIndex(it and 1, it shr 1) } / 4f } ?: 0f
            val buffer = plane.buffer.duplicate().slice().order(ByteOrder.nativeOrder())
            val code: (Int, Int) -> Int = if (plane.pixelStride >= 2) {
                val stride = plane.rowStride
                val px = plane.pixelStride
                if ((image.height - 1L) * stride + (image.width - 1L) * px + 2 > buffer.limit()) return null;
                { x, y -> buffer.getShort(y * stride + x * px).toInt() and 0xffff }
            } else {
                val format = PackedRawFormat.ofInt(image.format) ?: return null
                val reader = try {
                    RawPackedUnpacker.PackedSampleReader(buffer, image.width, image.height, plane.rowStride, 0, format)
                } catch (_: IllegalArgumentException) { return null }
                reader::codeAt
            }
            val cols = (image.width * REGION_SHARE / 2).toInt()
            val rows = (image.height * REGION_SHARE / 2).toInt()
            if (cols < 12 || rows < 12) return null
            val left = ((u * image.width).toInt() / 2 - cols / 2).coerceIn(0, image.width / 2 - cols) * 2
            val top = ((v * image.height).toInt() / 2 - rows / 2).coerceIn(0, image.height / 2 - rows) * 2
            // Green sits at (1,0),(0,1) for RGGB/BGGR and at (0,0),(1,1) for GRBG/GBRG.
            val g = if (cfa == 1 || cfa == 2) 0 else 1
            val green = FloatArray(cols * rows)
            for (row in 0 until rows) {
                val y = top + row * 2
                for (col in 0 until cols) green[row * cols + col] = code(left + col * 2 + g, y).toFloat()
                for (col in 0 until cols) {
                    val i = row * cols + col
                    green[i] = (green[i] + code(left + col * 2 + 1 - g, y + 1)) / 2f - black
                }
            }
            return sharpness(green, cols, rows)
        }

        /** Gradient energy over squared brightness, so an exposure step is not read as focus. */
        fun sharpness(green: FloatArray, cols: Int, rows: Int): TapSharpness {
            val wideCols = cols / 4
            val wideRows = rows / 4
            val wide = FloatArray(wideCols * wideRows)
            for (y in 0 until wideRows * 4) for (x in 0 until wideCols * 4)
                wide[y / 4 * wideCols + x / 4] += green[y * cols + x] / 16f
            return TapSharpness(gradient(green, cols, rows), gradient(wide, wideCols, wideRows))
        }

        private fun gradient(v: FloatArray, cols: Int, rows: Int): Double {
            var energy = 0.0
            var sum = 0.0
            for (y in 1 until rows - 1) for (x in 1 until cols - 1) {
                val i = y * cols + x
                val gx = (v[i + 1] - v[i - 1]).toDouble()
                val gy = (v[i + cols] - v[i - cols]).toDouble()
                energy += gx * gx + gy * gy
                sum += v[i]
            }
            val count = ((rows - 2) * (cols - 2)).coerceAtLeast(1)
            val mean = (sum / count).coerceAtLeast(1.0)
            return energy / count / (mean * mean)
        }
    }
}
