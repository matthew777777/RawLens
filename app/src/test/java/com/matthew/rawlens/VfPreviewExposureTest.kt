// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Sampling mechanics of the RAW VF estimator; the placement itself is SceneExposureTest's. */
class VfPreviewExposureTest {
    private fun plane(width: Int, height: Int, rowStride: Int, pixelStride: Int, codeAt: (x: Int, y: Int) -> Int): ByteBuffer {
        val buffer = ByteBuffer.allocate(rowStride * height).order(ByteOrder.nativeOrder())
        for (y in 0 until height) for (x in 0 until width) {
            buffer.putShort(y * rowStride + x * pixelStride, codeAt(x, y).toShort())
        }
        return buffer
    }

    private fun estimate(
        source: ByteBuffer, rowStride: Int, pixelStride: Int,
        width: Int, height: Int, levels: FloatArray,
        tuning: AdaptiveExposureTuning = AdaptiveExposureTuning(),
        ev100: Double? = 8.0
    ): Double = VfGpuImport.estimatePreviewCorrectionEv(
        source, rowStride, pixelStride,
        left = 0, top = 0, width = width, height = height, step = 2,
        levels = levels, white = 1023f, workspace = AdaptiveDevelopmentExposure.workspace(),
        tuning = tuning, ev100 = ev100
    )

    /** Same normalised values straight into the shared core. */
    private fun core(values: (x: Int, y: Int) -> Float, w: Int, h: Int, ev100: Double? = 8.0): Double {
        val n = w * h
        val v = FloatArray(n); val xs = FloatArray(n); val ys = FloatArray(n)
        for (y in 0 until h) for (x in 0 until w) {
            val i = y * w + x
            v[i] = values(x, y); xs[i] = (x + 0.5f) / w; ys[i] = (y + 0.5f) / h
        }
        return AdaptiveDevelopmentExposure.analyzeSamples(v, xs, ys, n, ev100 = ev100).correctionEv
    }

    @Test fun `each quad site uses its own black level`() {
        val codes = intArrayOf(237, 337, 437, 301)
        val levels = floatArrayOf(0f, 100f, 200f, 64f)
        val source = plane(16, 16, 32, 2) { x, y -> codes[(y % 2) * 2 + x % 2] }
        val ev = estimate(source, 32, 2, 8, 8, levels)
        val expected = core({ x, y ->
            val i = (y % 2) * 2 + x % 2
            (codes[i] - levels[i]) / (1023f - levels[i])
        }, 16, 16)
        assertEquals(expected, ev, 1e-6)
    }

    @Test fun `padded strides sample the same sites`() {
        val codes = intArrayOf(237, 337, 437, 301)
        val levels = floatArrayOf(0f, 100f, 200f, 64f)
        val tight = estimate(plane(16, 16, 32, 2) { x, y -> codes[(y % 2) * 2 + x % 2] }, 32, 2, 8, 8, levels)
        val padded = estimate(plane(16, 16, 64, 4) { x, y -> codes[(y % 2) * 2 + x % 2] }, 64, 4, 8, 8, levels)
        assertEquals(tight, padded, 0.0)
    }

    @Test fun `short plane yields NaN instead of over-reading`() {
        val source = plane(8, 4, 16, 2) { _, _ -> 237 }
        assertTrue(estimate(source, 16, 2, 4, 4, floatArrayOf(64f, 64f, 64f, 64f)).isNaN())
    }

    @Test fun `fewer than 64 samples yield zero correction`() {
        val source = plane(4, 4, 8, 2) { _, _ -> 100 }
        assertEquals(0.0, estimate(source, 8, 2, 2, 2, floatArrayOf(64f, 64f, 64f, 64f)), 0.0)
    }

    @Test fun `darker plane never gets less lift`() {
        val levels = floatArrayOf(64f, 64f, 64f, 64f)
        val dark = estimate(plane(64, 64, 128, 2) { _, _ -> 120 }, 128, 2, 32, 32, levels)
        val mid = estimate(plane(64, 64, 128, 2) { _, _ -> 237 }, 128, 2, 32, 32, levels)
        val bright = estimate(plane(64, 64, 128, 2) { _, _ -> 700 }, 128, 2, 32, 32, levels)
        assertTrue("dark=$dark mid=$mid bright=$bright", dark > mid && mid > bright)
    }

    @Test fun `tap focus changes the preview placement`() {
        val source = plane(64, 64, 128, 2) { x, y ->
            if ((x - 32) * (x - 32) + (y - 32) * (y - 32) < 100) 600 else 110
        }
        val levels = floatArrayOf(64f, 64f, 64f, 64f)
        val onDisk = estimate(source, 128, 2, 32, 32, levels,
            tuning = AdaptiveExposureTuning(focusX = 0.5f, focusY = 0.5f))
        val onCorner = estimate(source, 128, 2, 32, 32, levels,
            tuning = AdaptiveExposureTuning(focusX = 0.05f, focusY = 0.05f))
        assertTrue("corner=$onCorner disk=$onDisk", onCorner > onDisk + 0.1)
    }
}
