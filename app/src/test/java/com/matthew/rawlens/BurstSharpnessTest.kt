// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sin

class BurstSharpnessTest {
    private val w = 128
    private val h = 128
    private fun isGreen(x: Int, y: Int) = ((x + y) and 1) == 1  // RGGB

    /** Fine texture, optionally box-blurred horizontally over [blur] px (motion blur). */
    private fun scene(blur: Int, gain: Float = 1f): (Int, Int) -> Float = { x, y ->
        var s = 0f
        for (k in 0 until blur) s += 0.5f + 0.3f * sin((x + k) * 1.3f + y * 0.7f).toFloat()
        gain * s / blur
    }

    @Test fun motionBlurLowersSharpnessAndBrightnessDoesNot() {
        val sharp = BurstSharpness.measure(w, h, ::isGreen, scene(1))
        val brighter = BurstSharpness.measure(w, h, ::isGreen, scene(1, gain = 2f))
        val blurred = BurstSharpness.measure(w, h, ::isGreen, scene(4))
        assertEquals(sharp, brighter, sharp * 1e-6)
        assertTrue("blurred $blurred vs sharp $sharp", blurred < 0.8 * sharp)
    }

    @Test fun referenceIsSharpestOfNewestThree() {
        // Capture order; frame 0 is the sharpest overall but oldest.
        val plan = BurstSharpness.plan(listOf(2.0, 1.0, 1.0, 1.05, 1.1, 1.08), minFrames = 2)
        assertEquals(4, plan.order.first())
        // Frame 1 (1.0 < 0.8 * 1.1? no: 0.88) — all >= 0.8 * 1.1 stay; frame 0 sorts first after ref.
        assertEquals(listOf(4, 0, 5, 3, 1, 2), plan.order)
        assertTrue(plan.rejected.isEmpty())
    }

    @Test fun middleReferenceIsSharpestOfMiddleThree() {
        // 8 frames in capture order: middle window = frames 3, 4, 5; the sharper ends are not candidates.
        val sharp = listOf(2.0, 1.0, 1.0, 1.05, 1.1, 1.08, 1.0, 2.0)
        assertEquals(4, BurstSharpness.plan(sharp, minFrames = 2, middleReference = true).order.first())
        assertEquals(7, BurstSharpness.plan(sharp, minFrames = 2).order.first())
        // 16 frames: window 7, 8, 9. Short bursts: every frame is a candidate.
        val long = List(16) { if (it == 9) 1.2 else 1.0 }
        assertEquals(9, BurstSharpness.plan(long, minFrames = 2, middleReference = true).order.first())
        assertEquals(0, BurstSharpness.plan(listOf(1.5, 1.0), minFrames = 2, middleReference = true).order.first())
        assertEquals(16, BurstSharpness.plan(long, minFrames = 2, middleReference = true).order.size)
    }

    @Test fun blurredFramesAreRejectedButMinimumIsKept() {
        val plan = BurstSharpness.plan(listOf(0.3, 0.5, 1.0), minFrames = 2)
        assertEquals(listOf(2), plan.order.take(1))
        // Both under 0.8: the sharpest of them is kept to reach the minimum.
        assertEquals(listOf(2, 1), plan.order)
        assertEquals(listOf(0), plan.rejected)
    }

    /** Row version == per-pixel version exactly, every Bayer phase, odd sizes, uneven blacks. */
    @Test fun measureRowsMatchesMeasure() {
        val rng = java.util.Random(11)
        for (phase in 0 until 4) {
            val w = 203; val h = 157
            val codes = Array(h) { ShortArray(w) { (64 + rng.nextInt(1000)).toShort() } }
            val black = floatArrayOf(64f, 63.5f, 65f, 64.25f)
            val green = BooleanArray(4) { ((it and 1) xor (it shr 1) xor (phase and 1)) == 1 }
            val idx = { x: Int, y: Int -> ((y and 1) shl 1) or (x and 1) }
            val expected = BurstSharpness.measure(w, h, { x, y -> green[idx(x, y)] }) { x, y ->
                (codes[y][x].toInt() and 0xffff) - black[idx(x, y)]
            }
            val got = BurstSharpness.measureRows(w, h, green, black) { y, out -> codes[y].copyInto(out) }
            org.junit.Assert.assertEquals("phase $phase", expected, got, 0.0)
        }
    }
}
