// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

import kotlin.math.abs
import kotlin.math.sin

class SteadyViewTest {
    private val w = 4000
    private val h = 3000

    /** Irregular soft blobs, moved by ([mx], [my]) pixels, with sensor noise of [noise]. */
    private fun scene(mx: Float, my: Float, gain: Float = 1f, noise: Float = 0f, seed: Int = 0, size: Float = 47f) = SteadyView.Greens { x, y ->
        val u = (x - mx) / size
        val v = (y - my) / size
        val s = sin(u * 1.3f + 2f * sin(v * 0.7f)) + sin(v * 1.1f + 2f * sin(u * 0.45f + 1f)) + sin((u + v) * 0.31f)
        val n = java.util.Random((x * 7919L + y) * 31 + seed).nextGaussian().toFloat() * noise
        ((0.25f + 0.06f * s + n) * gain).coerceIn(0f, 1f)
    }

    private fun SteadyView.feed(ms: Long, greens: SteadyView.Greens, key: Any = 1) = next(0, 0, w, h, ms, key, greens)

    @Test fun stillSceneStaysStill() {
        val view = SteadyView()
        // Never a third of a pixel on a screen 1080 pixels wide.
        for (i in 0..60) {
            view.feed(i * 33L, scene(0f, 0f, noise = 0.01f, seed = i))
            assertTrue("${view.dx} ${view.dy}", abs(view.dx) < 0.33f / 1080 && abs(view.dy) < 0.33f / 810)
        }
    }

    @Test fun followsASmallMoveAndReturns() {
        for ((mx, my) in listOf(8f to 0f, 0f to -14f, 13f to 9f, -9f to 6f)) {
            val view = SteadyView()
            view.feed(0, scene(0f, 0f, size = 20f))
            view.feed(33, scene(mx, my, size = 20f))
            // The way back starts at once: a frame takes off up to an eighth.
            assertEquals("$mx", 0.92f * mx / w, view.dx, 0.08f * abs(mx) / w + 1.2f / w)
            assertEquals("$my", 0.92f * my / h, view.dy, 0.08f * abs(my) / h + 1.2f / h)
            for (i in 2..200) view.feed(i * 33L, scene(mx, my, size = 20f))
            assertTrue(abs(view.dx) < 0.2f / w && abs(view.dy) < 0.2f / h)
        }
    }

    @Test fun tremorIsMuchSmallerOnScreen() {
        val view = SteadyView()
        var seen = 0f
        var moved = 0f
        var last = 0f
        var lastShown = 0f
        for (i in 0..90) {
            val at = 12f * sin(i * 1.7f)
            view.feed(i * 33L, scene(at, 0f, noise = 0.01f, seed = i))
            val shown = at - view.dx * w
            if (i > 10) { seen += abs(shown - lastShown); moved += abs(at - last) }
            last = at
            lastShown = shown
        }
        assertTrue("left $seen of $moved", seen < 0.3f * moved)
    }

    @Test fun panLetsGo() {
        val view = SteadyView()
        for (i in 0..20) {
            view.feed(i * 33L, scene(i * 58f, 0f))
            assertTrue("${view.dx}", abs(view.dx) < 0.003f)
        }
    }

    @Test fun exposureChangeIsNoMove() {
        val view = SteadyView()
        view.feed(0, scene(0f, 0f))
        view.feed(33, scene(0f, 0f, gain = 0.6f))
        assertEquals(0f, view.dx, 1e-6f)
    }

    @Test fun nothingToFollowOrAnotherLens() {
        val view = SteadyView()
        for (i in 0..5) view.feed(i * 33L, { _, _ -> 0.2f })
        assertEquals(0f, view.dx, 0f)
        view.feed(200, scene(0f, 0f))
        view.feed(233, scene(12f, 0f))
        assertTrue(view.dx != 0f)
        view.feed(266, scene(24f, 0f), key = 2)
        assertEquals(0f, view.dx, 0f)
    }

    @Test fun neverLeavesItsMargin() {
        val view = SteadyView()
        for (i in 0..60) view.feed(i * 33L, scene(i * 11f, i * 8f))
        val bound = 0.5f - 0.5f / SteadyView.ZOOM
        assertTrue(abs(view.dx) <= bound && abs(view.dy) <= bound)
    }
}
