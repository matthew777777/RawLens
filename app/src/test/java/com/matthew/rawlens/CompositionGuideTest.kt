// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class CompositionGuideTest {
    @Test
    fun `4x4 grid crosses in the exact centre`() {
        val lines = CompositionGuide.GRID_4X4.polylines(900f, 1200f)
        assertEquals(6, lines.size)
        assertTrue(lines.any { it.contentEquals(floatArrayOf(450f, 0f, 450f, 1200f)) })
        assertTrue(lines.any { it.contentEquals(floatArrayOf(0f, 600f, 900f, 600f)) })
    }

    @Test
    fun `every guide stays inside the frame in both orientations`() {
        for (guide in CompositionGuide.entries) for ((w, h) in listOf(900f to 1200f, 1200f to 900f)) {
            val lines = guide.polylines(w, h)
            assertTrue(guide.name, lines.isNotEmpty())
            for (line in lines) for (i in line.indices step 2) {
                assertTrue("${guide.name} x", line[i] in -.01f..w + .01f)
                assertTrue("${guide.name} y", line[i + 1] in -.01f..h + .01f)
            }
        }
        assertTrue(CompositionGuide.entries.all { it.polylines(0f, 10f).isEmpty() })
    }

    @Test
    fun `spiral is continuous and starts in a corner`() {
        val p = CompositionGuide.SPIRAL_1.polylines(1618f, 1000f).single()
        assertEquals(0f, p[0], .01f)
        assertEquals(1000f, p[1], .01f)
        for (i in 2 until p.size step 2) {
            assertTrue("jump at $i", hypot(p[i] - p[i - 2], p[i + 1] - p[i - 1]) < 70f)
        }
    }

    @Test
    fun `unknown preference falls back to thirds`() {
        assertEquals(CompositionGuide.THIRDS, CompositionGuide.fromPreference(null))
        assertEquals(CompositionGuide.THIRDS, CompositionGuide.fromPreference("gone"))
        for (g in CompositionGuide.entries) assertEquals(g, CompositionGuide.fromPreference(g.name))
    }
}
