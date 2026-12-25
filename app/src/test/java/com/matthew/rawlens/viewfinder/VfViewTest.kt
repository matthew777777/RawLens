// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VfViewTest {
    private fun geometry(full: VfQuadGeometry, zoom: Float, edge: Int): VfQuadGeometry {
        if (zoom <= 1f) return full
        val p = VfView.crop(full, zoom)
        // RawPreviewGeometry.quadGeometry needs android.graphics.Rect; the BGU engine's twin takes plain numbers.
        val g = BguGeometry.guideGeometry(4080, 3072, p, edge)
        return VfQuadGeometry(g.left, g.top, g.width, g.height, g.step)
    }

    @Test fun wholePictureIsUntouched() {
        val full = VfQuadGeometry(0, 0, 1020, 768, 4)
        val view = VfView.of(full, full, 1f)
        assertTrue(view === VfView.FULL)
        for (x in listOf(0f, 1f)) { assertEquals(x, view.frameU(view.u(x)), 0f); assertEquals(x, view.frameV(view.v(x)), 0f) }
    }

    @Test fun zoomSamplesEveryColourGroup() {
        val full = VfQuadGeometry(0, 0, 1020, 768, 4)
        for (zoom in listOf(1.5f, 2f)) {
            val frame = geometry(full, zoom, VfView.longEdge(1080, zoom, true))
            assertEquals("zoom $zoom", 2, frame.step)
            assertTrue(frame.width <= VfView.MAX_LONG_EDGE)
        }
        assertEquals(1080, VfView.longEdge(1080, 1.5f, false))
        assertEquals(1080, VfView.longEdge(1080, 1f, true))
    }

    /** The point drawn at a screen position is the sensor pixel that a plain enlargement would show there. */
    @Test fun zoomShowsTheSamePlace() {
        val full = VfQuadGeometry(8, 4, 1016, 764, 4)
        for (zoom in listOf(1.5f, 2f, 3.4f)) {
            val frame = geometry(full, zoom, 1440)
            val view = VfView.of(full, frame, zoom)
            for (x in listOf(0f, 0.25f, 0.5f, 1f)) {
                val at = view.frameU(view.u(x))
                assertTrue("inside the frame", at in 0f..1f)
                val pixel = frame.left + at * frame.width * frame.step
                assertEquals(8 + (0.5f + (x - 0.5f) / zoom) * 1016 * 4, pixel, 0.05f)
                val row = frame.top + view.frameV(view.v(x)) * frame.height * frame.step
                assertEquals(4 + (0.5f + (x - 0.5f) / zoom) * 764 * 4, row, 0.05f)
            }
        }
    }

    @Test fun steadyShiftStaysInsideTheFrame() {
        val full = VfQuadGeometry(0, 0, 1020, 768, 4)
        val bound = 0.5f - 0.5f / SteadyView.ZOOM
        for (zoom in listOf(1f, 2f)) for (sign in listOf(-1f, 1f)) {
            val view = VfView.of(full, geometry(full, zoom, 1440), zoom * SteadyView.ZOOM, sign * bound / zoom, sign * bound / zoom)
            for (x in listOf(0f, 1f)) {
                assertTrue(view.frameU(view.u(x)) in -1e-4f..1.0001f)
                assertTrue(view.frameV(view.v(x)) in -1e-4f..1.0001f)
            }
        }
    }

    @Test fun overlaysFollowTheZoom() {
        val cover = floatArrayOf(-10f, 0f, 110f, 200f)
        assertEquals(cover.toList(), VfView.onScreen(cover, 1f, 0f, 0f).toList())
        val r = VfView.onScreen(cover, 2f, 0.1f, 0f)
        // The picture point 10 % right of the middle is on the middle of the screen.
        assertEquals(50f, r[0] + 0.6f * (r[2] - r[0]), 1e-3f)
        assertEquals(240f, r[2] - r[0], 1e-3f)
        assertEquals(-100f, r[1], 1e-3f)
    }

    @Test fun slowPhonesGetFewerSamplesForAWhile() {
        val load = VfZoomLoad()
        repeat(4) { load.drawn(0, 50) }
        load.drawn(0, 10)
        repeat(4) { load.drawn(0, 50) }
        assertTrue(load.allows(0))
        load.drawn(0, 50)
        assertFalse(load.allows(9_999))
        assertTrue(load.allows(10_000))
        repeat(5) { load.drawn(10_000, 50) }
        assertFalse(load.allows(29_999))
    }

    @Test fun focalLengthNeedsBothSizes() {
        assertEquals(24f, VfLensFocal.equivalent(6f, 9f)!!, 1e-4f)
        assertEquals(null, VfLensFocal.equivalent(6f, 0f))
        assertEquals(null, VfLensFocal.equivalent(null, 9f))
    }
}
