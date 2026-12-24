// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ProgramExposureGlideTest {
    private fun up(ev: Double) = Math.pow(2.0, ev)

    private fun ProgramExposureGlide.reading(ev: Double, force: Boolean = false) =
        onTarget(1.0, up(ev), urgent = false, force = force)

    @Test fun alternatingSmallReadingsDoNotPump() {
        val glide = ProgramExposureGlide()
        repeat(20) { glide.reading(if (it % 2 == 0) 0.3 else -0.3) }
        assertFalse(glide.moving)
        assertEquals(1.0, glide.step(1.0, up(0.3), 1.0 / 30), 0.0)
    }

    @Test fun aLastingSmallChangeMovesOnTheSecondReading() {
        val glide = ProgramExposureGlide()
        glide.reading(0.3)
        assertFalse(glide.moving)
        glide.reading(0.3)
        assertTrue(glide.moving)
    }

    @Test fun largeOrForcedChangesMoveAtOnce() {
        assertTrue(ProgramExposureGlide().also { it.reading(-0.8) }.moving)
        assertTrue(ProgramExposureGlide().also { it.reading(0.05, force = true) }.moving)
        assertFalse(ProgramExposureGlide().also { it.reading(0.05) }.moving)
    }

    @Test fun movingTargetIsNeverCrossed() {
        val glide = ProgramExposureGlide()
        glide.reading(3.0)
        var current = 1.0
        repeat(6) { current = glide.step(current, up(3.0), 1.0 / 30) }
        // The scene turns out less dark than first metered.
        val nearer = current * up(0.1)
        repeat(60) {
            current = glide.step(current, nearer, 1.0 / 30)
            assertTrue(current <= nearer * 1.0001)
        }
        assertFalse(glide.moving)
        assertEquals(1.0, current / nearer, 0.02)
    }
}
