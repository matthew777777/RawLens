// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class SurfacePeakingTest {
    private fun readings(count: Int, value: (Int) -> Int) =
        ByteBuffer.allocate(count * 4).apply { for (i in 0 until count) put(i * 4, value(i).toByte()) }

    @Test fun cleanPictureKeepsTheUsualRules() {
        val noise = PeakingNoise()
        // A third of the readings lie on edges: the median does not care.
        noise.update(readings(3000) { if (it % 3 == 0) 200 else 1 }, 3000)
        assertEquals(PeakingNoise.FLOOR, noise.floor, 0f)
        assertEquals(0f, noise.strict, 0f)
    }

    @Test fun noiseRaisesTheLimit() {
        val noise = PeakingNoise()
        noise.update(readings(3000) { 10 }, 3000)
        assertEquals(0.012f + (10 / (255f * 1.34898f) - 0.012f) * 5.5f, noise.floor, 1e-5f)
        assertEquals(1f, noise.strict, 0f)
        noise.update(readings(63) { 10 }, 63)
        assertEquals("too few readings", 0f, noise.strict, 0f)
    }

    @Test fun loupeMustLieOnThePicture() {
        val loupe = PeakingRequest.Loupe(500, 700, 100, 100, 600, 300, 400, 400, 20f)
        assertTrue(loupe.fits(1080, 1440))
        assertFalse(loupe.fits(999, 1440))
        assertFalse(loupe.copy(cropX = -1).fits(1080, 1440))
        assertFalse(loupe.copy(cropW = 3).fits(1080, 1440))
    }
}
