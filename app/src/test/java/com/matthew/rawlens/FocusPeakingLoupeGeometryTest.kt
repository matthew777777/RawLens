// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusPeakingLoupeGeometryTest {
    private val visible = FocusPeakingLoupeGeometry.Box(0f, 0f, 1080f, 1440f)
    private val density = 3f
    // size = min(144dp=432, 0.36*1080=388.8, 0.36*1440=518.4) = 388.8; crop = 97.2
    private val cropSize = 388.8f / FocusPeakingLoupeGeometry.MAGNIFICATION
    private val insetTop = (1440f - 388.8f) * 0.38f

    @Test
    fun targetFractionMapsTapIntoSourceFractionAndClamps() {
        assertEquals(0.25f to 0.25f,
            FocusPeakingLoupeGeometry.targetFraction(270f, 360f, 1080, 1440))
        assertEquals(1f to 0f,
            FocusPeakingLoupeGeometry.targetFraction(9999f, -5f, 1080, 1440))
        assertNull(FocusPeakingLoupeGeometry.targetFraction(10f, 10f, 0, 1440))
        assertNull(FocusPeakingLoupeGeometry.targetFraction(10f, 10f, 1080, 0))
    }

    @Test
    fun loupeCropsCentreWhenNoTapTarget() {
        val placing = checkNotNull(
            FocusPeakingLoupeGeometry.loupe(visible, Float.NaN, Float.NaN, density))
        assertEquals((1080f - cropSize) / 2, placing.crop.left, 0.01f)
        assertEquals((1440f - cropSize) / 2, placing.crop.top, 0.01f)
        assertEquals(cropSize, placing.crop.width, 0.01f)
        assertEquals(cropSize, placing.crop.height, 0.01f)
    }

    @Test
    fun loupeFollowsTapTargetOnRightHalf() {
        // Tap on the face, right of centre at the loupe's park height: the
        // crop centres on the tap and the loupe parks on the left edge.
        val placing = checkNotNull(
            FocusPeakingLoupeGeometry.loupe(visible, 900f, 720f, density))
        assertEquals(900f + cropSize / 2, placing.crop.right, 0.01f)
        assertEquals(720f + cropSize / 2, placing.crop.bottom, 0.01f)
        assertEquals(visible.left + 12f * density + 388.8f, placing.destination.right, 0.01f)
        assertEquals(insetTop, placing.destination.top, 0.01f)
    }

    @Test
    fun loupeFollowsTapTargetOnLeftHalfAndParksRight() {
        val placing = checkNotNull(
            FocusPeakingLoupeGeometry.loupe(visible, 180f, 720f, density))
        assertEquals(180f - cropSize / 2, placing.crop.left, 0.01f)
        assertEquals(visible.right - 12f * density, placing.destination.right, 0.01f)
        assertEquals(insetTop, placing.destination.top, 0.01f)
    }

    @Test
    fun loupeCropClampsInsideVisibleAtCorners() {
        val placing = checkNotNull(
            FocusPeakingLoupeGeometry.loupe(visible, 0f, 0f, density))
        assertEquals(visible.left, placing.crop.left, 0.01f)
        assertEquals(visible.top, placing.crop.top, 0.01f)
        for (x in listOf(0f, 540f, 1080f)) for (y in listOf(0f, 720f, 1440f)) {
            val p = checkNotNull(FocusPeakingLoupeGeometry.loupe(visible, x, y, density))
            assertTrue(p.crop.left >= visible.left && p.crop.right <= visible.right)
            assertTrue(p.crop.top >= visible.top && p.crop.bottom <= visible.bottom)
            assertTrue(p.destination.left >= visible.left && p.destination.right <= visible.right)
            assertTrue(p.destination.top >= visible.top && p.destination.bottom <= visible.bottom)
        }
    }

    @Test
    fun loupeRejectsDegenerateInputs() {
        assertNull(FocusPeakingLoupeGeometry.loupe(
            FocusPeakingLoupeGeometry.Box(0f, 0f, 0f, 100f), 0f, 0f, density))
        assertNull(FocusPeakingLoupeGeometry.loupe(visible, 0f, 0f, 0f))
    }
}
