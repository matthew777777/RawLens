// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusPeakingMotionGateTest {
    // 24 mm-class main lens across a 1080 px wide portrait frame (1440 long side).
    private val focalPx = 0.8f * 1440f
    private val tolerance = FocusPeakingMotionGate.tolerancePx(1080f, 640)
    private val age = 80_000_000L

    @Test fun toleranceIsTwoOutlineWidthsInViewPixels() {
        assertEquals(2f * 3f * 1080f / 640f, tolerance, 1e-4f)
        assertEquals(0f, FocusPeakingMotionGate.tolerancePx(1080f, 0), 0f)
    }

    @Test fun handheldTremorKeepsTheMask() {
        assertFalse(FocusPeakingMotionGate.stale(0.03f, age, focalPx, tolerance))
    }

    @Test fun panDropsTheMask() {
        // The recording's pans are a few tenths of a rad/s: ~40 px of drift at 80 ms.
        assertTrue(FocusPeakingMotionGate.stale(0.4f, age, focalPx, tolerance))
    }

    @Test fun unknownMotionOrFocalNeverHidesPeaking() {
        assertFalse(FocusPeakingMotionGate.stale(null, age, focalPx, tolerance))
        assertFalse(FocusPeakingMotionGate.stale(Float.NaN, age, focalPx, tolerance))
        assertFalse(FocusPeakingMotionGate.stale(5f, age, 0f, tolerance))
    }

    @Test fun driftScalesWithRateAgeAndFocal() {
        assertEquals(0.5f * 0.1f * 1000f, FocusPeakingMotionGate.driftPx(0.5f, 100_000_000L, 1000f), 1e-3f)
        assertEquals(0f, FocusPeakingMotionGate.driftPx(0.5f, -5L, 1000f), 0f)
    }
}
