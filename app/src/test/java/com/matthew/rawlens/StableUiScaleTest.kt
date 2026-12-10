// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class StableUiScaleTest {
    @Test fun enlargedDisplaySizeReturnsToStableDensity() =
        assertEquals(440, StableUiScale.targetDensityDpi(currentDpi = 495, stableDpi = 440, shortSidePx = 1080))

    @Test fun shrunkDisplaySizeReturnsToStableDensity() =
        assertEquals(440, StableUiScale.targetDensityDpi(currentDpi = 374, stableDpi = 440, shortSidePx = 1080))

    @Test fun stableDensityFromAnotherResolutionIsRejected() =
        // Factory 640 dpi for 1440 px, but the panel now runs at 720 px: 180 dp would be unusable.
        assertEquals(320, StableUiScale.targetDensityDpi(currentDpi = 320, stableDpi = 640, shortSidePx = 720))

    @Test fun missingValuesKeepTheCurrentDensity() {
        assertEquals(440, StableUiScale.targetDensityDpi(currentDpi = 440, stableDpi = 0, shortSidePx = 1080))
        assertEquals(440, StableUiScale.targetDensityDpi(currentDpi = 440, stableDpi = 480, shortSidePx = 0))
    }

    @Test fun tallPhonesAreNotFitted() {
        assertEquals(520, StableUiScale.fitDensityDpi(dpi = 520, longSidePx = 2772))
        assertEquals(320, StableUiScale.fitDensityDpi(dpi = 320, longSidePx = 1280))
    }

    @Test fun squareScreenShrinksUi() {
        // 1440 px at 360 dpi = 640 dp: exactly fits.
        assertEquals(360, StableUiScale.fitDensityDpi(dpi = 360, longSidePx = 1440))
        // 1440 px at 480 dpi = 480 dp -> 0.75 scale -> 640 dpi.
        assertEquals(640, StableUiScale.fitDensityDpi(dpi = 480, longSidePx = 1440))
        // Shrink is capped at 0.7.
        assertEquals(800, StableUiScale.fitDensityDpi(dpi = 560, longSidePx = 1440))
    }

    @Test fun narrowScreenShrinksUi() {
        // 1080 px at 480 dpi = 360 dp wide: fits, unchanged.
        assertEquals(480, StableUiScale.fitDensityDpi(dpi = 480, longSidePx = 2400, shortSidePx = 1080))
        // 1080 px at 540 dpi = 320 dp wide -> 0.889 scale -> 608 dpi.
        assertEquals(608, StableUiScale.fitDensityDpi(dpi = 540, longSidePx = 2400, shortSidePx = 1080))
        // Tablet: wide and tall, unchanged.
        assertEquals(320, StableUiScale.fitDensityDpi(dpi = 320, longSidePx = 2560, shortSidePx = 1600))
    }
}
