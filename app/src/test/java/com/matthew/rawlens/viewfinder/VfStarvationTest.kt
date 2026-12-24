package com.matthew.rawlens

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VfStarvationTest {
    /** Moto G85 2026-12-24: surface at 13.83 s, first image at 15.76 s, given up at 16.33 s. */
    @Test fun aSlowCameraStartIsNotAFailure() =
        assertFalse(VfStarvation.gaveUp(16_325, 13_830, 15_764, 2000))

    @Test fun noImageYetIsTheCamerasProblem() = assertFalse(VfStarvation.gaveUp(60_000, 0, 0, 2000))

    @Test fun imagesWithoutAPictureAreAFailure() = assertTrue(VfStarvation.gaveUp(17_800, 13_830, 15_764, 2000))

    @Test fun aLaterStallCountsFromTheLastPicture() {
        assertFalse(VfStarvation.gaveUp(31_000, 30_000, 15_764, 2000))
        assertTrue(VfStarvation.gaveUp(32_001, 30_000, 15_764, 2000))
    }
}
