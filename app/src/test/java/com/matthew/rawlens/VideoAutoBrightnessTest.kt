// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoAutoBrightnessTest {
    private val frame = 33_333_333L

    private fun VideoAutoBrightness.frameEv(i: Int, ev100: Double?, active: Boolean = true) =
        step(i * frame, ev100, active, -5.0, 3.0)

    @Test fun firstReadingAppliesAtOnce() {
        val b = VideoAutoBrightness()
        assertTrue(b.meterDue(0, frozen = true))
        b.onReading(0, 2.4, 8.0)
        assertEquals(2.4f, b.frameEv(0, 8.0), 1e-4f)
        assertFalse(b.meterDue(frame, frozen = false))
        assertTrue(b.meterDue(VideoAutoBrightness.METER_INTERVAL_NS, frozen = false))
        assertFalse(b.meterDue(VideoAutoBrightness.METER_INTERVAL_NS, frozen = true))
    }

    @Test fun cameraExposureStepDoesNotMoveThePicture() {
        val b = VideoAutoBrightness()
        b.onReading(0, 1.0, 8.0)
        assertEquals(1.0f, b.frameEv(0, 8.0), 1e-4f)
        // One stop more light captured: the develop gives one stop less in the same frame.
        assertEquals(0.0f, b.frameEv(1, 7.0), 1e-4f)
    }

    @Test fun sceneChangeEasesIn() {
        val b = VideoAutoBrightness()
        b.onReading(0, 0.0, 8.0)
        b.frameEv(0, 8.0)
        b.onReading(frame, 2.0, 8.0)
        var last = 0f
        for (i in 1..120) {
            val ev = b.frameEv(i, 8.0)
            assertTrue(ev >= last && ev - last < 0.12f)
            last = ev
        }
        assertEquals(2.0f, last, 0.01f)
    }

    @Test fun manualExposureEasesToAsShotAndLiftIsBounded() {
        val b = VideoAutoBrightness()
        b.onReading(0, 9.0, 8.0)
        assertEquals(3.0f, b.frameEv(0, 8.0), 1e-4f)
        var ev = 3f
        for (i in 1..200) ev = b.frameEv(i, 8.0, active = false)
        assertEquals(0f, ev, 0.01f)
    }

    @Test fun noUsableReadingLeavesTheTakeAsShot() {
        val b = VideoAutoBrightness()
        b.onReading(0, Double.NaN, 8.0)
        assertEquals(0f, b.frameEv(0, 8.0), 0f)
    }

    @Test fun droppedFramesKeepTheirPlaceOnTheGrid() {
        var last = -1L
        for (i in longArrayOf(0, 1, 2, 5, 6)) {
            last = EncodedVideoRecorder.nextGridIndex(last, i * frame, 30)
            assertEquals(i, last)
        }
        // Two frames rounding to one slot still get distinct, increasing slots.
        assertEquals(7L, EncodedVideoRecorder.nextGridIndex(6, 6 * frame + 1_000_000, 30))
    }
}
