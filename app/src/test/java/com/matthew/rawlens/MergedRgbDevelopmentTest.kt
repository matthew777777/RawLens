// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Brightness of merged linear RGB (LK-R v2, MFSRv2 DNGs): one scene, one brightness, whatever the file's scale. */
class MergedRgbDevelopmentTest {
    private val w = 96
    private val h = 64
    private val capture = CaptureExposure(100.0, 0.01, 1.8)

    private fun scene(scale: Float): ByteBuffer {
        val b = ByteBuffer.allocateDirect(w * h * 12).order(ByteOrder.nativeOrder())
        for (i in 0 until w * h) for (c in 0..2) b.putFloat(i * 12 + c * 4, (0.02f + 0.5f * (i % w) / w) * scale)
        return b
    }

    private fun lift(rgb: ByteBuffer, gain: Double) =
        AdaptiveDevelopmentExposure.analyzeRgb(rgb, w, h, capture = capture, gain = gain)

    @Test fun baselineExposureIsMeteredNotAddedTwice() {
        val live = lift(scene(1f), 1.0)
        val file = lift(scene(0.25f), 4.0) // samples / 4, BaselineExposure +2 EV
        assertEquals(live.correctionEv, file.correctionEv, 1e-4)
        assertEquals(live.sceneEv100, file.sceneEv100, 1e-4)
        // The old route metered the scaled samples and then added the 2 EV on top.
        assertTrue(lift(scene(0.25f), 1.0).correctionEv > live.correctionEv + 0.5)
    }

    @Test fun offlineMergesFollowTheAutoExposureSwitch() {
        val on = BurstMergeRunner.Inputs(jpeg = JpegOutputSettings(adaptiveExposureAuto = true)).mergedRgbDevelopment()
        val off = BurstMergeRunner.Inputs(jpeg = JpegOutputSettings(adaptiveExposureAuto = false)).mergedRgbDevelopment()
        assertEquals(1f, on.adaptiveExposureStrength, 0f)
        assertEquals(0f, off.adaptiveExposureStrength, 0f)
    }
}
