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

    /** One lamp in a dark scene: where it stands must not matter, nor whether the merge is RGB (LK-R, MFSRv2) or Bayer (HDR+). */
    @Test fun rgbAndBayerMergesGetTheSameExposure() {
        val w = 4096
        val h = 768
        for (lamp in listOf(500, 768, 1900)) {
            fun level(x: Int, y: Int) = if (x in lamp until lamp + 60 && y in 300 until 360) 1f else 0.002f + 0.002f * y / h
            val rgb = ByteBuffer.allocateDirect(w * h * 12).order(ByteOrder.nativeOrder())
            for (i in 0 until w * h) {
                val v = level(i % w, i / w)
                for (c in 0..2) rgb.putFloat(i * 12 + c * 4, if (v == 1f) 1.9f else v) // rebuilt highlight
            }
            val bayer = UnpackedRawCfa(w, h, BayerPattern.RGGB, FloatArray(w * h) { level(it % w, it / w) }, RawCrop(0, 0, w, h))
            assertEquals(AdaptiveDevelopmentExposure.analyze(bayer, capture = capture).correctionEv,
                AdaptiveDevelopmentExposure.analyzeRgb(rgb, w, h, capture = capture, ceiling = 1f).correctionEv, 1e-6)
        }
    }

    @Test fun offlineMergesFollowTheAutoExposureSwitch() {
        val on = BurstMergeRunner.Inputs(jpeg = JpegOutputSettings(adaptiveExposureAuto = true)).mergedRgbDevelopment()
        val off = BurstMergeRunner.Inputs(jpeg = JpegOutputSettings(adaptiveExposureAuto = false)).mergedRgbDevelopment()
        assertEquals(1f, on.adaptiveExposureStrength, 0f)
        assertEquals(0f, off.adaptiveExposureStrength, 0f)
    }
}
