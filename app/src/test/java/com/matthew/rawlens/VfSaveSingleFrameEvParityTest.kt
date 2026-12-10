// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Random
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * WYSIWYG: the RAW viewfinder's coarse preview EV ([VfGpuImport.estimatePreviewCorrectionEv],
 * ~4k sites) must land where the still develop's dense meter ([AdaptiveDevelopmentExposure.analyzeRaw],
 * ~65k sites) lands, for day, clipped-lamp and noisy night frames with the same capture EV100.
 */
class VfSaveSingleFrameEvParityTest {
    private val size = 512
    private val black = 64f
    private val white = 1023f

    /** Dim mids + [clipFraction] of fully clipped photosites, Poisson-Gaussian noise of [sigmaRead]. */
    private fun frame(mid: Float, clipFraction: Float, gain: Float, sigmaRead: Float, seed: Long = 7): ByteBuffer {
        val rng = Random(seed)
        val buf = ByteBuffer.allocate(size * size * 2).order(ByteOrder.nativeOrder())
        for (y in 0 until size) for (x in 0 until size) {
            val clipped = ((x / 16) * 31 + (y / 16) * 17) % 1000 < clipFraction * 1000
            val base = if (clipped) 1.2f else mid * (0.6f + 0.8f * x / size)
            val sigma = sqrt(gain * base.coerceAtMost(1f) + sigmaRead * sigmaRead)
            val v = (base + sigma * rng.nextGaussian().toFloat()).coerceIn(0f, 1f)
            buf.putShort((y * size + x) * 2, (black + v * (white - black)).toInt().toShort())
        }
        return buf
    }

    private fun save(buf: ByteBuffer, tuning: AdaptiveExposureTuning, iso: Double) = AdaptiveDevelopmentExposure.analyzeRaw(
        buf, RawPlaneLayout(size, size, size * 2, 2),
        RawNormalization(BayerPattern.RGGB, List(4) { black }, white),
        RawCrop(0, 0, size, size), null, AdaptiveDevelopmentExposure.workspace(), tuning,
        CaptureExposure(iso, 1.0 / 30, 1.8)
    ).correctionEv

    private fun vf(buf: ByteBuffer, tuning: AdaptiveExposureTuning, iso: Double) =
        VfGpuImport.estimatePreviewCorrectionEv(
            buf, size * 2, 2, 0, 0, size / 2, size / 2, 2,
            FloatArray(4) { black }, white, AdaptiveDevelopmentExposure.workspace(),
            tuning = tuning, ev100 = CaptureExposure(iso, 1.0 / 30, 1.8).ev100
        )

    private val tuning = AdaptiveExposureTuning().bounded()

    private fun check(buf: ByteBuffer, iso: Double) {
        val photo = save(buf, tuning, iso)
        val preview = vf(buf, tuning, iso)
        assertTrue("VF $preview vs photo $photo", abs(preview - photo) < GATE_EV)
    }

    @Test fun clippedLampsMeterLikeThePhoto() =
        check(frame(mid = 0.05f, clipFraction = 0.03f, gain = 1e-4f, sigmaRead = 1e-3f), 400.0)

    @Test fun noisyNightMetersLikeThePhoto() =
        check(frame(mid = 0.012f, clipFraction = 0.02f, gain = 2e-3f, sigmaRead = 6e-3f, seed = 11), 6400.0)

    @Test fun cleanDayMetersLikeThePhoto() =
        check(frame(mid = 0.12f, clipFraction = 0f, gain = 1e-5f, sigmaRead = 5e-4f, seed = 3), 50.0)

    private companion object {
        /** Coarse 4k-site grid vs dense 65k-site meter. */
        const val GATE_EV = 0.2
    }
}
