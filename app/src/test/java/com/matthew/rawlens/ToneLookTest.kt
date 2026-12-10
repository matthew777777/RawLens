// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ToneLookTest {
    @Test fun sigmoidAtContrast15EqualsDarktableDefaults() {
        // darktable 5.6: contrast 1.5, skew 0, white 100 %, black 0.0152 %. Ours differs only in contrast (1.6).
        assertEquals(1.6f, ToneLookSettings().sigmoidContrast, 0f)
        val p = SigmoidDisplayTransform.Params.of(ToneLookSettings(sigmoidContrast = 1.5f))
        assertEquals(1f, p.magnitude, 0f)
        assertEquals(1.5f, p.filmPower, 1e-4f)
        assertEquals(1f, p.paperPower, 1e-6f)
        assertEquals(0.0014263709f, p.filmFog, 1e-7f)
        assertEquals(0.35435542f, p.paperExposure, 1e-5f)
        // Middle grey maps to itself.
        assertEquals(0.1845f, SigmoidDisplayTransform.curve(0.1845f, p), 2e-4f)
    }

    @Test fun skewKeepsGreySlopeAndTargetsHoldEnds() {
        for (skew in floatArrayOf(-0.8f, 0f, 0.8f)) {
            val p = SigmoidDisplayTransform.Params.of(ToneLookSettings(sigmoidSkew = skew, sigmoidWhite = .9f))
            assertTrue(SigmoidDisplayTransform.curve(1e6f, p) <= .9001f)
            var prev = -1f
            for (i in 0..2000) { val y = SigmoidDisplayTransform.curve(i / 100f, p); assertTrue(y >= prev); prev = y }
        }
    }

    @Test fun neutralAcesLookIsIdentity() {
        val rgb = floatArrayOf(.3f, .12f, .05f)
        for (m in listOf(PhotoToneMapper.ACES_2)) {
            val out = ToneLook.pre(rgb, JpegOutputSettings(toneMapper = m))
            for (c in 0..2) assertEquals(rgb[c], out[c], 1e-5f)
        }
    }

    @Test fun smallClippedSunDoesNotVetoTheLift() {
        // Dim daylight frame with 3 % clipped sun: the clipped tail must not hold the frame dark.
        val capture = CaptureExposure(50.0, 1.0 / 2000, 1.8)
        fun ev(sun: Boolean) = AdaptiveDevelopmentExposure.analyze(
            UnpackedRawCfa(64, 64, BayerPattern.RGGB,
                FloatArray(4096) { if (sun && it >= 3970) 1.0f else 0.02f + 0.01f * ((it * 7) % 13) / 13f },
                RawCrop(0, 0, 64, 64)),
            capture = capture
        ).correctionEv
        val withSun = ev(true)
        val without = ev(false)
        assertTrue("sun $withSun vs none $without", withSun > without - 0.5)
    }
}
