// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class HgfWeightsTest {
    private fun estimate(a: Double, b: Double) = RawNoiseEstimate(a, b, 32, DoubleArray(0))

    @Test
    fun noEstimateRunsCleanWeightsWithoutNoiseInput() {
        val c = HgfWeights.choose(null, 1f)
        assertEquals(HgfWeights.CLEAN, c.assetDir)
        assertEquals(0f, c.noise[0], 0f); assertEquals(0f, c.noise[1], 0f)
    }

    @Test
    fun cleanShotKeepsCleanWeights() {
        assertEquals(HgfWeights.CLEAN, HgfWeights.choose(estimate(2e-6, 1e-8), 1f).assetDir)
    }

    @Test
    fun noisyShotTakesDenoiseWeights() {
        assertEquals(HgfWeights.NOISY, HgfWeights.choose(estimate(3e-4, 3e-6), 1f).assetDir)
    }

    @Test
    fun balanceGainScalesTheNetworkNoise() {
        val c = HgfWeights.choose(estimate(1e-4, 1e-6), .5f)
        assertEquals(5e-5f, c.noise[0], 1e-9f)   // g a
        assertEquals(2.5e-7f, c.noise[1], 1e-12f) // g^2 b
    }

    @Test
    fun noiseRemovalScalesTheNetworkNoiseAndTheChoice() {
        val c = HgfWeights.choose(estimate(1e-4, 1e-6), 1f, 4f)
        assertEquals(4e-4f, c.noise[0], 1e-9f)
        assertEquals(4e-6f, c.noise[1], 1e-11f)
        // Just below the noise where the sets are equal: stronger removal moves on to the denoising set.
        assertEquals(HgfWeights.CLEAN, HgfWeights.choose(estimate(4e-5, 4e-7), 1f).assetDir)
        assertEquals(HgfWeights.NOISY, HgfWeights.choose(estimate(4e-5, 4e-7), 1f, HgfNoise.Level.MEDIUM.scale).assetDir)
    }

    @Test
    fun noiseRemovalSettingSurvivesUnknownValues() {
        assertEquals(HgfNoise.Level.MEDIUM, HgfNoise.fromPreference(null))
        assertEquals(HgfNoise.Level.MEDIUM, HgfNoise.fromPreference("?"))
        for (l in HgfNoise.Level.entries) {
            assertEquals(l, HgfNoise.fromPreference(l.name))
            assertEquals(l.scale, HgfNoise.parseScale(l.scale.toString()), 0f)  // what the 200 MP worker reads back
        }
        assertEquals(1f, HgfNoise.parseScale("NaN"), 0f)
    }
}
