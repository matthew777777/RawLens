// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EncodedVideoRecorderTest {
    @Test
    fun relativeUsRebasesToRecordingStart() {
        assertEquals(0L, EncodedVideoRecorder.relativeUs(1_000_000_000L, 1_000_000_000L))
        assertEquals(33_333L, EncodedVideoRecorder.relativeUs(1_033_333_000L, 1_000_000_000L))
    }

    @Test
    fun constantPtsUsStartsAtZeroOnIdealGrid() {
        assertEquals(0L, EncodedVideoRecorder.constantPtsUs(0, 30))
        assertEquals(33_333L, EncodedVideoRecorder.constantPtsUs(1, 30))
        assertEquals(66_666L, EncodedVideoRecorder.constantPtsUs(2, 30))
        assertEquals(0L, EncodedVideoRecorder.constantPtsUs(0, 24))
        assertEquals(41_666L, EncodedVideoRecorder.constantPtsUs(1, 24))
    }

    @Test
    fun constantPtsUsGapsAreUniformWithinOneMicrosecond() {
        // CFR pin: every consecutive gap is floor/ceil of the period —
        // no sensor jitter, no drift over a 10-minute take.
        for (fps in intArrayOf(24, 30)) {
            var prev = EncodedVideoRecorder.constantPtsUs(0, fps)
            for (i in 1L..fps * 600L) {
                val cur = EncodedVideoRecorder.constantPtsUs(i, fps)
                val gap = cur - prev
                assertTrue("fps=$fps i=$i gap=$gap", gap == 1_000_000L / fps || gap == 1_000_000L / fps + 1)
                prev = cur
            }
            // Drift-free: frame fps*N lands exactly on second N.
            assertEquals(600_000_000L, EncodedVideoRecorder.constantPtsUs(fps * 600L, fps))
        }
    }

    @Test
    fun constantPtsUsRejectsBadInput() {
        try {
            EncodedVideoRecorder.constantPtsUs(0, 0)
            assertTrue("fps=0 must throw", false)
        } catch (_: IllegalArgumentException) {}
        try {
            EncodedVideoRecorder.constantPtsUs(-1, 30)
            assertTrue("frameIndex=-1 must throw", false)
        } catch (_: IllegalArgumentException) {}
    }

    @Test
    fun wbGainsFallbackMatchesProbe() {
        assertArrayEquals(
            VfVideoGrade.PROBE_GAINS, EncodedVideoRecorder.wbGains(null), 0f
        )
    }

    @Test
    fun ccmFallbackIsIdentity() {
        assertArrayEquals(
            VfVideoGrade.IDENTITY_CCM, EncodedVideoRecorder.ccmMatrix(null, null), 0f
        )
    }

    @Test
    fun ccmPrefersStaticBakeOverIdentity() {
        val baked = floatArrayOf(
            1.5f, -0.4f, -0.1f,
            -0.3f, 1.2f, 0.1f,
            0.0f, -0.2f, 1.2f
        )
        val got = EncodedVideoRecorder.ccmMatrix(null, baked)
        assertArrayEquals(baked, got, 0f)
        // Defensive copy: mutating the result must not poison the cache.
        got[0] = 99f
        assertEquals(1.5f, baked[0], 0f)
    }

    @Test
    fun aacBitratePrefersQualityOverSize() {
        assertEquals(128_000, AacAudioEncoder.bitrateFor(2))
        assertEquals(64_000, AacAudioEncoder.bitrateFor(1))
    }

    @Test
    fun packShadingPacksDimsAndGains() {
        val gains = FloatArray(2 * 2 * 4) { 1f }
        val packed = EncodedVideoRecorder.packShading(2, 2, 0, 0, 960, 540, gains)
        assertTrue(packed != null)
        assertArrayEquals(intArrayOf(2, 2, 0, 0, 960, 540), packed!!.first)
        assertArrayEquals(ShortArray(2 * 2 * 4) { 0x3C00.toShort() }, packed.second)
    }

    @Test
    fun floatToHalfBitsPinsKnownValues() {
        assertEquals(0x3C00.toShort(), EncodedVideoRecorder.floatToHalfBits(1f))
        assertEquals(0x4000.toShort(), EncodedVideoRecorder.floatToHalfBits(2f))
        assertEquals(0x3800.toShort(), EncodedVideoRecorder.floatToHalfBits(0.5f))
        assertEquals(0x3E00.toShort(), EncodedVideoRecorder.floatToHalfBits(1.5f))
        assertEquals(0x4200.toShort(), EncodedVideoRecorder.floatToHalfBits(3f))
        assertEquals(0x4400.toShort(), EncodedVideoRecorder.floatToHalfBits(4f))
        assertEquals(0x0000.toShort(), EncodedVideoRecorder.floatToHalfBits(0f))
        assertEquals(0x7C00.toShort(), EncodedVideoRecorder.floatToHalfBits(Float.POSITIVE_INFINITY))
        // Round-to-nearest-even on ties: halfway between 1.0 (0x3C00) and
        // 1.0009765625 (0x3C01) rounds to even (0x3C00).
        assertEquals(0x3C00.toShort(), EncodedVideoRecorder.floatToHalfBits(1.00048828125f))
    }

    @Test
    fun packShadingRejectsBadShapes() {
        val gains = FloatArray(2 * 2 * 4) { 1f }
        // Zero/negative dims.
        assertEquals(null, EncodedVideoRecorder.packShading(0, 2, 0, 0, 960, 540, gains))
        assertEquals(null, EncodedVideoRecorder.packShading(2, -1, 0, 0, 960, 540, gains))
        // Over the native SSBO cap (mirrors kShadeMaxCells).
        assertEquals(null, EncodedVideoRecorder.packShading(65, 2, 0, 0, 960, 540, gains))
        // Gain count must be rows*cols*4.
        assertEquals(null, EncodedVideoRecorder.packShading(2, 2, 0, 0, 960, 540, FloatArray(15) { 1f }))
        // Empty active rect.
        assertEquals(null, EncodedVideoRecorder.packShading(2, 2, 0, 0, 0, 540, gains))
        assertEquals(null, EncodedVideoRecorder.packShading(2, 2, 10, 10, 5, 540, gains))
    }

    @Test
    fun packShadingRejectsBadContent() {
        // Camera2 gains are finite and >= 1 (LensShadingModel rules).
        assertEquals(null, EncodedVideoRecorder.packShading(1, 1, 0, 0, 64, 64, floatArrayOf(1f, 1f, 0.5f, 1f)))
        assertEquals(null, EncodedVideoRecorder.packShading(1, 1, 0, 0, 64, 64, floatArrayOf(1f, Float.NaN, 1f, 1f)))
        assertEquals(null, EncodedVideoRecorder.packShading(1, 1, 0, 0, 64, 64, floatArrayOf(1f, 1f, 1f, Float.POSITIVE_INFINITY)))
    }

    @Test
    fun muxedFpsIsZeroUntilTwoSamples() {
        assertEquals(0f, EncodedVideoRecorder.muxedFps(0, 0L, 8_000_000_000L), 0f)
        assertEquals(0f, EncodedVideoRecorder.muxedFps(5, 0L, 8_000_000_000L), 0f)
        // A single sample spans no interval yet (no divide-by-near-zero spike).
        assertEquals(0f, EncodedVideoRecorder.muxedFps(1, 1_500_000_000L, 1_533_333_000L), 0f)
        assertEquals(0f, EncodedVideoRecorder.muxedFps(2, 1_500_000_000L, 1_500_000_000L), 0f)
    }

    @Test
    fun muxedFpsPinsThirtyFpsTake() {
        // Device-observed open-gate take: 194 samples over 6.4667s of muxed output.
        val fps = EncodedVideoRecorder.muxedFps(194, 1_500_000_000L, 1_500_000_000L + 6_466_700_000L)
        assertEquals(30.0f, fps, 0.05f)
    }

    @Test
    fun windowedMuxedFpsTracksTrailingRateNotCumulativeAverage() {
        val window = 3_000_000_000L
        // Steady 30 fps muxing for 10 s, evaluated at t=10s: trailing window reads 30.
        val steady = LongArray(300) { i -> 33_333_333L * i }
        val now = 33_333_333L * 299
        val fps = EncodedVideoRecorder.windowedMuxedFps(steady, steady.size, now, window)
        assertEquals(30.0f, fps, 0.05f)
        // Sustained drop to 20 fps for the last 3 s (after 7 s at 30): the window
        // reads ~20, where the cumulative average still reads ~27.
        val stepped = LongArray(293) { i ->
            if (i < 210) 33_333_333L * i else 33_333_333L * 209 + 50_000_000L * (i - 209)
        }
        val steppedNow = stepped[stepped.lastIndex]
        val steppedFps = EncodedVideoRecorder.windowedMuxedFps(stepped, stepped.size, steppedNow, window)
        assertEquals(20.0f, steppedFps, 0.05f)
        // A mux stall longer than the window decays to zero, not a frozen 30.
        assertEquals(0f, EncodedVideoRecorder.windowedMuxedFps(steady, steady.size, now + window + 1, window), 0f)
        // Fewer than two samples in the window: no rate yet.
        assertEquals(0f, EncodedVideoRecorder.windowedMuxedFps(steady, 1, now, window), 0f)
        assertEquals(0f, EncodedVideoRecorder.windowedMuxedFps(steady, 0, now, window), 0f)
    }

    @Test
    fun muxedFpsExcludesStartupDeadTime() {
        // Same take on an 8s wall clock: naive samples/wall reads 194/8 = 24.3fps;
        // anchored at the first muxed sample it reads the true muxed rate.
        val fps = EncodedVideoRecorder.muxedFps(194, 1_533_300_000L, 8_000_000_000L)
        assertEquals(30.0f, fps, 0.05f)
    }
}
