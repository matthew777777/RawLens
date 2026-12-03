// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class LkrHdrDecisionTest {
    private val tile = 0.015   // one 424 px tile of a 4080 x 3060 frame
    private fun noise(a: Double, b: Double) = RawNoiseEstimate(a, b, 16, DoubleArray(0))
    private fun stats(clip: Double, median: Double = 0.2, p10: Double = 0.05, n: RawNoiseEstimate? = noise(2e-5, 1e-7)) =
        LkrHdrDecision.Stats(clip, median, p10, n)

    @Test fun offNeverBrackets() {
        assertFalse(LkrHdrDecision.decide(LkrHdrMode.OFF, stats(0.5), tile, true, 8).any)
    }

    @Test fun onAlwaysBracketsAndKeepsTotal() {
        val p = LkrHdrDecision.decide(LkrHdrMode.ON, null, tile, true, 8)
        assertArrayEquals(floatArrayOf(-3f, -6f, 1.5f), p.evs, 0f)
        assertArrayEquals(floatArrayOf(-3f, -6f), LkrHdrDecision.decide(LkrHdrMode.ON, null, tile, false, 8).evs, 0f)
    }

    @Test fun autoShortFramesForAnyClippedPlateauIncludingLamps() {
        assertFalse(LkrHdrDecision.decide(LkrHdrMode.AUTO, stats(0.0), tile, false, 8).any)
        // A lamp far smaller than one merge tile still gets the short frames.
        assertArrayEquals(floatArrayOf(-3f, -6f),
            LkrHdrDecision.decide(LkrHdrMode.AUTO, stats(tile / 100), tile, false, 8).evs, 0f)
    }

    private fun raw16(w: Int, h: Int, fill: (Int, Int) -> Int): RawImageView {
        val buf = java.nio.ByteBuffer.allocateDirect(w * h * 2).order(java.nio.ByteOrder.nativeOrder())
        for (y in 0 until h) for (x in 0 until w) buf.putShort(fill(x, y).toShort())
        buf.rewind()
        return RawImageView(w, h, android.graphics.ImageFormat.RAW_SENSOR, 0L, null, buf, w * 2, 2, 1)
    }

    @Test fun measureFindsSmallClippedLampButNotATiedMaximum() {
        val black = floatArrayOf(64f, 64f, 64f, 64f)
        // Noisy smooth scene (a bright blob) with a small block at the clip (a lamp, ~0.4 % of the frame).
        fun scene(x: Int, y: Int): Int {
            val r2 = ((x - 300) * (x - 300) + (y - 260) * (y - 260)).toDouble()
            val n = ((x * 73856093 xor y * 19349663) ushr 7 and 15) - 8   // +-8 codes
            return (64 + 120 + 500 * kotlin.math.exp(-r2 / 20000.0) + n).toInt()
        }
        val lamp = raw16(512, 512) { x, y -> if (x in 100..131 && y in 100..131) 1023 else scene(x, y) }
        val s = LkrHdrDecision.measure(lamp, black, 1023f)!!
        assertTrue(s.clippedFraction > 0.0)
        // Same scene without the lamp: its maximum (noise on the blob's top) is no clip.
        val plain = raw16(512, 512) { x, y -> scene(x, y) }
        assertEquals(0.0, LkrHdrDecision.measure(plain, black, 1023f)!!.clippedFraction, 0.0)
    }

    @Test fun autoLongFrameWhenShadowsAreReadNoiseLimited() {
        // b > a * p10: read noise dominates the shadows.
        val readLimited = stats(0.0, median = 0.1, p10 = 0.001, n = noise(2e-5, 1e-6))
        assertArrayEquals(floatArrayOf(1.5f), LkrHdrDecision.decide(LkrHdrMode.AUTO, readLimited, tile, true, 8).evs, 0f)
        // Shot noise dominates: more frames are as good as a longer one.
        val shotLimited = stats(0.0, median = 0.1, p10 = 0.05, n = noise(2e-5, 1e-7))
        assertFalse(LkrHdrDecision.decide(LkrHdrMode.AUTO, shotLimited, tile, true, 8).any)
        // The long frame would clip more than half the scene.
        val bright = stats(0.0, median = 0.6, p10 = 0.001, n = noise(2e-5, 1e-6))
        assertFalse(LkrHdrDecision.decide(LkrHdrMode.AUTO, bright, tile, true, 8).any)
        // Over the hand-shake cap.
        assertFalse(LkrHdrDecision.decide(LkrHdrMode.AUTO, readLimited, tile, false, 8).any)
    }

    @Test fun keepsTwoZeroEvFrames() {
        assertArrayEquals(floatArrayOf(-3f), LkrHdrDecision.decide(LkrHdrMode.ON, null, tile, true, 3).evs, 0f)
        assertFalse(LkrHdrDecision.decide(LkrHdrMode.ON, null, tile, true, 2).any)
    }

    @Test fun bracketDetectionIgnoresHalRounding() {
        assertFalse(LkrMerge.isBracket(floatArrayOf(1f, 1.02f, 0.99f)))
        assertTrue(LkrMerge.isBracket(floatArrayOf(1f, 1f, 0.25f)))
        assertFalse(LkrMerge.isBracket(floatArrayOf(1f)))
    }
}
