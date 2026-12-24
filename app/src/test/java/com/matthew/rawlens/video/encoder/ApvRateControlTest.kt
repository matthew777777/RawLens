// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.pow

class ApvRateControlTest {
    // 4K at the High preset: 3.7 bpp -> ~3.84 MB per frame
    private val budget = ApvRateControl.budget(3.7, 3840, 2160)

    /** Simulated encoder: bytes = c * 2^(-qp / perDoubling). */
    private fun size(c: Double, qp: Int, perDoubling: Double = 6.0) = (c * 2.0.pow(-qp / perDoubling)).toInt()

    @Test fun budgetIsBitsPerPixelPerFrame() {
        assertEquals(3_836_160L, budget)
    }

    @Test fun contentUnderBudgetKeepsPresetQp() {
        val rc = ApvRateControl(20, budget)
        val c = 2.4e6 * 2.0.pow(20 / 6.0)  // real 4K photo: 2.4 MB at QP 20
        repeat(30) { rc.onFrame(rc.nextQp(), size(c, rc.nextQp())) }
        assertEquals(20, rc.nextQp())
    }

    @Test fun noiseIsCappedAfterOneFrame() {
        val rc = ApvRateControl(20, budget)
        val c = 10.7e6 * 2.0.pow(20 / 6.0)  // 4K +-64 noise: 10.7 MB at QP 20
        rc.onFrame(20, size(c, 20))
        val q = rc.nextQp()
        assertTrue("qp $q", q > 20)
        repeat(30) {
            val n = size(c, rc.nextQp())
            assertTrue("frame $it: $n > $budget", n <= budget)
            rc.onFrame(rc.nextQp(), n)
        }
        // stable, not oscillating
        val settled = rc.nextQp()
        repeat(10) { rc.onFrame(rc.nextQp(), size(c, rc.nextQp())); assertEquals(settled, rc.nextQp()) }
    }

    @Test fun modelMismatchStillConvergesUnderBudget() {
        // real bits fall more slowly with QP than the model assumes
        val rc = ApvRateControl(20, budget)
        val c = 10.7e6 * 2.0.pow(20 / 8.0)
        repeat(6) { rc.onFrame(rc.nextQp(), size(c, rc.nextQp(), 8.0)) }
        repeat(20) {
            val n = size(c, rc.nextQp(), 8.0)
            assertTrue("frame $it: $n > $budget", n <= budget)
            rc.onFrame(rc.nextQp(), n)
        }
    }

    @Test fun qpComesBackDownOneStepPerFrameWhenSceneEases() {
        val rc = ApvRateControl(20, budget)
        val noisy = 10.7e6 * 2.0.pow(20 / 6.0)
        repeat(5) { rc.onFrame(rc.nextQp(), size(noisy, rc.nextQp())) }
        val high = rc.nextQp()
        val easy = 1.0e6 * 2.0.pow(20 / 6.0)
        var prev = high
        while (rc.nextQp() > 20) {
            rc.onFrame(rc.nextQp(), size(easy, rc.nextQp()))
            assertTrue(rc.nextQp() >= prev - 1)
            prev = rc.nextQp()
        }
        assertEquals(20, rc.nextQp())
    }

    @Test fun qpNeverLeavesRange() {
        val rc = ApvRateControl(14, 1000)
        repeat(5) { rc.onFrame(rc.nextQp(), 50_000_000) }
        assertEquals(ApvRateControl.MAX_QP, rc.nextQp())
        val rc2 = ApvRateControl(14, budget)
        repeat(5) { rc2.onFrame(rc2.nextQp(), 10) }
        assertEquals(14, rc2.nextQp())
    }

    /** 4K30, two encodes in flight: 66.7 ms per encode. ms = work at QP 20, falling 6 % per QP. */
    private fun runPace(rc: ApvRateControl, msAtPreset: Double, frames: Int): Double {
        var ms = 0.0
        repeat(frames) {
            ms = msAtPreset * 0.94.pow(rc.nextQp() - 20)
            rc.onEncodeTime(ms.toFloat(), 0)
        }
        return ms
    }

    /** Frames offered at the camera's rate; [loss] = share lost at a given pace. Returns how many ran above the preset. */
    private class Take(val rc: ApvRateControl) {
        var lost = 0
        private var owed = 0.0
        fun run(offered: Int, ms: Float, loss: (Int) -> Double): Int {
            var raised = 0
            repeat(offered) {
                if (rc.paceQp > 0) raised++
                owed += loss(rc.paceQp)
                if (owed >= 1.0) { owed -= 1.0; lost++ } else rc.onEncodeTime(ms, lost)
            }
            return raised
        }
    }
    private fun paced() = ApvRateControl(20, budget, frameMs = 66.7f)

    @Test fun enoughTimeNeverTouchesQp() {
        val rc = paced()
        runPace(rc, 45.0, 600)
        assertEquals(20, rc.nextQp())
    }

    @Test fun throttledEncoderGetsBackToRealTimeAndRecovers() {
        val rc = paced()
        val ms = runPace(rc, 75.0, 600)
        assertTrue("$ms ms", ms < 66.7)
        assertTrue("pace ${rc.paceQp}", rc.paceQp in 1..ApvRateControl.MAX_PACE)
        val held = rc.nextQp()  // settled: no hunting up and down
        repeat(200) { runPace(rc, 75.0, 1); assertEquals(held, rc.nextQp()) }
        runPace(rc, 30.0, 900)  // cooled down
        assertEquals(20, rc.nextQp())
    }

    @Test fun hopelessLoadKeepsPresetQuality() {
        val rc = paced()
        runPace(rc, 200.0, 600)
        assertEquals(20, rc.nextQp())
    }

    /** Lapis 4K30: a quarter of the frames lost, a little fewer at higher QP, encode time under the limit. */
    @Test fun givesUpAfterOneTrialWhenLowerQualityDoesNotSaveFrames() {
        val t = Take(paced())
        val raised = t.run(2700, 48f) { pace -> 0.27 - 0.01 * pace }
        assertTrue("$raised frames at lower quality", raised in 1..90)
        assertEquals(0, t.rc.paceQp)
    }

    @Test fun keepsLowerQualityWhenItSavesTheFrames() {
        val t = Take(paced())
        t.run(600, 48f) { pace -> if (pace >= 4) 0.0 else 0.15 }
        assertEquals(4, t.rc.paceQp)
    }

    @Test fun takesASecondStepOnlyWhenTheFirstHelped() {
        val t = Take(paced())
        t.run(600, 48f) { pace -> if (pace >= 8) 0.0 else if (pace >= 4) 0.10 else 0.30 }
        assertEquals(8, t.rc.paceQp)
    }

    @Test fun triesAgainAfterTheTakeRanClean() {
        val t = Take(paced())
        t.run(600, 48f) { 0.25 }
        assertEquals(0, t.rc.paceQp)
        t.run(600, 45f) { 0.0 }
        t.run(300, 48f) { pace -> if (pace >= 4) 0.0 else 0.15 }
        assertEquals(4, t.rc.paceQp)
    }

    @Test fun startUpLossesAreIgnored() {
        val t = Take(paced())
        t.run(40, 100f) { 0.5 }
        assertEquals(0, t.run(600, 40f) { 0.0 })
    }

    @Test fun paceAddsToTheSizeCap() {
        val rc = paced()
        rc.onFrame(20, 10_700_000)
        val sizeQp = rc.nextQp()
        repeat(2 * ApvRateControl.WINDOW) { rc.onEncodeTime(70f, 0) }
        assertEquals(sizeQp + ApvRateControl.PACE_UP, rc.nextQp())
    }
}
