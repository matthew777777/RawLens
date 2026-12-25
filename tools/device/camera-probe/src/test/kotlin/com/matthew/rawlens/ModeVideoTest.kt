// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModeVideoTest {
    private fun stamps(n: Int, fps: Int) = List(n) { 1_000_000_000L + it * 1_000_000_000L / fps }

    @Test fun countsLostFrames() {
        val good = ModeVideo.rate(stamps(150, 30), 30)
        assertEquals(150 to 0, good.frames to good.lost); assertEquals(30.0, good.fps, 0.01); assertTrue(good.steady(30))
        val holes = ModeVideo.rate(stamps(150, 30).filterIndexed { i, _ -> i % 10 != 5 }, 30)
        assertEquals(15, holes.lost); assertFalse(holes.steady(30))
        // 30 fps in a 60 fps session is not 60 fps video.
        val half = ModeVideo.rate(stamps(150, 30), 60)
        assertEquals(149, half.lost); assertFalse(half.steady(60))
        assertFalse(ModeVideo.rate(emptyList(), 30).steady(30))
    }

    @Test fun aRecordingWorksOnlyWhenEveryFrameIsInTheFile() {
        val rate = ModeVideo.rate(stamps(600, 30), 30)
        fun report(saved: Int = 600, whole: Boolean = true, error: String? = null) = ModeRecord.Report(saved, 9_000_000_000, 40.0, 20.0, 90.0, 0, 50, whole, error)
        fun works(r: ModeRecord.Report?, slow: ModeVideo.Rate? = rate) = ModeVideo.Recorded(rate, slow, r, null).works(30)
        assertTrue(works(report()))
        assertFalse(works(report(saved = 599))); assertFalse(works(report(whole = false))); assertFalse(works(report(error = "x"))); assertFalse(works(null))
        // Good on the whole, but slow at the end.
        val late = stamps(450, 30) + List(150) { 16_000_000_000L + it * 50_000_000L }
        assertEquals(20.0, ModeRecord.slowest(late, 30)!!.fps, 0.1); assertFalse(works(report(), ModeRecord.slowest(late, 30)))
    }

    @Test fun framesAreWrittenInOrderAndTheStorageIsRespected() {
        val order = ModeRecord.InOrder<String>()
        assertEquals(emptyList<String>(), order.add(1, "b")); assertEquals(listOf("a", "b"), order.add(0, "a")); assertEquals(listOf("c"), order.add(2, "c"))
        assertEquals(20, ModeRecord.seconds(100_000_000_000, 4000, 3000, 30))
        assertEquals(11, ModeRecord.seconds(10_000_000_000, 4000, 3000, 30)); assertEquals(0, ModeRecord.seconds(4_000_000_000, 4000, 3000, 30))
    }

    @Test fun asksOnlyForPreparedModes() {
        assertTrue(ModeVideo.prepared(3, 4)); assertTrue(ModeVideo.prepared(7, 8)); assertTrue(ModeVideo.prepared(5, 5))
        assertFalse(ModeVideo.prepared(1, 4)); assertFalse(ModeVideo.prepared(9, 5)); assertFalse(ModeVideo.prepared(null, 5))
    }

    @Test fun theShutterLeavesRoomForTheFrameRate() {
        val e = ModeVideo.fitting(ModeShot.Exposure(29_999_000, 1600), 60, 6400)
        assertTrue(e.ns < 1_000_000_000L / 60); assertTrue(e.iso in 3000..3100)
        assertTrue(ModeVideo.fitting(ModeShot.Exposure(29_999_000, 1600), 60, 1600).iso == 1600)
        assertTrue(ModeVideo.fitting(ModeShot.Exposure(5_000_000, 200), 60, 6400) == ModeShot.Exposure(5_000_000, 200))
        assertTrue(ModeVideo.WIDE30.first().let { it.fps == 30 && it.opened == 60 && "in a 60 fps session" in it.text })
    }

    @Test fun worksNeedsTheModeTheDepthAndTheRate() {
        val way = ModeVideo.FALLBACK; val rate = ModeVideo.rate(stamps(150, 30), 30)
        fun take(modes: List<String> = List(300) { "4" }, step: Int = 1, copied: ModeVideo.Rate = rate, error: String? = null) = ModeVideo.Take("3", modes, rate, copied, 5.0, 0,
            "", 4000, 3000, ModeShot.Stats(List(4) { ModeShot.Codes(64, 64, 900, 9000, 15408, 1.0) }, step), null, null, false, error)
        assertTrue(take().works(way))
        assertFalse(take(modes = List(300) { "3" }).works(way)); assertFalse(take(step = 16).works(way))
        assertFalse(take(copied = ModeVideo.rate(stamps(150, 20), 30)).works(way)); assertFalse(take(error = "camera error 4").works(way))
    }
}
