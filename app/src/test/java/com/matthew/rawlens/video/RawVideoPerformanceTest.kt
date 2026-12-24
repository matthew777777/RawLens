// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens
import org.junit.Assert.*
import org.junit.Test
class RawVideoPerformanceTest {
    @Test fun concurrencyStaysBoundedAndPreservesThirtyFpsDefaults() {
        assertEquals(3,RawVideoPerformance.workers(30,8))
        assertEquals(4,RawVideoPerformance.workers(60,8))
        assertEquals(3,RawVideoPerformance.workers(60,4))
        assertEquals(1,RawVideoPerformance.workers(60,1))
    }
    @Test fun denseGetsAFourthWorkerOnEightCorePhonesAtRecordingRates() {
        // Dense costs ~2x Live per frame: three workers saturated under
        // sustained load and dropped frames at 30 fps.
        assertEquals(4,RawVideoPerformance.workers(30,8,CrawWriter.CODEC_DENSE))
        assertEquals(4,RawVideoPerformance.workers(24,8,CrawWriter.CODEC_DENSE))
        assertEquals(3,RawVideoPerformance.workers(30,8,CrawWriter.CODEC_LIVE))
        assertEquals(3,RawVideoPerformance.workers(30,8,CrawWriter.CODEC_LIVE_VL))
        // Bounded by the small-phone cap everywhere else.
        assertEquals(3,RawVideoPerformance.workers(30,4,CrawWriter.CODEC_DENSE))
        assertEquals(2,RawVideoPerformance.workers(30,2,CrawWriter.CODEC_DENSE))
        assertEquals(1,RawVideoPerformance.workers(30,1,CrawWriter.CODEC_DENSE))
    }
    @Test fun missingFramesFollowTheSensorsOwnPace() {
        val ms=1_000_000L
        assertEquals(0,RawVideoPerformance.missingFrames(33*ms,30,0))
        assertEquals(0,RawVideoPerformance.missingFrames(45*ms,30,0))
        assertEquals(1,RawVideoPerformance.missingFrames(66_660_000L,30,33_330_000L))
        assertEquals(11,RawVideoPerformance.missingFrames(400*ms,30,0))
        assertEquals("long exposure",0,RawVideoPerformance.missingFrames(66*ms,30,66*ms))
        assertEquals(0,RawVideoPerformance.missingFrames(-5*ms,30,0))
    }
    @Test fun medianIntervalIgnoresSingleSensorGaps() {
        val ms = 1_000_000L
        // 89 intervals at 30 fps cadence with one doubled (omitted frame): the
        // HUD must still read ~30 fps, where an EMA dipped to ~27 fps.
        val intervals = LongArray(89) { 33_333_333L }.also { it[40] = 66_666_666L }
        val median = RawVideoPerformance.medianNs(intervals, intervals.size)
        assertEquals(33_333_333.0, median, 0.0)
        assertEquals(30.0, 1e9 / median, 0.01)
        // Sustained slowdown registers once it is the majority of the window.
        val slow = LongArray(89) { 50_000_000L }
        assertEquals(20.0, 1e9 / RawVideoPerformance.medianNs(slow, slow.size), 0.01)
        assertEquals(0.0, RawVideoPerformance.medianNs(LongArray(4), 0), 0.0)
        // Even counts average the two middle values (unsorted input is fine).
        assertEquals(15_000_000.0, RawVideoPerformance.medianNs(longArrayOf(20 * ms, 10 * ms), 2), 0.0)
    }
    @Test fun monitoringKeepsEveryOtherSixtyFpsImageDespiteSensorRounding() {
        var last=Long.MIN_VALUE
        val selected=(0..5).filter { i ->
            val stamp=i*16_665_000L
            RawVideoPerformance.offerPreview(last,stamp,60).also { if(it)last=stamp }
        }
        assertEquals(listOf(0,2,4),selected)
        assertTrue(RawVideoPerformance.offerPreview(0,16_665_000L,30))
    }
}
