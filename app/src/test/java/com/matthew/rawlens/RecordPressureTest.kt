// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import com.matthew.rawlens.RecordPressure.Level
import org.junit.Assert.assertEquals
import org.junit.Test

class RecordPressureTest {
    @Test fun keepingUpNeverTouchesTheMonitor() {
        val p = RecordPressure()
        for (t in 0L..10_000L step 33) p.onBacklog(if (t % 330 == 0L) 2 else 1, t)
        assertEquals(Level.NORMAL, p.level)
        assertEquals(0, p.episodes)
    }

    @Test fun growingQueueSlowsThenCalmReturnsStepByStep() {
        val p = RecordPressure()
        p.onBacklog(3, 0); assertEquals(Level.LIGHT, p.level)
        p.onBacklog(5, 33); assertEquals(Level.HEAVY, p.level)
        p.onBacklog(1, 100)
        p.onBacklog(1, 1_099); assertEquals(Level.HEAVY, p.level)
        p.onBacklog(1, 1_100); assertEquals(Level.LIGHT, p.level)
        p.onBacklog(1, 2_100); assertEquals(Level.NORMAL, p.level)
        assertEquals(1, p.episodes)
    }

    @Test fun aSecondStallRestartsTheCalmClock() {
        val p = RecordPressure()
        p.onBacklog(3, 0)
        p.onBacklog(1, 100)
        p.onBacklog(2, 900)
        p.onBacklog(1, 1_000)
        p.onBacklog(1, 1_900); assertEquals(Level.LIGHT, p.level)
        p.onBacklog(1, 2_000); assertEquals(Level.NORMAL, p.level)
    }

    @Test fun permanentOverloadDoesNotKeepThePreviewStarved() {
        val p = RecordPressure()
        for (t in 0L..30_000L step 100) p.onBacklog(6, t)
        assertEquals(Level.LIGHT, p.level)
        // Heavy is available again only after the queue has been calm.
        for (t in 30_100L..31_200L step 100) p.onBacklog(1, t)
        assertEquals(Level.NORMAL, p.level)
        p.onBacklog(6, 31_300); assertEquals(Level.HEAVY, p.level)
    }

    @Test fun deepReaderOnlyWithMemoryToSpare() {
        val frame = 25_000_000L
        assertEquals(12, RecordPressure.readerImages(60, frame, 0, true))
        assertEquals(12, RecordPressure.readerImages(30, frame, 400_000_000, false))
        assertEquals(8, RecordPressure.readerImages(30, frame, 399_000_000, false))
        assertEquals(8, RecordPressure.readerImages(30, frame, 4_000_000_000, true))
        assertEquals(6, RecordPressure.queueDepth(8))
        assertEquals(10, RecordPressure.queueDepth(12))
    }
}
