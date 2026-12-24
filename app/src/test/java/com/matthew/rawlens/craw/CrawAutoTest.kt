// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CrawAutoTest {
    @Test fun storedSpeedsMustBeCompleteAndPositive() {
        assertArrayEquals(doubleArrayOf(3.0, 1500.0, 5.0, 700.5), CrawAuto.parse("3.0,1500.0,5.0,700.5"), 0.0)
        for (bad in listOf(null, "", "3", "3,x", "3,1500,5", "3,0", "3,NaN")) assertNull(bad, CrawAuto.parse(bad))
    }

    @Test fun keepsTheBestRecentSpeedPerCodec() {
        assertNull(CrawAuto.fastest(emptyList()))
        val history = CrawAuto.parseHistory("5,507,3,1718;broken;3,1118,5,749")
        assertEquals(2, history.size)
        assertArrayEquals(doubleArrayOf(3.0, 1718.0, 5.0, 749.0), CrawAuto.fastest(history), 0.0)
        assertArrayEquals(doubleArrayOf(3.0, 1118.0, 5.0, 749.0), CrawAuto.fastest(history.takeLast(1)), 0.0)
        assertEquals(0, CrawAuto.parseHistory(null).size)
    }

    private class Take {
        val guard = CrawAuto.QueueGuard(high = 3, maxEncodeMs = 93f)
        fun encoded(codec: Int, ms: Float, frames: Int = 1) = repeat(frames) { guard.encoded(codec, 5, ms) }
        fun at(seconds: Double, waiting: Int) = guard.codec(preferred = 5, fastest = 3, waiting, (seconds * 1000).toLong())
    }

    @Test fun guardFallsBackUntilTheQueueDrainsAndTheHoldEnds() = with(Take()) {
        assertEquals(5, at(0.0, 0))
        assertEquals(5, at(1.0, 2))
        assertEquals(3, at(2.0, 3))
        assertEquals("drained, still held", 3, at(2.5, 0))
        assertEquals("held long enough, not drained", 3, at(3.1, 2))
        assertEquals(5, at(3.2, 1))
    }

    @Test fun guardHoldsLongerEachTimeAndForgetsAfterACalmStretch() = with(Take()) {
        assertEquals(3, at(0.0, 3))
        assertEquals(5, at(1.0, 0))
        assertEquals(3, at(2.0, 3))
        assertEquals("second time: 2 s", 3, at(3.5, 0))
        assertEquals(5, at(4.0, 0))
        assertEquals("calm for 30 s", 5, at(34.0, 0))
        assertEquals(3, at(40.0, 3))
        assertEquals("first hold again", 5, at(41.0, 0))
    }

    @Test fun slowEncodingFallsBackBeforeTheQueueFills() = with(Take()) {
        encoded(5, 105f, frames = 14)
        assertEquals("too few frames to judge", 5, at(0.4, 0))
        encoded(5, 105f)
        assertEquals(3, at(0.5, 0))
        encoded(3, 105f, frames = 30)
        assertEquals("only Dense times count", 5, at(1.5, 0))
        encoded(5, 105f, frames = 15)
        assertEquals(3, at(2.0, 0))
        assertEquals("second time: 2 s", 3, at(3.5, 0))
    }

    @Test fun shortPeaksKeepDense() = with(Take()) {
        encoded(5, 75f, frames = 30)
        encoded(5, 195f, frames = 2)
        assertEquals(5, at(1.0, 0))
    }

    @Test fun aPhoneThatIsTooSlowEndsUpOnTheFastCodec() = with(Take()) {
        // Dense fills the queue within a second whenever it is tried.
        var waiting = 0
        val codecs = (0 until 600).map { i ->
            at(i / 5.0, waiting).also { waiting = if (it == 5) waiting + 1 else 0 }
        }
        assertEquals(true, codecs.takeLast(300).count { it == 5 } <= 9)
    }
}
