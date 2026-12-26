// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StuckExposureTest {
    /** Looks of a session at one exposure until it is called stuck, 0 = never in 10 s. */
    private fun looks(iso: Int, nanos: Long, clipped: Float, mean: Float, lowest: Int = 50, moveAtMs: Long = -1, holdAtMs: Long = -1): Int {
        val s = StuckExposure().apply { start(true) }
        var n = 0
        for (ms in 0L..10_000L step 33L) {
            if (ms / 33 == holdAtMs / 33 && holdAtMs >= 0) s.again()
            s.onResult(if (moveAtMs in 0..ms) iso + 1 else iso, nanos, ms)
            if (!s.due(ms)) continue
            s.looking(ms); n++
            if (s.onLook(clipped, mean, iso, nanos, lowest)) return n
        }
        return 0
    }

    @Test fun theWhiteAndTheBlackPhoneAreFound() {
        assertEquals("vivo X100 Ultra, 9999 us at ISO 1305", 3, looks(1305, 9_999_000, 0.97f, 0.99f))
        assertEquals("Sharp, 269 us at ISO 50", 3, looks(50, 269_000, 0f, 0.004f))
    }

    @Test fun workingExposuresAreLeftAlone() {
        assertEquals("a normal still scene", 0, looks(100, 10_000_000, 0.02f, 0.18f))
        assertEquals("it moves", 0, looks(1305, 9_999_000, 0.97f, 0.99f, moveAtMs = 900))
        assertEquals("a dark room", 0, looks(1600, 33_000_000, 0f, 0.002f))
        assertEquals("the sun at the shortest exposure", 0, looks(50, 100_000, 0.95f, 0.98f))
        assertEquals("a large bright window", 0, looks(50, 4_000_000, 0.6f, 0.7f))
    }

    /** X300 main camera with vivo's 50 MP permission: it moves, then stays at 66 us, ISO 50 and never says it is done. */
    @Test fun anExposureThatMovedAndNeverSettledIsFoundToo() {
        fun looks(settlesAtMs: Long): Int {
            val s = StuckExposure().apply { start(true) }
            var n = 0
            for (ms in 0L..10_000L step 33L) {
                val nanos = if (ms < 200) 10_000_000L else 66_000L
                s.onResult(50, nanos, ms, searching = ms < settlesAtMs)
                if (!s.due(ms)) continue
                s.looking(ms); n++
                if (s.onLook(0f, 0.002f, 50, nanos, 50)) return n
            }
            return 0
        }
        assertEquals(3, looks(Long.MAX_VALUE))
        assertEquals("the phone finished: its own choice", 0, looks(500))
    }

    @Test fun oneBrightLookIsNotEnoughAndAHoldStartsAgain() {
        val s = StuckExposure().apply { start(true) }
        s.onResult(400, 10_000_000, 0)
        assertFalse("too early", s.due(999)); assertTrue(s.due(1000))
        assertFalse(s.onLook(0.95f, 0.98f, 400, 10_000_000, 50)); assertFalse(s.onLook(0.95f, 0.98f, 400, 10_000_000, 50))
        assertFalse("a normal picture", s.onLook(0.1f, 0.3f, 400, 10_000_000, 50))
        assertFalse(s.onLook(0.95f, 0.98f, 400, 10_000_000, 50))
        assertFalse("a frame of another exposure", s.onLook(0.95f, 0.98f, 800, 10_000_000, 50))
        s.again(); assertFalse(s.due(5000))
        assertEquals("one look before the hold does not count", 1 + 3, looks(1305, 9_999_000, 0.97f, 0.99f, holdAtMs = 1200))
        assertFalse("off", StuckExposure().apply { start(false); onResult(400, 1, 0) }.due(9000))
    }
}
