// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BurstWindowTest {
    /** Plays a burst; [tapAfter] = frames in when the second tap comes. Returns how many frames were sent. */
    private fun play(planned: Int, pipelined: Boolean, tapAfter: Int = -1, lost: Set<Int> = emptySet()): Int {
        val w = BurstWindow(planned, pipelined)
        val queue = ArrayDeque<Int>()
        var sent = 0
        fun feed() { val r = w.next(); r.forEach { assertEquals(sent++, it); queue += it } }
        if (tapAfter == 0) w.interrupt()
        feed()
        var done = 0
        while (!w.canFinish) {
            assertTrue("stuck after $done of $sent", queue.isNotEmpty())
            val frame = queue.removeFirst()
            w.onStarted(frame + 1); feed()
            w.onResolved(frame !in lost); done++
            if (done == tapAfter) w.interrupt()
            feed()
            assertTrue(queue.size <= BurstWindow.MAX_OUTSTANDING)
        }
        assertEquals(sent, done)
        return sent
    }

    @Test fun untouchedBurstSendsEveryFrameOnce() {
        for (n in 2..30) for (pipelined in listOf(true, false)) assertEquals(n, play(n, pipelined))
    }

    @Test fun lostFramesDoNotStopTheBurst() {
        assertEquals(12, play(12, true, lost = setOf(0, 5, 11)))
        assertEquals(12, play(12, false, lost = setOf(0, 5, 11)))
    }

    @Test fun tapEndsTheBurstSoon() {
        assertTrue(play(20, true, tapAfter = 3) <= 3 + BurstWindow.LEAD + 1)
        assertEquals(3, play(20, false, tapAfter = 3))
    }

    @Test fun tapAtOnceStillGetsTwoFrames() {
        assertEquals(2, play(20, true, tapAfter = 0))
        assertEquals(2, play(20, false, tapAfter = 0))
        assertEquals(4, play(20, true, tapAfter = 0, lost = setOf(0, 1)))
    }

    @Test fun lateStartsKeepTheLeadAndTheLimit() {
        val w = BurstWindow(30, true)
        assertEquals(0 until 5, w.next())
        assertTrue(w.next().isEmpty())
        for (i in 1..5) { w.onStarted(i); assertEquals(1, w.next().count()) }
        w.onStarted(6)
        assertTrue("ten frames are out", w.next().isEmpty())
        assertFalse(w.canFinish)
    }
}
