// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.util.Collections
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class RawLiteTest {
    @Test fun windowIsCentredEvenAndFitsTheEncoder() {
        // Lapis: 4080x3060 sensor, encoder up to 3840x2176.
        assertEquals(RawLiteWindow(120, 442, 3840, 2176), RawLiteWindow.of(4080, 0, 3060, 3840, 2176))
        for (rows in listOf(3060, 2296, 1708, 2040)) for (limit in listOf(3840 to 2176, 8192 to 4320)) {
            val top = (3060 - rows) / 4 * 2
            val w = RawLiteWindow.of(4080, top, rows, limit.first, limit.second)
            assertTrue("$w", listOf(w.left, w.top).all { it % 2 == 0 } && w.width % 32 == 0 && w.height % 16 == 0)
            assertTrue("$w", w.left >= 0 && w.left + w.width <= 4080 && w.top >= top && w.top + w.height <= top + rows)
            assertTrue("$w", w.width <= limit.first && w.height <= limit.second)
        }
    }

    @Test fun framesPassInTheirOrderAlsoWhenOneIsLost() {
        val turns = RawLiteTurns()
        val order = Collections.synchronizedList(ArrayList<Long>())
        val pool = Executors.newFixedThreadPool(4)
        val tickets = List(60) { turns.take() }
        for (t in tickets.shuffled(java.util.Random(3)).chunked(4).flatten().sortedBy { it / 4 }) pool.execute {
            if (t % 7 != 3L) { turns.await(t, 5_000); order += t }
            turns.finish(t)
            turns.finish(t)
        }
        pool.shutdown()
        assertTrue(pool.awaitTermination(10, TimeUnit.SECONDS))
        assertEquals(tickets.filter { it % 7 != 3L }, order)
    }

    @Test fun aStuckFrameEndsTheWait() {
        val turns = RawLiteTurns()
        turns.take()
        val second = turns.take()
        assertThrows(IllegalStateException::class.java) { turns.await(second, 20) }
    }

    @Test fun theLevelMovesOnlyForAClearChange() {
        val level = RawLiteLevel()
        assertTrue(level.follow(1023f)); assertEquals(1023, level.top)
        assertTrue(!level.follow(950f))
        assertTrue(level.follow(600f)); assertEquals(600, level.top)
        assertTrue(!level.follow(640f)); assertTrue(!level.follow(530f)); assertEquals(600, level.top)
        assertTrue(level.follow(670f)); assertEquals(670, level.top)
        assertTrue(level.follow(5f)); assertEquals(40, level.top)
    }
}
