// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RecordWarmStartTest {
    private val frame = 1_000_000_000L / 30

    /** Index of the first kept frame for frames at these slots (in frame periods). */
    private fun firstKept(slots: List<Int>, period: Long = frame, durationNs: Long = 0L): Int {
        val w = RecordWarmStart(30)
        return slots.indexOfFirst { !w.hold(1_000L + it * period, durationNs) }
    }

    @Test fun `even start costs five frames`() = assertEquals(5, firstKept((0..20).toList()))

    @Test fun `a gap starts the count again`() = assertEquals(8, firstKept(listOf(0, 1, 2, 5, 6, 7, 8, 9, 10, 11)))

    /** The stuttering start of the 24 Dec 07:52:57 take: gaps after 2, 5, 10 and 18 frame times. */
    @Test fun `busy start is over within the limit`() {
        val slots = listOf(0, 1, 2, 5, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26)
        assertEquals(18, slots[firstKept(slots)])
    }

    @Test fun `never waits longer than the limit`() {
        val slots = (0..40).map { it * 3 } // every gap three frames long
        val kept = slots[firstKept(slots)]
        assertTrue(kept * frame <= RecordWarmStart.MAX_WAIT_NS + 3 * frame)
    }

    @Test fun `slow but even camera counts as steady`() =
        assertEquals(5, firstKept((0..20).toList(), period = 2 * frame, durationNs = 2 * frame))

    @Test fun `once started nothing is held back`() {
        val w = RecordWarmStart(30)
        for (i in 0..5) w.hold(i * frame, 0)
        assertTrue(w.done)
        assertFalse(w.hold(500 * frame, 0))
        assertEquals(5, w.skipped)
    }
}
