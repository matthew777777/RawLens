// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class MergeProgressTest {
    private val times = HashMap<String, Long>()
    private val p = MergeProgress({ times[it] }, { k, ms -> times[k] = ms })
    private fun say(text: String, at: Long, jpeg: Boolean = true) = p.onStatus(text, at, jpeg, "12")

    @Test fun fillsButOnlyTheSavedMessageClosesIt() {
        assertTrue(say("HDR+ MERGING", 0))
        var last = -1f
        for (t in 0L..60_000L step 100) {
            val f = p.fraction(t)
            assertTrue(f >= last && f < 1f)
            last = f
        }
        assertFalse(say("HDR+ MERGED", 60_000))
        assertEquals(1f, p.fraction(60_300), 0f)
        assertEquals(1f, p.alpha(60_300), 0f)
        assertEquals(0f, p.alpha(61_000), 0f)
    }

    @Test fun learnsThePhonesOwnTime() {
        say("LK-R v2 MERGING", 0); say("LK-R v2 MERGED", 6_000)
        assertEquals(6_000L, times["LK-R v2|12"])
        say("LK-R v2 MERGING", 10_000)
        assertEquals(0.5f, p.fraction(13_000), 0.001f)
        say("LK-R v2 MERGED+DNG • JXL", 18_000)
        assertEquals(7_000L, times["LK-R v2|12"])
    }

    @Test fun dngBeforeTheJpegIsNotTheEnd() {
        say("LK-R v2 MERGING", 0); say("LK-R v2 DNG SAVED", 5_000)
        assertFalse(p.ending)
        say("LK-R v2 MERGED+DNG", 7_000)
        assertTrue(p.ending)
        say("LK-R v2 MERGING", 10_000, jpeg = false); say("LK-R v2 DNG SAVED", 12_000, jpeg = false)
        assertTrue(p.ending)
        say("LK-R v2 MERGING 8 FULL-SIZE", 20_000); say("LK-R v2 DNG SAVED, JPEG FAILED", 22_000)
        assertTrue(p.ending)
    }

    @Test fun errorFadesWithoutClosingOrLearning() {
        say("MFSR v2 MERGING", 0); say("MFSR v2 ERROR", 2_000)
        assertTrue(p.fraction(2_300) < 0.5f)
        assertEquals(0f, p.alpha(2_400), 0f)
        assertTrue(times.isEmpty())
    }

    @Test fun lostEndStillStops() {
        say("HDR+ MERGING", 0); p.onNoneLeft(3_000)
        assertTrue(p.ending)
        assertTrue(times.isEmpty())
        say("HDR+ MERGING", 5_000)
        assertEquals(0f, p.alpha(5_000 + 200_000), 0f)
    }

    @Test fun otherMessagesAreLeftToThePill() {
        assertFalse(say("SAVED DNG+JPG", 0))
        assertFalse(say("QUEUE FULL • 2 MERGING", 0))
        assertFalse(say("LK-R v2 QUEUED • 1 AHEAD", 0))
        assertEquals(0f, p.alpha(0), 0f)
    }

    @Test fun finishedTilesDriveTheRing() {
        var tiles: Float? = null
        val q = MergeProgress({ 10_000L }, { _, _ -> }, { tiles })
        q.onStatus("LK-R v2 MERGING", 0, true, "k")
        assertEquals(0.2f, q.fraction(2_000), 0.001f)
        tiles = 0f
        assertEquals(0.2f, q.fraction(2_100), 0.02f)
        tiles = 0.5f
        val half = q.fraction(60_000)   // the clock alone would be near the end
        assertEquals(0.53f, half, 0.02f)
        tiles = 1f
        val all = q.fraction(61_000)
        assertEquals(0.85f, all, 0.001f)
        tiles = null
        val after = q.fraction(63_000)
        assertTrue(after > all && after < 1f)
    }
}
