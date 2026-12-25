// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class StillAwbRepairTest {
    private val converged = StillAwbRepair.Converged(
        "4", null, doubleArrayOf(0.4893, 1.0, 0.7090), floatArrayOf(2.04f, 1f, 1f, 1.41f), 1_000_000_000L)

    private fun replace(state: Int?, ts: Long? = 1_500_000_000L, camera: String = "4", mode: Int? = 1) =
        StillAwbRepair.replacementFor(camera, null, mode, state, ts, converged)

    @Test fun searchingStillUsesConvergedPreview() = assertNotNull(replace(state = 1))
    @Test fun convergedStillKeepsItsOwn() = assertNull(replace(state = 2))
    @Test fun lockedStillKeepsItsOwn() = assertNull(replace(state = 3))
    @Test fun manualWbKeepsItsOwn() = assertNull(replace(state = 1, mode = 0))
    @Test fun otherCameraIgnored() = assertNull(replace(state = 1, camera = "0"))
    @Test fun stalePreviewIgnored() = assertNull(replace(state = 1, ts = 5_000_000_000L))
    @Test fun missingTimestampIgnored() = assertNull(replace(state = 1, ts = null))

    private val s = 1_000_000_000L
    private fun seen(at: Long, since: Long) = StillAwbRepair.Converged("2", null, doubleArrayOf(0.8, 1.0, 0.37), floatArrayOf(1.25f, 1f, 1f, 2.7f), at, since)

    @Test fun ownSessionTakesOnlyASettledViewfinder() {
        val settled = seen(at = 20 * s, since = 18 * s); val fresh = seen(at = 20 * s, since = 20 * s - s / 2)
        assertEquals(settled, StillAwbRepair.holdOf(settled, null, 20 * s))
        assertNull(StillAwbRepair.holdOf(fresh, null, 20 * s))
        // Searching for a long time: the old value is stale.
        assertNull(StillAwbRepair.holdOf(settled, null, 24 * s))
        // Next photo right after the first: the first one's white, but not for ever.
        assertEquals(seen(15 * s, 10 * s).timestampNs, StillAwbRepair.holdOf(fresh, seen(15 * s, 10 * s), 20 * s)?.timestampNs)
        assertNull(StillAwbRepair.holdOf(fresh, seen(5 * s, s), 20 * s))
    }

    @Test fun settlingStartsAgainAfterAPauseOrOnAnotherLens() {
        val before = seen(at = 20 * s, since = 18 * s)
        assertEquals(18 * s, StillAwbRepair.since(before, "2", null, 20 * s + s / 30))
        assertEquals(23 * s, StillAwbRepair.since(before, "2", null, 23 * s))
        assertEquals(20 * s + 1, StillAwbRepair.since(before, "5", null, 20 * s + 1))
    }

    @Test fun heldWhiteIsForAutoWbOfTheSameLens() {
        val held = seen(at = 20 * s, since = 18 * s)
        assertEquals(held, StillAwbRepair.heldFor("2", null, 1, 22 * s, held))
        assertNull(StillAwbRepair.heldFor("2", null, 0, 22 * s, held))
        assertNull(StillAwbRepair.heldFor("5", null, 1, 22 * s, held))
        assertNull(StillAwbRepair.heldFor("2", "3", 1, 22 * s, held))
        assertNull(StillAwbRepair.heldFor("2", null, 1, 19 * s, held))
        assertNull(StillAwbRepair.heldFor("2", null, 1, 81 * s, held))
    }
}
