// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MergeQueueLimitTest {
    private val gb = 1L shl 30
    private val mb = 1L shl 20
    private val px12 = 4080L * 3060 // 12.5 MP

    /** [inUse] null = the running merge holds its whole working set. */
    private fun limit(headroom: Long?, pending: Int, frames: Int, inUse: Long? = null, bits: Int = 16): Int {
        val working = MergeMemoryBudget.mergeWorkingSetBytes(px12, frames)
        return MergeMemoryBudget.mergeQueueLimit(headroom, pending, px12, frames,
            inUse ?: if (pending > 0) working else 0L, working, bits)
    }

    @Test fun eightGbPhoneTwelveMpEightFrames() {
        // With the merge's memory taken, it frees before a queued merge runs,
        // so queued bursts cost only their copy (0.19 GiB): extra = headroom / copy.
        assertEquals(14, limit(5L * gb / 2, 1, 8))
        assertEquals(9, limit(3L * gb / 2, 1, 8))
    }

    @Test fun lowHeadroomAdmitsQueuedCopiesThatFit() {
        assertEquals(6, limit(gb, 1, 8))
        assertEquals(1, limit(0, 0, 8))
        assertEquals(1, limit(0, 1, 8))
    }

    @Test fun pressDuringRunningMergeQueuesInsteadOfRefusing() {
        // Logcat 2026-12-14, 08:03:44: 16-frame press while a merge ran, headroom 885 MB.
        assertEquals(3, limit(885 * mb, 1, 16))
    }

    @Test fun unknownHeadroomKeepsOldLimit() {
        assertEquals(3, limit(null, 1, 8))
    }

    @Test fun memoryTheJobHasNotTakenStaysReserved() {
        // Still writing the CRAW: the coming merge needs its working set out of today's headroom.
        val working = MergeMemoryBudget.mergeWorkingSetBytes(px12, 8)
        assertEquals(1, limit(working, 1, 8, inUse = 0L))
        val copy = MergeMemoryBudget.stagedBurstBytes(px12, 8)
        assertEquals(4, limit(working + 3 * copy, 1, 8, inUse = 0L))
        // The same job later, with the working set taken: the same answer.
        assertEquals(4, limit(3 * copy, 1, 8, inUse = working))
    }

    @Test fun packedCopiesQueueDeeper() {
        assertEquals(px12 * 10 / 8 * 8, MergeMemoryBudget.stagedBurstBytes(px12, 8, 10))
        assertTrue(limit(gb, 1, 8, bits = 10) > limit(gb, 1, 8))
    }

    @Test fun heldMemoryIgnoresCopiesStagedOrFreedMeanwhile() {
        val base = 3000 * mb // 2800 free + 200 staged when the job started
        assertEquals(0L, MergeMemoryInUse.held(base, 2800 * mb, 200 * mb, 1300 * mb))
        // Another burst was staged: that memory does not come back with the job.
        assertEquals(0L, MergeMemoryInUse.held(base, 2600 * mb, 400 * mb, 1300 * mb))
        // The merge took 1000 and gave its own 200 of inputs back.
        assertEquals(1000 * mb, MergeMemoryInUse.held(base, 2000 * mb, 0L, 1300 * mb))
        assertEquals(1300 * mb, MergeMemoryInUse.held(base, 500 * mb, 200 * mb, 1300 * mb))
        assertEquals(0L, MergeMemoryInUse.held(base, 3500 * mb, 200 * mb, 1300 * mb))
        assertEquals(0L, MergeMemoryInUse.held(null, 500 * mb, 0L, 1300 * mb))
    }
}
