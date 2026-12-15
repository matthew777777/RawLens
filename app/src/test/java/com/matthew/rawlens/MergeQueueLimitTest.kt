// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class MergeQueueLimitTest {
    private val gb = 1L shl 30
    private val mb = 1L shl 20
    private val px12 = 4080L * 3060 // 12.5 MP

    @Test fun eightGbPhoneTwelveMpEightFrames() {
        // Working set 12.5M * 92 * 1.1 = 1.26 GB; copy 0.19 GiB each. With one
        // merge in flight its working set is already allocated out of today's
        // headroom and frees before a queued merge runs, so queued bursts cost
        // only their copy: extra = headroom / copy.
        assertEquals(14, MergeMemoryBudget.mergeQueueLimit(5L * gb / 2, 1, px12, 8))
        assertEquals(9, MergeMemoryBudget.mergeQueueLimit(3L * gb / 2, 1, px12, 8))
    }

    @Test fun lowHeadroomAdmitsQueuedCopiesThatFit() {
        // 1 GiB free while one merge runs: five more staged copies (0.19 GiB
        // each) fit in today's headroom, and their working sets are funded by
        // the running merge's freed set plus what remains.
        assertEquals(6, MergeMemoryBudget.mergeQueueLimit(gb, 1, px12, 8))
        assertEquals(1, MergeMemoryBudget.mergeQueueLimit(0, 0, px12, 8))
        assertEquals(1, MergeMemoryBudget.mergeQueueLimit(0, 1, px12, 8))
    }

    @Test fun pressDuringRunningMergeQueuesInsteadOfRefusing() {
        // Logcat 2026-12-14, 08:03:44: 16-frame press while a merge ran,
        // headroom 1101 MB avail - 216 MB threshold = 885 MB. The old formula
        // charged a second working set (1.41 GiB) against it and refused the
        // press (limit 1, in flight 1); projected accounting admits it.
        assertEquals(3, MergeMemoryBudget.mergeQueueLimit(885 * mb, 1, px12, 16))
    }

    @Test fun unknownHeadroomKeepsOldLimit() {
        assertEquals(3, MergeMemoryBudget.mergeQueueLimit(null, 1, px12, 8))
    }
}
