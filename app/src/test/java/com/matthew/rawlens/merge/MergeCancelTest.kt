// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MergeCancelTest {
    private var ran = 0
    private var stopped = 0
    private var closed = 0
    private fun job(work: () -> Unit) = MergeCancel.job({ closed++ }, work) { owner, body -> OwnedCaptureJob(owner, body) }
    private fun merge(before: () -> Unit = {}) = job {
        try { MergeCancel.check(); before(); MergeCancel.check(); ran++ } catch (_: MergeCancel.Cancelled) { stopped++ }
    }

    @Test fun waitingMergesNeverStart() {
        val jobs = listOf(merge(), merge())
        assertEquals(2, MergeCancel.count)
        var native = false
        MergeCancel.cancelAll { native = true }
        assertFalse("nothing was running", native)
        jobs.forEach { it.run() }
        assertEquals(listOf(0, 2, 2, 0), listOf(ran, stopped, closed, MergeCancel.count))
    }

    @Test fun runningMergeIsStoppedAndLaterOnesRun() {
        var native = false
        merge { MergeCancel.cancelAll { native = true } }.run()
        assertTrue(native)
        merge().run()
        assertEquals(listOf(1, 1, 0), listOf(ran, stopped, MergeCancel.count))
    }

    @Test fun refusedJobIsNotCounted() {
        val j = merge()
        assertTrue(j.cancelBeforeRun())
        j.run()
        assertEquals(listOf(0, 1, 0), listOf(ran, closed, MergeCancel.count))
    }

    @Test fun otherThreadsAreNotAffected() {
        MergeCancel.cancelAll {}
        MergeCancel.check()
    }
}
