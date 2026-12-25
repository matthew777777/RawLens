// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import com.matthew.rawlens.CameraAnswerWatch.Action.*
import org.junit.Assert.*
import org.junit.Test

class CameraAnswerWatchTest {
    @Test fun twoReopensThenGivesUpOnce() {
        val watch = CameraAnswerWatch()
        val seen = (0L..100_000L step 1000L).map { it to watch.poll(it, "open") }.filter { it.second != WAIT }
        assertEquals(listOf(7_000L to REOPEN, 21_000L to REOPEN, 35_000L to GIVE_UP), seen)
    }

    @Test fun aNewStepWaitsAnewButKeepsTheBudget() {
        val watch = CameraAnswerWatch()
        watch.poll(0, "open")
        assertEquals(WAIT, watch.poll(6_000, "session"))
        assertEquals(WAIT, watch.poll(12_000, "session"))
        assertEquals(REOPEN, watch.poll(13_000, "session"))
        assertEquals(WAIT, watch.poll(14_000, "open 2"))
        assertEquals(WAIT, watch.poll(27_000, "open 2"))
        assertEquals(REOPEN, watch.poll(28_000, "open 2"))
    }

    @Test fun nothingOwedNeverReopensAndPicturesRestoreTheBudget() {
        val watch = CameraAnswerWatch()
        assertEquals(WAIT, watch.poll(0, null))
        assertEquals(WAIT, watch.poll(90_000, null))
        assertEquals(WAIT, watch.poll(91_000, "open"))
        assertEquals(REOPEN, watch.poll(98_000, "open"))
        watch.reset()
        assertEquals(WAIT, watch.poll(99_000, "open"))
        assertEquals(REOPEN, watch.poll(106_000, "open"))
    }
}
