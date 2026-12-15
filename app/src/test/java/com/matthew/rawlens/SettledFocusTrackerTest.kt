// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraMetadata
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SettledFocusTrackerTest {
    private val focused = CameraMetadata.CONTROL_AF_STATE_PASSIVE_FOCUSED
    private val locked = CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED
    private val scan = CameraMetadata.CONTROL_AF_STATE_PASSIVE_SCAN

    @Test fun singleSettledResultNeverFreezes() {
        // Motorola Signature cam 5 field pattern: one PASSIVE_FOCUSED at a pinned
        // 0.02 D between scans must not pin stills to infinity.
        val t = SettledFocusTracker()
        t.onResult(focused, 0.0217f, nowMs = 100)
        assertNull(t.settled(nowMs = 133))
        t.onResult(scan, 0.0217f, nowMs = 166)
        assertNull(t.settled(nowMs = 166))
    }

    @Test fun stableRunFreezesAtReportedDistance() {
        val t = SettledFocusTracker()
        t.onResult(focused, 1.0f, nowMs = 100)
        t.onResult(focused, 1.03f, nowMs = 133)
        assertNull(t.settled(nowMs = 133))
        t.onResult(locked, 0.99f, nowMs = 166)
        assertEquals(0.99f, t.settled(nowMs = 200)!!, 0.0001f)
    }

    @Test fun distanceJumpRestartsRun() {
        val t = SettledFocusTracker()
        t.onResult(focused, 1.0f, nowMs = 100)
        t.onResult(focused, 1.0f, nowMs = 133)
        t.onResult(focused, 2.5f, nowMs = 166)
        assertNull(t.settled(nowMs = 166))
    }

    @Test fun staleSettledExpires() {
        val t = SettledFocusTracker()
        repeat(SettledFocusTracker.REQUIRED_RUN) { i -> t.onResult(focused, 1.0f, nowMs = 100L + i * 33) }
        val last = 100L + (SettledFocusTracker.REQUIRED_RUN - 1) * 33
        assertNull(t.settled(nowMs = last + SettledFocusTracker.MAX_AGE_MS + 1))
    }

    @Test fun resetClearsRun() {
        val t = SettledFocusTracker()
        repeat(SettledFocusTracker.REQUIRED_RUN) { i -> t.onResult(focused, 1.0f, nowMs = 100L + i * 33) }
        t.reset()
        assertNull(t.settled(nowMs = 200))
    }
}
