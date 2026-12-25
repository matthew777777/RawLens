// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Field log Pixel 8 Pro 2026-12-17: preview frozen for 35 s after a long shutter-priority dial. */
class LongPreviewExposureTest {
    @Test fun slowStreamIsNotStalled() {
        // The last result still said 40 us while 12 s frames were in flight.
        assertEquals(14_000L, LongPreviewExposure.staleAfterMs(40_504L, 12_000_000_000L))
        assertEquals(3_000L, LongPreviewExposure.staleAfterMs(40_504L, 0L))
        assertEquals(3_000L, LongPreviewExposure.staleAfterMs(66_666_666L, 100_000_000L))
    }

    @Test fun leavingALongShutterDropsItsQueuedFrames() {
        assertTrue(LongPreviewExposure.mustFlush(12_000_000_000L, 0L))            // back to hardware AE
        assertTrue(LongPreviewExposure.mustFlush(2_000_000_000L, 10_000_000L))
        assertFalse(LongPreviewExposure.mustFlush(2_000_000_000L, 1_600_000_000L)) // neighbouring dial step
        assertFalse(LongPreviewExposure.mustFlush(66_666_666L, 1_000_000L))        // ordinary exposures never abort
    }

    @Test fun stalledStreamRebuildsItsSessionAfterTwoRequestRetries() {
        fun rebuild(failures: Int, images: Int, rebuilds: Int) =
            SessionRecoveryPolicy.shouldRebuildStalledSession(failures, images, rebuilds)
        assertFalse(rebuild(0, 1023, 0))
        assertFalse(rebuild(1, 1023, 0))
        assertTrue(rebuild(2, 1023, 0))
        assertTrue(rebuild(2, 1023, 1))
        assertFalse(rebuild(2, 1023, 2))   // bounded
        assertFalse(rebuild(2, 0, 0))      // stillborn streams keep their own ladder
    }

    @Test fun aCameraThatKeepsItsOwnShutterIsNoticed() {
        assertTrue(SessionRecoveryPolicy.ignoredExposure(10_000_000L, 30_000_000L))
        assertFalse(SessionRecoveryPolicy.ignoredExposure(10_000_000L, 10_400_000L))
        assertFalse("longer than a frame: the camera may cut it", SessionRecoveryPolicy.ignoredExposure(100_000_000L, 33_000_000L))
        assertFalse("nothing was asked", SessionRecoveryPolicy.ignoredExposure(null, 30_000_000L))
    }
}
