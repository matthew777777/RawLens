// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class CaptureQueueCapacityTest {
    @Test fun `merge can capture again during development but respects held RAW buffers`() {
        assertFalse(CaptureQueueCapacity.acceptsMerge(1, 8, 8, 22, 10))
        // Merge finished consuming its RAW inputs; development and saving continue.
        assertTrue(CaptureQueueCapacity.acceptsMerge(1, 0, 8, 22, 10))
        assertTrue(CaptureQueueCapacity.acceptsMerge(2, 0, 8, 22, 10))
        assertFalse(CaptureQueueCapacity.acceptsMerge(3, 0, 8, 22, 10))
        assertTrue(CaptureQueueCapacity.acceptsMerge(2, 0, 8, 22, 10))
        assertFalse(CaptureQueueCapacity.acceptsMerge(0, 0, 8, 8, 10))
    }

    @Test fun `minimal reader admits one photo and waits for its input to close`() {
        assertTrue(CaptureQueueCapacity.accepts(0, 1, 6, 8, 10))
        assertFalse(CaptureQueueCapacity.accepts(1, 1, 6, 8, 10))
        assertFalse(CaptureQueueCapacity.accepts(0, 2, 6, 8, 10))
        assertFalse(CaptureQueueCapacity.accepts(0, 1, 6, 3, 10))
        assertFalse(CaptureQueueCapacity.ringFits(0, 1, 8, 10))
    }
    @Test fun `six individual JPEG inputs fit before saving completes then seventh waits`() {
        var pending = 0
        repeat(6) {
            assertTrue(CaptureQueueCapacity.accepts(pending, 1, 6, 20, 10))
            pending++
        }
        assertFalse(CaptureQueueCapacity.accepts(pending, 1, 6, 20, 10))
        pending-- // completion or save failure releases one slot
        assertTrue(CaptureQueueCapacity.accepts(pending, 1, 6, 20, 10))
    }
    @Test fun `multi-frame selection requires capacity for the entire selection`() {
        assertTrue(CaptureQueueCapacity.accepts(4, 2, 6, 20, 10))
        assertFalse(CaptureQueueCapacity.accepts(5, 2, 6, 20, 10))
        assertTrue(CaptureQueueCapacity.accepts(0, 6, 6, 20, 10))
    }
    @Test fun `preview reserve bounds a larger DNG queue and ring refill`() {
        assertFalse(CaptureQueueCapacity.accepts(10, 1, 30, 20, 10))
        assertTrue(CaptureQueueCapacity.ringFits(6, 2, 20, 10))
        assertFalse(CaptureQueueCapacity.ringFits(6, 8, 20, 10))
        assertFalse(CaptureQueueCapacity.accepts(0, 1, 6, 0, 10))
        assertFalse(CaptureQueueCapacity.accepts(0, 0, 6, 20, 10))
    }

    /** Xiaomi 17 Ultra, 3.0.0: 16 buffers and a merge of 16 frames switched the shutter off for good. */
    @Test fun aPhoneWithABufferLimitKeepsItsShutter() {
        val reserve = SessionStreamSelection.RAW_PREVIEW_RESERVED_SLOTS
        assertFalse(CaptureQueueCapacity.acceptsMerge(0, 0, 16, 16, reserve))
        for (cap in listOf(16, 22)) for (zsl in listOf(false, true)) {
            val usable = zsl && SessionStreamSelection.ringPossible(cap)
            val frames = minOf(16, SessionStreamSelection.frameLimit(cap, usable))
            assertTrue("$cap $zsl $frames", frames >= 6 && CaptureQueueCapacity.acceptsMerge(0, 0, frames, cap, reserve))
            if (usable) assertTrue(CaptureQueueCapacity.ringFits(0, frames, cap, reserve))
        }
        assertFalse(SessionStreamSelection.ringPossible(16))
        assertTrue(SessionStreamSelection.ringPossible(Int.MAX_VALUE))
        for (zsl in listOf(false, true)) assertTrue(SessionStreamSelection.frameLimit(Int.MAX_VALUE, zsl) > 1000)
    }
}
