// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class BurstExtrasTest {
    @Test fun motionKeepsTheWindowInOrderAfterWrapping() {
        val log = BurstMotionLog(null)
        val n = BurstMotionLog.CAPACITY + 100
        for (i in 0 until n) log.record(true, i * 10L, i.toFloat(), 1f, 2f)
        log.record(false, 5_000L, 9f, 8f, 7f)
        val cut = log.snapshot(4_995L, 5_030L)!!
        assertArrayEquals(longArrayOf(5_000, 5_010, 5_020, 5_030), cut.gyro.timestampsNs)
        assertEquals(501f, cut.gyro.axes[3], 0f)
        assertEquals(1, cut.accel.count)
        assertNull(log.snapshot(0, 990))   // overwritten
        val rebased = BurstCrawStore.rebase(cut.gyro, 5_015L)
        assertArrayEquals(longArrayOf(5, 15), rebased.timestampsNs)
        assertArrayEquals(floatArrayOf(502f, 1f, 2f, 503f, 1f, 2f), rebased.axes, 0f)
        assertEquals(0, BurstCrawStore.rebase(cut.gyro, 9_000L).count)
    }

    @Test fun layersCompareWithTheDarkestFrame() {
        assertEquals(listOf(1.0, 1.0, 1.0), PhotonBurstFields.layers(listOf(100.0, 104.0, 101.0)))
        assertEquals(listOf(8.0, 1.0, 4.0), PhotonBurstFields.layers(listOf(800.0, 100.0, 400.0)))
        assertEquals(listOf(1.0, 1.0), PhotonBurstFields.layers(listOf(0.0, 0.0)))
    }

    @Test fun badPixelsJoinTheSensorBlock() {
        val json = PhotonBurstFields.sensorHotPixels("{\"sensor\":{\"cfa\":\"RGGB\"}}", "[[1,2]]")
        assertTrue(json, json.contains("\"cfa\"") && json.contains("\"hot_pixels\":[[1,2]]"))
        assertEquals("{}", PhotonBurstFields.sensorHotPixels("{}", null))
    }

    @Test fun diskQueueOnlyWhenMemoryIsFull() {
        assertEquals(3, MergeSpool.queueLimit(3, 1) { fail("disk asked too early"); true })
        assertEquals(MergeSpool.MAX_QUEUE, MergeSpool.queueLimit(3, 3) { true })
        assertEquals(3, MergeSpool.queueLimit(3, 3) { false })
        assertFalse(MergeSpool.fits(600L shl 20, 200L shl 20))
        assertTrue(MergeSpool.fits(800L shl 20, 200L shl 20))
    }
}
