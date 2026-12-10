// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FullSizeBurstQueueTest {
    private val px = 8160L * 6128
    private val mb = 1L shl 20

    private fun plan(inFlight: Int = 1, headroom: Long, runHeadroom: Long = headroom, running: Long, footprint: Long) =
        FullSizeBurstQueue.plan(inFlight, headroom, runHeadroom, running, footprint, px, quad = true, wanted = 8)

    @Test
    fun idleFramesKeepTheOldFormula() {
        for (headroom in listOf(1500L, 2000L, 2200L, 4000L).map { it * mb }) {
            assertEquals(((headroom - px * 12 - (768L shl 20)) / (px * 4)).toInt(),
                FullSizeBurstQueue.frames(headroom, px, quad = true))
        }
    }

    @Test
    fun secondBurstGetsTheSameFramesAsAnIdleOneWhetherOrNotTheMergeHasAllocated() {
        val idle = 3000 * mb
        val running = FullSizeBurstQueue.mergeBytes(px, true, 4)
        val idleFrames = FullSizeBurstQueue.frames(idle, px, true)
        for (footprint in listOf(0L, 400 * mb, running)) {
            val plan = plan(headroom = idle - footprint, running = running, footprint = footprint)!!
            assertEquals(idleFrames, plan.frames)
            assertEquals(2, plan.residentFrames)
        }
    }

    @Test
    fun refusesWithoutRoomForOneCopyBesideTheRunningMerge() {
        val running = FullSizeBurstQueue.mergeBytes(px, true, 4)
        assertNull(plan(headroom = running + 50 * mb, running = running, footprint = 0))
        assertEquals(1, plan(headroom = running + 120 * mb, running = running, footprint = 0)!!.residentFrames)
    }

    @Test
    fun queueIsBounded() {
        assertNull(plan(inFlight = FullSizeBurstQueue.MAX_IN_FLIGHT, headroom = 9000 * mb, running = 0, footprint = 0))
    }

    @Test
    fun mergeSwitchDefaultsOnAndSurvivesStorage() {
        assertTrue(MfsrSettings.fromPreferences(emptyMap<String, Any>()).lkrFullSizeMerge)
        assertFalse(MfsrSettings.fromPreferences(MfsrSettings(lkrFullSizeMerge = false).toPreferences()).lkrFullSizeMerge)
    }
}
