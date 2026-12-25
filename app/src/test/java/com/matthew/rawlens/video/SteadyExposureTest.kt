// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SteadyExposureTest {
    private val longest = 16_366_666L
    private val control = SteadyExposure(target = 300.0, shutter = 100_000L..longest, iso = 50..6400)

    @Test fun aTooLongShutterBecomesIso() {
        // The tester's own numbers: 30 ms at ISO 1600.
        val pair = control.split(29_999_000.0 * 1600, 0)
        assertEquals(longest, pair.nanos)
        assertEquals(2932, pair.iso)
        assertEquals(10_000_000L, control.split(29_999_000.0 * 1600, 10_000_000L).nanos)
        assertEquals(8_333_333L, control.split(29_999_000.0 * 1600, 8_333_333L).nanos)
    }

    @Test fun followsTheSceneAndNeverPassesTheFrame() {
        for (flicker in listOf(0L, 10_000_000L)) for (light in listOf(1e-9, 1e-8, 1e-6)) {
            var pair = control.split(29_999_000.0 * 1600, flicker)
            repeat(40) {
                pair = control.next(pair, pair.nanos.toDouble() * pair.iso * light, 0.0, flicker)
                assertTrue(pair.nanos <= longest)
            }
            val mean = pair.nanos.toDouble() * pair.iso * light
            assertTrue("light $light gave $mean", mean in 270.0..330.0 || pair.iso == 6400 && mean < 300)
        }
    }

    @Test fun holdsStillWhenCloseEnough() {
        val pair = SteadyExposure.Pair(longest, 2000)
        assertEquals(pair, control.next(pair, 310.0, 0.0, 0))
        assertTrue(control.next(pair, 300.0, 1.0, 0).iso > 2000)
    }

    @Test fun meanLeavesOutTheEmptyRows() {
        val width = 400; val height = 300; val rows = 224
        val b = ByteBuffer.allocateDirect(width * 2 * height).order(ByteOrder.nativeOrder())
        for (y in 0 until rows) for (x in 0 until width) b.putShort((y * width + x) * 2, 564)
        assertEquals(500.0, SteadyExposure.mean(b, width * 2, width, rows, 64), 1e-9)
    }

    @Test fun readsTheModeNumberInAnyForm() {
        assertEquals(listOf(8, 8, 8, null), listOf(8, intArrayOf(8), byteArrayOf(8, 0, 0, 0), "8").map { SensorVideoRun.number(it) })
    }
}
