// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class EncoderZeroCopyCheckTest {
    private val w = 1920
    private val h = 1080
    private fun word(c: Int, x: Int, y: Int) = ((x / (if (c == 0) 8 else 4) + 100 * c + y % 3) and 1023) shl 6
    private val expected = IntArray(16 * 16 * 3).also {
        var n = 0
        for (gy in 0..15) for (gx in 0..15) for (c in 0..2) {
            val x = ((w - 2) * gx / 15) and -2
            val y = ((h - 2) * gy / 15) and -2
            it[n++] = if (c == 0) word(0, x, y) else word(c, x / 2, y / 2)
        }
    }

    @Test fun samePixelsPass() = EncoderZeroCopyCheck.compare(expected, w, h, read = ::word)

    @Test fun swappedColourPlanesFail() {
        assertThrows(IllegalStateException::class.java) {
            EncoderZeroCopyCheck.compare(expected, w, h) { c, x, y -> word(if (c == 0) 0 else 3 - c, x, y) }
        }
    }

    @Test fun emptyColourPlaneFails() {
        assertThrows(IllegalStateException::class.java) {
            EncoderZeroCopyCheck.compare(expected, w, h) { c, x, y -> if (c == 0) word(0, x, y) else 0 }
        }
    }

    @Test fun flatPictureProvesNothing() {
        assertThrows(IllegalStateException::class.java) {
            EncoderZeroCopyCheck.compare(IntArray(16 * 16 * 3) { 512 shl 6 }, w, h) { _, _, _ -> 512 shl 6 }
        }
    }

    @Test fun everyPhoneTriesUntilItsEncoderFailed() {
        fun wanted(asked: Boolean? = null, direct: Boolean = true, failed: Boolean = false) =
            EncodedVideoProbe.zeroCopyWanted(asked, direct, failed)
        assertEquals(true, wanted())
        assertEquals(false, wanted(failed = true))
        assertEquals(false, wanted(direct = false))
        // Tests and the debug switch overrule both.
        assertEquals(true, wanted(asked = true, direct = false, failed = true))
        assertEquals(false, wanted(asked = false))
    }

    @Test fun paddedPictureKeepsItsColourPlace() {
        // Qualcomm pads 2160 rows to 2176.
        val l = EncoderLayout.of(7680, 7680, listOf(2, 4, 4), 7680L * 2176, 7680L * 2176 + 2, 3840, 2160)
        assertEquals(listOf(7680, 7680, 3840, 2160, 7680 * 2176, 10), l.strides(3840, 2160).toList())
    }

    @Test fun otherPictureShapesAreRefused() {
        fun of(px: List<Int>, u: Long, v: Long) = assertThrows(IllegalStateException::class.java) {
            EncoderLayout.of(3840, 3840, px, u, v, 1920, 1080)
        }
        val end = 3840L * 1080
        of(listOf(1, 2, 2), end, end + 1)  // 8-bit
        of(listOf(2, 2, 2), end, end * 5 / 4)  // separate planes
        of(listOf(2, 4, 4), end + 2, end)  // V before U
        of(listOf(2, 4, 4), end - 4, end - 2)  // colour inside luma
    }

    @Test fun eightBitPicturesHaveOneByteSamples() {
        val l = EncoderLayout.of(3840, 3840, listOf(1, 2, 2), 3840L * 2176, 3840L * 2176 + 1, 3840, 2160, eightBit = true)
        assertArrayEquals(intArrayOf(3840, 3840, 3840, 2160, 3840 * 2176, 8), l.strides(3840, 2160))
        assertArrayEquals(intArrayOf(1920, 1920, 1920, 1080, 1920 * 1080, 8), EncoderLayout.ownNv12(1920, 1080).strides(1920, 1080))
        // V before U (NV21) and separate planes are not what the shaders write.
        for ((px, u, v) in listOf(Triple(listOf(1, 2, 2), 3840L * 2176 + 1, 3840L * 2176), Triple(listOf(1, 1, 1), 3840L * 2176, 3840L * 2720)))
            assertThrows(IllegalStateException::class.java) { EncoderLayout.of(3840, 3840, px, u, v, 3840, 2160, eightBit = true) }
    }

    @Test fun shaderBuilds() {
        assertEquals("a/x.spv", VfVideoGrade.recordAsset("a/x.spv", false))
        assertEquals("a/x_cube.spv", VfVideoGrade.recordAsset("a/x.spv", true))
        assertEquals("a/x_cube_nv12.spv", VfVideoGrade.recordAsset("a/x.spv", true, eightBit = true))
    }

    /** The camera refused its session on the first take, and every later one was copied by the processor. */
    @Test fun aTakeWithoutPicturesDoesNotBlameTheEncoder() {
        val cancelled = IllegalStateException("Pending dequeue output buffer request cancelled")
        assertEquals(false, EncoderMemory.encoderAtFault(cancelled, draining = false, frames = 0))
        assertEquals(false, EncoderMemory.encoderAtFault(cancelled, draining = true, frames = 0))
        assertEquals(false, EncoderMemory.encoderAtFault(cancelled, draining = false, frames = 9))
        assertEquals(true, EncoderMemory.encoderAtFault(cancelled, draining = true, frames = 9))
    }
}
