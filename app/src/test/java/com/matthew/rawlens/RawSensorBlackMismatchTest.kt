// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Floors from the 2026-12-03 OnePlus log (R,Gr,Gb,B). */
class RawSensorBlackMismatchTest {
    private val blk = floatArrayOf(64f, 64f, 64f, 64f)
    private fun m(p1: IntArray, p5: IntArray) = SessionStreamSelection.rawSensorBlackMismatch(p1, p5, blk)

    @Test fun teleGreenCastDetected() {
        assertTrue(m(intArrayOf(41, 111, 111, 64), intArrayOf(52, 130, 129, 77)))
        assertTrue(m(intArrayOf(33, 91, 92, 49), intArrayOf(43, 109, 109, 62)))
    }

    @Test fun cleanFloorsAndBrightScenesPass() {
        assertFalse(m(intArrayOf(63, 67, 67, 65), intArrayOf(66, 71, 70, 68)))   // main RAW10 dark
        assertFalse(m(intArrayOf(58, 61, 61, 60), intArrayOf(62, 66, 67, 65)))   // ultrawide
        assertFalse(m(intArrayOf(68, 73, 74, 69), intArrayOf(76, 97, 97, 83)))   // main lit
        assertFalse(m(intArrayOf(167, 308, 313, 214), intArrayOf(195, 379, 380, 251))) // bright tele
    }
}
