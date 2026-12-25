// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import com.matthew.rawlens.ChromeBlurMath.Box
import org.junit.Assert.*
import org.junit.Test

class ChromeBlurMathTest {
    @Test fun flatPictureStaysFlat() {
        val grey = 0xFF808080.toInt()
        val px = IntArray(12 * 7) { grey }
        ChromeBlurMath.blurAndScrim(px, IntArray(px.size), 12, 7, 4)
        assertTrue(px.all { it == ChromeBlurMath.scrim(grey) })
    }

    @Test fun blurSpreadsAPointEvenly() {
        val w = 21; val h = 15
        val px = IntArray(w * h) { 0xFF000000.toInt() }.also { it[7 * w + 10] = -1 }
        ChromeBlurMath.blurAndScrim(px, IntArray(px.size), w, h, 1)
        assertEquals(px[7 * w + 9], px[7 * w + 11])
        assertEquals(px[6 * w + 10], px[8 * w + 10])
        assertTrue((px[7 * w + 10] and 255) > (px[7 * w + 12] and 255))
    }

    @Test fun whiteIsDarkEnoughForWhiteText() = assertTrue((ChromeBlurMath.scrim(-1) and 255) < 100)

    @Test fun barsShowTheStripNextToThem() {
        val picture = Box(0f, 100f, 900f, 1300f)
        assertEquals(0f to 100f, ChromeBlurMath.shift(Box(0f, 0f, 900f, 100f), picture, 900f, 2000f))
        assertEquals(0f to -700f, ChromeBlurMath.shift(Box(0f, 1300f, 900f, 2000f), picture, 900f, 2000f))
        assertEquals(0f to 0f, ChromeBlurMath.shift(Box(50f, 900f, 850f, 1250f), picture, 900f, 2000f))
        assertEquals(-300f to 0f,
            ChromeBlurMath.shift(Box(900f, 0f, 1200f, 1200f), Box(0f, 0f, 900f, 1200f), 1200f, 1200f))
    }

    @Test fun changeIsTheLargestColourStep() {
        val a = intArrayOf(0xFF102030.toInt(), 0xFF000000.toInt())
        fun change(b: IntArray) = ChromeBlurMath.change(a, b, 2, 0, 0, 2, 1)
        assertEquals(0, change(a.copyOf()))
        assertEquals(7, change(intArrayOf(0xFF122730.toInt(), 0xFF000003.toInt())))
        assertEquals(200, change(intArrayOf(0xFF102030.toInt(), 0xFFC80000.toInt())))
    }

    @Test fun changeOutsideTheBarsDoesNotCount() {
        val a = IntArray(5 * 6); val b = a.copyOf().also { it[2 * 5 + 2] = 0xFFFFFF }
        assertEquals(0, ChromeBlurMath.change(a, b, 5, 0, 0, 5, 2))
        assertEquals(0, ChromeBlurMath.change(a, b, 5, 0, 3, 5, 6))
        assertEquals(0, ChromeBlurMath.change(a, b, 5, 0, 0, 2, 6))
        assertEquals(255, ChromeBlurMath.change(a, b, 5, 2, 2, 3, 3))
    }

    @Test fun halvingAveragesEachBlock() {
        val white = -1; val black = 0xFF000000.toInt()
        val px = intArrayOf(white, white, black, white,
                            white, white, black, white)
        ChromeBlurMath.halve(px, 4, 2)
        assertEquals(white, px[0])
        assertEquals(0xFF808080.toInt(), px[1])
    }
}
