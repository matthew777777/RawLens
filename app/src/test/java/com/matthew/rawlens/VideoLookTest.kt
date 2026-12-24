// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoLookTest {
    private val ends = floatArrayOf(-1f, -0.5f, 0f, 0.5f, 1f)

    @Test
    fun toneCurveNeverSwapsTonesAtAnySliderPosition() {
        for (b in ends) for (c in ends) for (h in ends) for (s in ends) {
            val t = VideoToneCurve.coefficients(b, VideoTone(c, h, s))
            var last = 0f
            for (i in 1..400) {
                val y = VideoToneCurve.apply(i / 400f, t)
                assertTrue("b=$b c=$c h=$h s=$s at $i", y >= last - 1e-6f)
                last = y
            }
            assertEquals(1f, last, 1e-6f)
        }
    }

    @Test
    fun brillianceAloneKeepsItsShape() {
        for (b in ends) assertArrayEquals(floatArrayOf(b, -0.7f * b, b),
            VideoToneCurve.coefficients(b, VideoTone()), 1e-6f)
    }

    @Test
    fun packGradeCarriesTheCurve() {
        val (_, p) = VfVideoGrade.packGrade(intArrayOf(4, 4), floatArrayOf(1f, 1f, 1f, 1f),
            VfVideoGrade.IDENTITY_CCM, 0f, false, tone = VideoTone(highlights = -1f))
        assertEquals(20, p.size)
        assertEquals(0f, p[15], 0f)
        assertEquals(-0.8f, p[18], 1e-6f)
        assertEquals(0f, p[19], 0f)
    }

    @Test
    fun slidersRoundTrip() {
        for (control in VideoControl.entries) {
            val look = control.write(VideoLook(), 0.5f)
            assertEquals(0.5f, control.read(look), 1e-6f)
            assertEquals(0.5f, control.read(control.atStep(VideoLook(), control.step(look))), 0.051f)
        }
    }
}
