// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoEncodingOptionsTest {
    private fun frames(vararg ms: Double) = LongArray(ms.size) { 5_000_000_000L + Math.round(ms[it] * 1e6) }
    private fun times(real: Boolean, sensor: LongArray) = VideoEncodingOptions.framePtsUs(real, sensor, 5_000_000_000L, 30)

    @Test fun defaultsChangeNothing() {
        val d = VideoEncodingOptions()
        assertFalse(d.realTiming || d.fullRange)
        assertEquals(1f, d.keyFrameS)
        assertTrue(d.direct)
        assertEquals(AvcProfile.HIGH, d.avcProfile)
    }

    @Test fun evenSpacingOrTheRealTimes() {
        val sensor = frames(0.0, 33.4, 66.6, 116.0)
        assertEquals(listOf(0L, 33_333L, 66_666L, 100_000L), times(false, sensor).toList())
        assertEquals(listOf(0L, 33_400L, 66_600L, 116_000L), times(true, sensor).toList())
    }

    @Test fun everyPictureFindsItsFrameAfterADrop() {
        // Frames 2 and 3 were lost while recording: the file has a gap, the table does not.
        val sensor = frames(0.0, 33.3, 133.3, 166.7, 200.0)
        for (real in listOf(false, true)) {
            val t = times(real, sensor)
            t.forEachIndexed { i, pts -> for (off in -11L..11L) assertEquals(i, VideoEncodingOptions.nearest(t, pts + off)) }
        }
        assertEquals(listOf(0L, 33_333L, 133_333L, 166_666L, 200_000L), times(false, sensor).toList())
    }

    @Test fun timesOutsideTheTakeGiveItsEnds() {
        val t = longArrayOf(0, 40, 100)
        assertEquals(0, VideoEncodingOptions.nearest(t, -5))
        assertEquals(1, VideoEncodingOptions.nearest(t, 69))
        assertEquals(2, VideoEncodingOptions.nearest(t, 71))
        assertEquals(2, VideoEncodingOptions.nearest(t, 999))
    }

    @Test fun keyFrameNames() {
        assertEquals(listOf("Every frame", "0.5 seconds", "1 second", "10 seconds", "2.25 seconds"),
            listOf(0f, 0.5f, 1f, 10f, 2.25f).map(VideoEncodingOptions::keyFrameLabel))
    }

    @Test fun anyTypedSecondsWork() {
        fun typed(t: String) = VideoEncodingOptions.parseKeyFrame(t)
        assertEquals(3f, typed("3"))
        assertEquals(0.5f, typed(" 0,5 "))
        assertEquals(1.33f, typed("1.3333"))
        assertEquals(0f, typed("0"))
        assertEquals(60f, typed("500"))
        for (bad in listOf("", ".", "1.2.3", "-1", "NaN")) assertEquals(null, typed(bad))
    }
}
