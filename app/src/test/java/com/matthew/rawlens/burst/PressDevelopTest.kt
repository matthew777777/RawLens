// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** A burst CRAW merged later develops like the photo the camera saved at the press. */
class PressDevelopTest {
    private fun stored(press: PressDevelop) =
        PressDevelop.from(JSONObject().put("width", 4080).put(PressDevelop.KEY, press.toJson()).toString())!!

    @Test fun everythingFromThePressComesBack() {
        val press = PressDevelop(CaptureExposureMode.SHUTTER_PRIORITY, 0.5f, -1.0, 2.0, 0.25f to 0.75f, 3.5f)
        assertEquals(press, stored(press))
        val plain = PressDevelop(CaptureExposureMode.AUTO)
        assertEquals(plain, stored(plain))
    }

    @Test fun offlineMergeUsesThePress() {
        val press = PressDevelop(CaptureExposureMode.PROGRAM, 1f, 0.7, focus = 0.2f to 0.3f)
        val inputs = BurstMergeRunner.Inputs().atPress(press)
        val develop = inputs.mergedRgbDevelopment()
        assertEquals(1f, develop.adaptiveExposureStrength, 0f)
        assertEquals(AdaptiveExposureTuning.fromOutputSettings(inputs.jpeg, 0.2f to 0.3f, 0.7), develop.adaptiveExposureTuning)
        // Manual photos stay as shot; the export switch still turns the meter off everywhere.
        assertEquals(0f, BurstMergeRunner.Inputs().atPress(PressDevelop(CaptureExposureMode.MANUAL))
            .mergedRgbDevelopment().adaptiveExposureStrength, 0f)
        assertEquals(0f, BurstMergeRunner.Inputs(jpeg = JpegOutputSettings(adaptiveExposureAuto = false)).atPress(press)
            .mergedRgbDevelopment().adaptiveExposureStrength, 0f)
    }

    @Test fun nightKeepsItsOwnLook() {
        val look = JpegOutputSettings(sceneMeterNightLook = 1f, nightModeNightLook = 0.4f)
        val night = PressDevelop(CaptureExposureMode.NIGHT, nightLux = 2f)
        assertEquals(0.4f, night.look(look).sceneMeterNightLook, 0f)
        val mapped = night.look(look.copy(nightModeToneMapping = true))
        assertTrue(mapped.nightToneMapping)
        assertEquals(2f, mapped.nightToneMapLux, 0f)
        assertEquals(1f, PressDevelop(CaptureExposureMode.AUTO).look(look).sceneMeterNightLook, 0f)
    }

    @Test fun olderTakesHaveNone() {
        assertNull(PressDevelop.from("{\"width\":4080}"))
        assertNull(PressDevelop.from("{\"rawlensPress\":{\"exposureMode\":\"SOMETHING\"}}"))
    }
}
