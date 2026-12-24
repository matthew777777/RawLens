// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class AdaptivePreviewStrengthTest {
    @Test fun `strength rule matches saves in every exposure mode`() {
        val auto = JpegOutputSettings(adaptiveExposureAuto = true)
        assertEquals(1f, adaptivePreviewStrength(CaptureExposureMode.AUTO, auto), 0f)
        assertEquals(1f, adaptivePreviewStrength(CaptureExposureMode.ZSL, auto), 0f)
        val off = JpegOutputSettings(adaptiveExposureAuto = false)
        assertEquals(0f, adaptivePreviewStrength(CaptureExposureMode.AUTO, off), 0f)
        assertEquals(0f, adaptivePreviewStrength(CaptureExposureMode.ZSL, off), 0f)
        // PROGRAM / shutter priority: the meter sets brightness in full, like AUTO
        // (capture AE only picks shutter/ISO); the adaptive switch turns it off.
        assertEquals(1f, adaptivePreviewStrength(CaptureExposureMode.PROGRAM, auto), 0f)
        assertEquals(1f, adaptivePreviewStrength(CaptureExposureMode.SHUTTER_PRIORITY, auto), 0f)
        assertEquals(0f, adaptivePreviewStrength(CaptureExposureMode.PROGRAM, off), 0f)
        assertEquals(0f, adaptivePreviewStrength(CaptureExposureMode.SHUTTER_PRIORITY, off), 0f)
        assertEquals(0f, adaptivePreviewStrength(CaptureExposureMode.MANUAL, auto), 0f)
        // A profile with its own share (Find X9 Ultra) changes P and S only.
        for (mode in CaptureExposureMode.entries) {
            val expected = when (mode) {
                CaptureExposureMode.PROGRAM, CaptureExposureMode.SHUTTER_PRIORITY -> 0.5f
                CaptureExposureMode.MANUAL -> 0f
                else -> 1f
            }
            assertEquals(mode.name, expected, adaptivePreviewStrength(mode, auto, 0.5f), 0f)
            assertEquals(mode.name, 0f, adaptivePreviewStrength(mode, off, 0.5f), 0f)
        }
        assertEquals(1f, adaptivePreviewStrength(CaptureExposureMode.NIGHT, auto), 0f)
        assertEquals(0f, adaptivePreviewStrength(CaptureExposureMode.NIGHT, off), 0f)
    }

    @Test fun `night is its own mode off the wheel`() {
        // Appended last: saved ordinals of the wheel modes stay valid.
        assertEquals(CaptureExposureMode.entries.size - 1, CaptureExposureMode.NIGHT.ordinal)
        assertEquals(false, CaptureExposureMode.NIGHT in CaptureExposureMode.dialOrder)
        // Runs the Program AE engine, but not the user's PROGRAM profile.
        assertEquals(true, CaptureExposureMode.NIGHT.usesProgramAe)
        assertEquals(false, CaptureExposureMode.NIGHT.editsProgramProfile)
        assertEquals(true, CaptureExposureMode.PROGRAM.editsProgramProfile)
        assertEquals(2f, JpegOutputSettings(nightModeNightLook = 5f).resolvedForPlatform().nightModeNightLook, 0f)
    }
}
