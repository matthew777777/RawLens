// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens
import org.junit.Assert.*
import org.junit.Test
class VendorSensorModePolicyTest {
    private val mode = VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, VendorKeyScope.REQUEST, "8")
    @Test fun `high rate mode starts only after RAW then retains saved profile`() {
        val profile = VendorKeyProfile(listOf(mode), rawPreviewFps = 60)
        assertTrue(VendorSensorModePolicy.startupProfile(profile, false).requestEntries().isEmpty())
        assertEquals(profile, VendorSensorModePolicy.startupProfile(profile, true))
        assertEquals(listOf(mode), profile.entries)
    }
    @Test fun `in sensor zoom starts at 1x and zooms after the first frame`() {
        val zoom = VendorKeyEntry(VendorSensorModePolicy.ZOOM_RATIO, VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "2.0")
        val profile = VendorKeyProfile(listOf(zoom, VendorKeyEntry("org.codeaurora.qcamera3.sessionParameters.EnableInsensorZoom",
            VendorKeyType.INT, VendorKeyScope.REQUEST, "1")))
        assertTrue(zoom in profile.entries && VendorSensorModePolicy.staged(profile))
        assertEquals(profile.entries - zoom, VendorSensorModePolicy.startupProfile(profile, false).entries)
        assertEquals(profile, VendorSensorModePolicy.startupProfile(profile, true))
        // Zoom without the in-sensor switch is sent at once, as before.
        assertFalse(VendorSensorModePolicy.staged(VendorKeyProfile(listOf(zoom))))
    }
    @Test fun `normal keys session scope and other modes are unchanged`() {
        for (entry in listOf(mode.copy(scope = VendorKeyScope.SESSION), mode.copy(value = "1"),
            mode.copy(enabled = false), mode.copy(name = "vivo.control.forceSensorMode"))) {
            val profile = VendorKeyProfile(listOf(entry), rawPreviewFps = 60)
            assertEquals(profile, VendorSensorModePolicy.startupProfile(profile, false))
        }
        assertEquals(VendorKeyProfile(listOf(mode)),
            VendorSensorModePolicy.startupProfile(VendorKeyProfile(listOf(mode)), false))
    }
}
