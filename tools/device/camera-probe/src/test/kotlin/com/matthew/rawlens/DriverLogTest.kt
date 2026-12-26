// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DriverLogTest {
    @Test fun onlyCameraLinesAreKept() {
        for (tag in listOf("CamX    ", "CHIUSECASE", "CameraService", "Probe   ", "MotCamHal"))
            assertTrue(tag, DriverLog.system("12-26 14:08:41.296 29918 30373 I $tag: mode 0 selected"))
        for (tag in listOf("WhatsApp", "ActivityManager", "ChimeraModule", "NotificationService"))
            assertFalse(tag, DriverLog.system("12-26 14:08:41.296 29918 30373 I $tag: opened the camera"))
        assertFalse(DriverLog.system("--------- beginning of main"))
        assertTrue(DriverLog.kernel("[107313.327364] CAM_INFO: CAM-SENSOR: cam_sensor_handle_res_info: 248"))
        assertFalse(DriverLog.kernel("[107306.061691] [sar SX937x]: [INFO] enable cap sensor"))
    }
}
