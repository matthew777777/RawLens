// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Test
import org.junit.runner.RunWith

/** The DNG of "Take photos", from a plain RAW16 and a plain RAW10 stream of camera 0. */
@RunWith(AndroidJUnit4::class)
class LensPhotoDeviceTest {
    @Test fun aPhotoIsSavedFromEachFormat() {
        val app = InstrumentationRegistry.getInstrumentation().targetContext
        InstrumentationRegistry.getInstrumentation().uiAutomation.grantRuntimePermission(app.packageName, android.Manifest.permission.CAMERA)
        val chars = app.getSystemService(CameraManager::class.java).getCameraCharacteristics("0")
        val raw = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!.getOutputSizes(ImageFormat.RAW_SENSOR).maxBy { it.width * it.height }
        val size = MtkImgsensorElf.Size(raw.width, raw.height)
        for (packed in listOf(false, true)) {
            val route = RootSensorScan.Route(if (packed) "RAW10" else "RAW16", raw10 = packed)
            val a = SensorModeProbe.Attempt(RootSensorScan.Candidate("test", RootSensorScan.NO_MODE, "$size", "", listOf(route), emptyList(), listOf("0"), size), route, "0", size, false)
            val file = File(app.getExternalFilesDir(null), if (packed) "raw10.dng" else "raw16.dng")
            var got: MtkImgsensorElf.Size? = null
            SensorModeProbe.run(app, listOf(a), onPicture = { _, p ->
                file.outputStream().buffered(1 shl 20).use { ProbeSession.writeDng(it, p, "test") }
                assertNotNull(p.result); got = MtkImgsensorElf.Size(p.width, p.height)
            }) {}
            assertEquals(size, got)
        }
    }
}
