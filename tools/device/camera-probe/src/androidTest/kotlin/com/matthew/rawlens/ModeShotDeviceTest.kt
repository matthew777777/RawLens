// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Any phone: a normal-mode picture and its dark frame. The DNG stays in the app's external files folder. */
@RunWith(AndroidJUnit4::class)
class ModeShotDeviceTest {
    @Test fun normalMode() {
        val ins = InstrumentationRegistry.getInstrumentation(); val context = ins.targetContext
        ins.uiAutomation.grantRuntimePermission(context.packageName, android.Manifest.permission.CAMERA)
        val size = context.getSystemService(android.hardware.camera2.CameraManager::class.java).getCameraCharacteristics("0")
            .get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR).maxBy { it.width * it.height }
        val s = ModeShot.take(context, "0", size.width, size.height, unlisted = false, dng = File(context.getExternalFilesDir(null), "shot.dng"))
        Log.i("ModeShotTest", "RESULT ${s.width}x${s.height} ${s.fill} exposure=${s.exposure} frames=${s.modes.size} block=${s.block} white=${s.white} " +
            "reported=${s.reportedBlack}/${s.reportedWhite} light=${s.light?.cell} dark=${s.dark?.cell} step=${s.light?.step} error=${s.error}")
        assertNull(s.error); assertNotNull(s.dark); assertNotNull(s.light)
    }
}
