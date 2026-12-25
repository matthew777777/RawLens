// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Any phone: the normal mode as video, RAW alone and beside a video stream. The mode key does nothing where it is unknown. */
@RunWith(AndroidJUnit4::class)
class ModeVideoDeviceTest {
    @Test fun normalMode() {
        val ins = InstrumentationRegistry.getInstrumentation(); val context = ins.targetContext
        ins.uiAutomation.grantRuntimePermission(context.packageName, android.Manifest.permission.CAMERA)
        val size = context.getSystemService(android.hardware.camera2.CameraManager::class.java).getCameraCharacteristics("0")
            .get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR).maxBy { it.width * it.height }
        for (video in listOf(0, 1080)) {
            val dng = File(context.getExternalFilesDir(null), "video-$video.dng")
            val t = ModeVideo.take(context, ModeVideo.Way("0", size.width, size.height, 30, 1, video), unlisted = false, risky = true, dng = dng) { false }
            Log.i("ModeVideoTest", "RESULT video=$video first=${t.first} frames=${t.modes.size} counted=${t.counted?.text} copied=${t.copied?.text} copyMs=${t.copyMs} " +
                "failures=${t.failures} ${t.width}x${t.height} ${t.layout} exposure=${t.exposure} light=${t.light?.cell} step=${t.light?.step} error=${t.error}")
            assertNull(t.error); assertNotNull(t.light); assertTrue(t.counted!!.frames > 60 && t.copied!!.frames > 30)
            // Beside video a phone may change to a 16:9 sensor mode (Redmi Note 15 Pro+: 2304 of 3060 rows).
            assertEquals(size.width, t.width); assertTrue(t.height in size.width * 9 / 16 - 8..size.height)
            assertTrue(dng.length() > t.width.toLong() * t.height * 2)
        }
    }
}
