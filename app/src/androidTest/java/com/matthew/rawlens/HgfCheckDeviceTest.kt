// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** The HGF start check on a real GPU, and AMaZE taking over when it does not pass. */
class HgfCheckDeviceTest {
    private val context: Context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val prefs get() = context.getSharedPreferences("hgf_check", Context.MODE_PRIVATE)

    private fun forget() {
        HgfCheck::class.java.getDeclaredField("passed").apply { isAccessible = true }.set(HgfCheck, null)
        HgfCheck::class.java.getDeclaredField("photoFailures").apply { isAccessible = true }.setInt(HgfCheck, 0)
    }

    @Test fun passesOnceAndIsRemembered() {
        prefs.edit().clear().commit(); forget()
        val amaze = Gles31AmazeProcessor(context)
        try {
            assertTrue(HgfCheck.usable(context, amaze))
            val saved = prefs.getString("state", null)!!
            assertTrue(saved, saved.endsWith("|1|1"))
            // Two crashes during the check leave this behind: no third try, no HGF.
            forget(); prefs.edit().putString("state", saved.removeSuffix("|1|1") + "|2|0").commit()
            assertFalse(HgfCheck.usable(context, amaze))
            // Two photos that needed AMaZE switch HGF off for this run.
            forget(); prefs.edit().putString("state", saved).commit()
            assertTrue(HgfCheck.usable(context, amaze))
            repeat(2) { HgfCheck.photoFailed() }
            assertFalse(HgfCheck.usable(context, amaze))
        } finally { amaze.close(); forget() }
        assertEquals("|1|1", prefs.getString("state", null)!!.takeLast(4))
    }

    /** The default photo route uses HGF and looks like AMaZE's; when HGF breaks half way, AMaZE still delivers. */
    @Test fun defaultPhotoAndFailureHalfWay() {
        val w = 1280; val h = 1024
        val m = metadata(w, h, w * 2, BayerPattern.GRBG, RawCrop(0, 0, w, h))
        val rgb = floatArrayOf(0.12f, 0.25f, 0.15f)
        val plane = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        for (y in 0 until h) for (x in 0 until w)
            plane.putShort((y * w + x) * 2, (64 + 959 * rgb[BayerPattern.GRBG.colorOrdinalAt(x, y)] * (0.5f + 1.5f * x / w) + 0.5f).toInt().toShort())
        fun pixels(c: RawDevelopmentCoordinator, look: JpegOutputSettings): IntArray {
            val b = c.developJpeg(plane, m, RawDevelopmentSettings(), look).bitmap
            return IntArray(w * h).also { b.getPixels(it, 0, w, 0, 0, w, h); b.recycle() }
        }
        val look = JpegOutputSettings(ultraHdr = false, displayP3 = false)
        assertEquals(JpegDemosaic.HGF, look.demosaic)
        fun difference(a: IntArray, b: IntArray) = a.indices.sumOf { i ->
            (0..2).sumOf { c -> kotlin.math.abs((a[i] shr 8 * c and 255) - (b[i] shr 8 * c and 255)) } } / (3.0 * a.size)
        prefs.edit().clear().commit(); forget()
        val coordinator = RawDevelopmentCoordinator(context)
        try {
            val hgf = pixels(coordinator, look)
            val amaze = pixels(coordinator, look.copy(demosaic = JpegDemosaic.AMAZE))
            val d = difference(hgf, amaze)
            Log.i("HgfCheck", "default photo vs AMaZE: mean difference $d levels")
            assertTrue("mean difference $d", d < 2.0)
            var calls = 0
            val result = coordinator.develop(plane, m, RawDevelopmentSettings(), look, allowOutputFusion = false) {
                if (++calls == 1) throw IllegalStateException("made to fail") else "delivered"
            }
            assertEquals("delivered", result); assertEquals(2, calls)
            // The rebuilt session still develops the same photo, with HGF again.
            assertEquals(0.0, difference(hgf, pixels(coordinator, look)), 0.01)
        } finally { coordinator.close(); forget() }
    }

    private fun metadata(w: Int, h: Int, stride: Int, pattern: BayerPattern, crop: RawCrop) = RawFrameMetadata(
        cameraId = "0", timestampNanos = 100, frameNumber = 1, imageWidth = w, imageHeight = h,
        imageCrop = IntRectSnapshot(0, 0, w, h), rawPlaneCount = 1, rawPlaneRowStride = stride,
        rawPlanePixelStride = 2, exifOrientation = 1, sensorOrientationDegrees = 0,
        // No ISO: the synthetic noise must not enter the learned model.
        sensitivityIso = null, exposureTimeNanos = 10_000_000, frameDurationNanos = null,
        rollingShutterSkewNanos = 0, cfaPattern = pattern,
        rawDevelopmentUnsupportedReason = null,
        blackLevels = ImmutableFloatValues(FloatArray(4) { 64f }),
        blackLevelSource = BlackLevelSource.STATIC, whiteLevel = 1023f,
        whiteLevelSource = WhiteLevelSource.STATIC, pixelArraySize = w to h,
        activeArray = IntRectSnapshot(0, 0, w, h), preCorrectionActiveArray = null,
        rawCropRegion = null, bufferGeometry = RawBufferGeometry.Supported(0, 0, crop, "test"),
        lensShadingAlreadyApplied = true, lensShadingMap = null, hotPixels = emptyList(),
        wbGains = ImmutableFloatValues(floatArrayOf(2f, 1f, 1f, 1.5f)),
        neutralColorPoint = ImmutableDoubleValues(doubleArrayOf(0.5, 1.0, 2.0 / 3.0)), colorCorrectionTransform = null,
        colorMatrix1 = null, colorMatrix2 = null, cameraCalibration1 = null, cameraCalibration2 = null,
        forwardMatrix1 = ImmutableDoubleValues(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)), forwardMatrix2 = null,
        referenceIlluminant1 = 21, referenceIlluminant2 = null, noiseProfile = null, sensorPixelMode = null,
        rawBinningFactorUsed = false, activePhysicalCameraId = "wide", afState = 2, aeState = 2, lensState = 0
    )
}
