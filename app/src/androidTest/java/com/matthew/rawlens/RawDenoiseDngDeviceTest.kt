// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.Bitmap
import android.util.Log
import androidx.exifinterface.media.ExifInterface
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Develops a user DNG through the camera's single-frame path ([RawDevelopmentCoordinator.developJpeg], where the
 * raw denoiser runs) with each denoise engine, default JPEG output (Sigmoid), and writes the JPEGs to the app's
 * external files dir (rawdn-dng/) for adb pull. Inputs in /data/local/tmp/rawdn-dng/:
 *  - in.dng: the DNG (metadata: colour, WB, ISO, exposure, orientation via [DngImportReader])
 *  - in.u16: its raw CFA codes, little-endian uint16, w x h (DNG black/white levels are passed as black / white args)
 *  - lsc.bin: optional lens shading, u32 rows, u32 cols, then rows x cols x (R, G-even, G-odd, B) float32
 * Args: -e black 64 -e white 1023 -e cfa GBRG -e engines CLASSIC_V1,OFF
 */
@RunWith(AndroidJUnit4::class)
class RawDenoiseDngDeviceTest {
    @Test fun developDngWithEachEngine() {
        val args = InstrumentationRegistry.getArguments()
        val dir = File("/data/local/tmp/rawdn-dng")
        val dng = File(dir, "in.dng")
        val raw = File(dir, "in.u16")
        assertTrue("push in.dng and in.u16 to $dir", dng.isFile && raw.isFile)
        val black = args.getString("black", "64").toFloat()
        val white = args.getString("white", "1023").toFloat()
        val cfa = BayerPattern.valueOf(args.getString("cfa", "GBRG"))
        val engines = args.getString("engines", "CLASSIC_V1,OFF").split(',')

        val image = DngImportReader.read(dng)
        val w = image.width
        val h = image.height
        val bytes = raw.readBytes()
        require(bytes.size == w * h * 2) { "in.u16 is ${bytes.size} bytes, expected ${w * h * 2}" }
        val plane = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.LITTLE_ENDIAN)
        plane.put(bytes).flip()
        val shading = File(dir, "lsc.bin").takeIf { it.isFile }?.readBytes()?.let { b ->
            val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
            val rows = bb.int
            val cols = bb.int
            LensShadingSnapshot(rows, cols, ImmutableFloatValues(FloatArray(rows * cols * 4) { bb.float }))
        }
        val metadata = image.frameMetadata(ExifInterface(dng)).copy(
            cameraId = "dng-device-test", rawPlaneRowStride = w * 2, rawPlanePixelStride = 2, cfaPattern = cfa,
            blackLevels = ImmutableFloatValues(floatArrayOf(black, black, black, black)), whiteLevel = white,
            lensShadingAlreadyApplied = shading == null, lensShadingMap = shading,
            // Camera2 RGGB gains, as the camera supplies per shot: 1 / AsShotNeutral.
            wbGains = image.tags[50728]?.let { n -> ImmutableFloatValues(floatArrayOf(
                (n[1] / n[0]).toFloat(), 1f, 1f, (n[1] / n[2]).toFloat())) }
        )
        val look = JpegOutputSettings()
        val out = File(InstrumentationRegistry.getInstrumentation().targetContext.getExternalFilesDir(null), "rawdn-dng")
        out.mkdirs()
        val coordinator = RawDevelopmentCoordinator(InstrumentationRegistry.getInstrumentation().targetContext)
        try {
            for (name in engines) {
                val denoise = if (name == "OFF") RawDenoiseSettings() else
                    RawDenoiseSettings(enabled = true, engine = RawDenoiseSettings.Engine.valueOf(name))
                val settings = RawDevelopmentSettings(
                    exposureEv = image.tags[50730]?.first() ?: 0.0,
                    denoise = DenoiseSettings(rawDenoise = denoise),
                    adaptiveExposureStrength = if (look.adaptiveExposureAuto) 1f else 0f,
                    adaptiveExposureTuning = AdaptiveExposureTuning.fromOutputSettings(look)
                )
                val t0 = System.nanoTime()
                plane.rewind()
                val developed = coordinator.developJpeg(plane, metadata, settings, look)
                val ms = (System.nanoTime() - t0) / 1_000_000
                try {
                    File(out, "$name.jpg").outputStream().use { developed.bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                } finally {
                    developed.bitmap.recycle()
                    developed.gainmap?.recycle()
                }
                Log.i(TAG, "engine=$name developMs=$ms tone=${look.toneMapper.label} orientation=${metadata.exifOrientation}")
            }
        } finally {
            coordinator.close()
        }
    }

    private companion object { const val TAG = "RawDenoiseDngTest" }
}
