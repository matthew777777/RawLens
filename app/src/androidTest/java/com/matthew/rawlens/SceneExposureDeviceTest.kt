// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.camera2.*
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.roundToLong

/**
 * Learned scene meter on the phone (docs/refactor/scene-ae-v2.md).
 *
 * 1. Parity: the Python fixture (adb push to /data/local/tmp/scene-ae/parity.bin)
 *    gives the same features and EV on ART as on the JVM.
 * 2. Real RAW: the back camera's own AE exposure, then the same scene at
 *    -2 and +2 EV (manual). The meter runs on the production path
 *    (analyzeRaw + capture EV100). Shutter and ISO change the RAW level, so
 *    "capture offset + correction" (the final brightness) must agree.
 * 3. Cost: wall time per analyzeRaw call on the full RAW frame.
 *
 * Run: -e rawlensSceneAe true
 */
class SceneExposureDeviceTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private fun <T> CompletableFuture<T>.await(): T = get(20, TimeUnit.SECONDS)

    private fun enabled() = InstrumentationRegistry.getArguments().getString("rawlensSceneAe") == "true"

    @Test fun parityFixtureMatchesOnDevice() {
        assumeTrue("Pass -e rawlensSceneAe true", enabled())
        val file = File("/data/local/tmp/scene-ae/parity.bin")
        assumeTrue("adb push app/src/test/resources/scene-ae/parity.bin ${file.path}", file.canRead())
        val b = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4).also { b.get(it) }
        assertEquals("SAEP", String(magic))
        val n = b.int
        val nf = b.int
        assertEquals(SceneExposureModel.N_FEATURES, nf)
        repeat(n) { index ->
            val count = b.int
            val v = FloatArray(count) { b.float }
            val x = FloatArray(count) { b.float }
            val y = FloatArray(count) { b.float }
            val ev100 = b.double.takeIf { it.isFinite() }
            val sky = b.float.toDouble()
            val hasFocus = b.int == 1
            val fx = b.float
            val fy = b.float
            val expected = DoubleArray(nf) { b.double }
            val ev = b.double
            val f = SceneExposureModel.features(v, x, y, count, ev100, if (hasFocus) fx to fy else null, skyProtection = sky)
            for (i in f.indices) {
                val tol = if (i < SceneExposureModel.HIST_BINS) 2.0 / count else 1e-6
                assertEquals("case $index feature $i", expected[i], f[i], tol)
            }
            assertEquals("case $index ev", ev, SceneExposureModel.predict(expected), 1e-4)
            Log.i(TAG, "PARITY case $index ok ev=$ev")
        }
    }

    @Test fun realRawBracketsAgreeAndMeterIsCheap() {
        assumeTrue("Pass -e rawlensSceneAe true", enabled())
        instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.CAMERA").close()
        val thread = HandlerThread("scene-ae-device").apply { start() }
        val handler = Handler(thread.looper)
        val manager = context.getSystemService(CameraManager::class.java)
        val id = manager.cameraIdList.first { id ->
            val c = manager.getCameraCharacteristics(id)
            c[CameraCharacteristics.LENS_FACING] == CameraCharacteristics.LENS_FACING_BACK &&
                c[CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES]!!.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)
        }
        val c = manager.getCameraCharacteristics(id)
        val size = c[CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP]!!.getOutputSizes(ImageFormat.RAW_SENSOR)!!
            .maxBy { it.width.toLong() * it.height }
        val isoRange = c[CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE]!!
        val shutter = c[CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE]!!
        val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.RAW_SENSOR, 2)
        val report = StringBuilder("DEVICE ${android.os.Build.MODEL} camera=$id RAW=$size\n")
        var device: CameraDevice? = null
        var session: CameraCaptureSession? = null
        try {
            val opened = CompletableFuture<CameraDevice>()
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { if (!opened.complete(d)) d.close() }
                override fun onDisconnected(d: CameraDevice) { d.close(); opened.completeExceptionally(IllegalStateException("disconnected")) }
                override fun onError(d: CameraDevice, error: Int) { d.close(); opened.completeExceptionally(IllegalStateException("camera error $error")) }
            }, handler)
            device = opened.await()
            val configured = CompletableFuture<CameraCaptureSession>()
            @Suppress("DEPRECATION")
            device.createCaptureSession(listOf(reader.surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) { if (!configured.complete(s)) s.close() }
                override fun onConfigureFailed(s: CameraCaptureSession) { s.close(); configured.completeExceptionally(IllegalStateException("session rejected")) }
            }, handler)
            session = configured.await()
            fun capture(iso: Int?, ns: Long?): Pair<Image, TotalCaptureResult> {
                val imageFuture = CompletableFuture<Image>()
                val resultFuture = CompletableFuture<TotalCaptureResult>()
                reader.setOnImageAvailableListener({ source -> source.acquireNextImage()?.let { image ->
                    if (!imageFuture.complete(image)) image.close()
                } }, handler)
                val request = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(reader.surface)
                    set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                    set(CaptureRequest.CONTROL_AE_MODE, if (iso == null) CaptureRequest.CONTROL_AE_MODE_ON else CaptureRequest.CONTROL_AE_MODE_OFF)
                    if (iso != null) set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                    if (ns != null) set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns)
                }.build()
                session.capture(request, object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(s: CameraCaptureSession, q: CaptureRequest, r: TotalCaptureResult) { resultFuture.complete(r) }
                    override fun onCaptureFailed(s: CameraCaptureSession, q: CaptureRequest, f: CaptureFailure) { resultFuture.completeExceptionally(IllegalStateException("capture failed ${f.reason}")) }
                }, handler)
                val result = resultFuture.await()
                return imageFuture.await() to result
            }
            var aeIso = isoRange.clamp(100)
            var aeNs = shutter.clamp(10_000_000L)
            repeat(8) {
                val (image, result) = capture(null, null)
                image.close()
                aeIso = result[CaptureResult.SENSOR_SENSITIVITY]!!
                aeNs = result[CaptureResult.SENSOR_EXPOSURE_TIME]!!
            }
            val workspace = AdaptiveDevelopmentExposure.Workspace()
            val tuning = AdaptiveExposureTuning.fromOutputSettings(JpegOutputSettings())
            val finals = mutableListOf<Double>()
            val times = mutableListOf<Double>()
            for (stops in listOf(0, -2, 2)) {
                // Move the shutter first (keeps noise comparable), ISO only when the shutter is out of range.
                val wantNs = (aeNs * Math.pow(2.0, stops.toDouble())).roundToLong()
                val ns = shutter.clamp(wantNs)
                val iso = isoRange.clamp((aeIso * wantNs.toDouble() / ns).toInt())
                val (image, result) = capture(iso, ns)
                image.use {
                    val actualIso = result[CaptureResult.SENSOR_SENSITIVITY]!!
                    val actualNs = result[CaptureResult.SENSOR_EXPOSURE_TIME]!!
                    val offset = Math.log(actualIso.toDouble() * actualNs / (aeIso.toDouble() * aeNs)) / Math.log(2.0)
                    val metadata = RawFrameMetadataFactory.capture(id, image, c, result, 1)
                    val geometry = metadata.bufferGeometry as RawBufferGeometry.Supported
                    val layout = RawPlaneLayout(metadata.imageWidth, metadata.imageHeight, image.planes[0].rowStride,
                        image.planes[0].pixelStride, geometry.sensorOriginX, geometry.sensorOriginY)
                    val shading = RawPreDemosaicPipeline.lensShadingModel(metadata)
                    val capture = CaptureExposure.from(metadata)
                    var analysis: AdaptiveExposureResult? = null
                    repeat(6) { run ->
                        val started = System.nanoTime()
                        analysis = AdaptiveDevelopmentExposure.analyzeRaw(image.planes[0].buffer, layout,
                            metadata.normalizationOrNull()!!, geometry.processingCrop, shading, workspace, tuning, capture)
                        if (run > 0) times += (System.nanoTime() - started) / 1e6
                    }
                    val ev = analysis!!.correctionEv
                    assertTrue("finite EV at $stops", ev.isFinite())
                    finals += offset + ev
                    report.appendLine("BRACKET stops=$stops iso=$actualIso ns=$actualNs captureOffset=${"%.2f".format(offset)} " +
                        "correction=${"%.2f".format(ev)} final=${"%.2f".format(offset + ev)} sceneEv100=${"%.2f".format(analysis!!.sceneEv100)}")
                }
            }
            val spread = finals.max() - finals.min()
            val median = times.sorted()[times.size / 2]
            report.appendLine("FINAL_SPREAD ${"%.2f".format(spread)} EV  METER_MS median=${"%.2f".format(median)} max=${"%.2f".format(times.max())}")
            report.lines().forEach { Log.i(TAG, it) }
            File(context.getExternalFilesDir(null), "scene-ae-device.txt").writeText(report.toString())
            assertTrue("same scene at -2/0/+2 EV must land within 0.6 EV, spread $spread\n$report", spread < 0.6)
            assertTrue("meter median $median ms", median < 40.0)
        } finally {
            session?.close()
            device?.close()
            reader.close()
            thread.quitSafely()
        }
    }

    private companion object { const val TAG = "SceneAeDevice" }
}
