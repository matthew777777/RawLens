// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.HardwareBuffer
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Range
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Plain Camera2 without the app: which kind of session survives quick lens switches? The OnePlus 10T's camera driver
 * hangs while closing the lens opened after its ultra-wide, and stays broken until a restart (2026-12-25), so the ways
 * run in the given order and the first hang ends the test.
 * Runs only with the arguments rawlensSwitchWays (raw10, raw16, raw10+preview, raw16+preview, preview) and rawlensSwitchLenses.
 */
class LensSwitchDeviceTest {
    private val manager = InstrumentationRegistry.getInstrumentation().targetContext
        .getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val thread = HandlerThread("switch").apply { start() }
    private val handler = Handler(thread.looper)

    @Test fun quickSwitches() {
        val args = InstrumentationRegistry.getArguments()
        val ways = args.getString("rawlensSwitchWays")
        assumeTrue(ways != null)
        InstrumentationRegistry.getInstrumentation().run {
            uiAutomation.grantRuntimePermission(targetContext.packageName, Manifest.permission.CAMERA)
        }
        val lenses = args.getString("rawlensSwitchLenses")!!.split('-')
        for (way in ways!!.split('-')) for ((step, id) in lenses.withIndex()) {
            val ok = visit(id, way)
            Log.i(TAG, "SWITCH $way step=$step lens=$id ${if (ok) "ok" else "HANG"}")
            // rawlensSwitchGoOn: compare all ways on a phone where some give no frames at all.
            if (args.getString("rawlensSwitchGoOn") != "true") assertTrue("$way hangs at step $step, lens $id", ok)
        }
        Log.i(TAG, "SWITCH all ways ok")
    }

    @SuppressLint("MissingPermission")
    private fun visit(id: String, wayAndKeys: String): Boolean {
        // raw16~shading~hot: the way, then request settings of the app to add
        val way = wayAndKeys.substringBefore('~')
        val keys = wayAndKeys.split('~').drop(1).let { if (it == listOf("all")) KEYS else it }
        val map = manager.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        val format = if (way.startsWith("raw10")) ImageFormat.RAW10 else ImageFormat.RAW_SENSOR
        val size = map.getOutputSizes(format).maxBy { it.width.toLong() * it.height }
        val images = AtomicInteger()
        val enough = CountDownLatch(IMAGES)
        val raw = ImageReader.newInstance(size.width, size.height, format, 16)
        raw.setOnImageAvailableListener({ r -> r.acquireLatestImage()?.close(); images.incrementAndGet(); enough.countDown() }, handler)
        val preview = if (way.endsWith("preview")) {
            val p = map.getOutputSizes(SurfaceTexture::class.java)
                .filter { it.width <= 1440 && it.width * 3 == it.height * 4 }.maxBy { it.width }
            ImageReader.newInstance(p.width, p.height, ImageFormat.PRIVATE, 4, HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE).apply {
                setOnImageAvailableListener({ r ->
                    r.acquireLatestImage()?.close()
                    if (way == "preview") { images.incrementAndGet(); enough.countDown() }
                }, handler)
            }
        } else null
        val closed = CountDownLatch(1)
        val gone = CountDownLatch(1)
        var device: CameraDevice? = null
        val outputs = listOfNotNull(raw.surface.takeIf { way != "preview" }, preview?.surface)
        manager.openCamera(id, object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) {
                device = camera
                val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    outputs.forEach(::addTarget)
                    set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(15, 30))
                    val c = manager.getCameraCharacteristics(id)
                    if ("shading" in keys) set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, 1)
                    if ("hot" in keys) set(CaptureRequest.STATISTICS_HOT_PIXEL_MAP_MODE, true)
                    if ("dist" in keys) set(CaptureRequest.DISTORTION_CORRECTION_MODE, 0)
                    if ("face" in keys) set(CaptureRequest.STATISTICS_FACE_DETECT_MODE,
                        c.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES)!!.max())
                    if ("zsl" in keys) set(CaptureRequest.CONTROL_CAPTURE_INTENT, CaptureRequest.CONTROL_CAPTURE_INTENT_ZERO_SHUTTER_LAG)
                    if ("ae" in keys) c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!.let {
                        set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(android.hardware.camera2.params.MeteringRectangle(
                            it.width() / 4, it.height() / 4, it.width() / 2, it.height() / 2, 1000)))
                    }
                    if ("cleared" in keys) {   // the app takes these two template entries out
                        set(CaptureRequest.COLOR_CORRECTION_GAINS, null)
                        set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, null)
                    }
                    if ("states" in keys) {
                        set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                        set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
                        set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER, CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER_IDLE)
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                        set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, 0)
                        set(CaptureRequest.CONTROL_AE_LOCK, false)
                        set(CaptureRequest.CONTROL_AWB_LOCK, false)
                        set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
                        set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                    }
                    if ("colour" in keys) set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_FAST)
                }.build()
                camera.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR,
                    outputs.map(::OutputConfiguration), { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(session: CameraCaptureSession) { session.setRepeatingRequest(request, null, handler) }
                        override fun onConfigureFailed(session: CameraCaptureSession) { Log.w(TAG, "SWITCH $way lens=$id refused") }
                    }).apply { sessionParameters = request })
            }
            override fun onDisconnected(camera: CameraDevice) { gone.countDown() }
            override fun onError(camera: CameraDevice, error: Int) { Log.w(TAG, "SWITCH $way lens=$id error $error"); gone.countDown() }
            override fun onClosed(camera: CameraDevice) { closed.countDown() }
        }, handler)
        val streamed = enough.await(5, TimeUnit.SECONDS)
        val start = System.nanoTime()
        // The driver's shutdown runs inside close(): a hang must not hold the test.
        Thread { device?.close() }.start()
        val ended = device != null && closed.await(3, TimeUnit.SECONDS) && gone.count == 1L
        Log.i(TAG, "SWITCH $wayAndKeys lens=$id ${size.width}x${size.height} images=$images streamed=$streamed closed=$ended in ${(System.nanoTime() - start) / 1_000_000} ms")
        if (ended) { raw.close(); preview?.close() }
        return streamed && ended
    }

    private companion object {
        const val TAG = "PhoneStress"
        val KEYS = listOf("shading", "hot", "dist", "face", "zsl", "ae", "colour", "cleared", "states")
        /** The stress test switched after five images too. */
        const val IMAGES = 5
    }
}
