// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * What does the phone say about its own colours? Logs the matrices of every lens, the matrix the camera uses in lamp light and
 * daylight, and the names of maker keys that sound like colour. Some Pixels publish plain sRGB as their matrix. Runs only with `-e cameraColour true`.
 */
class CameraColourDeviceTest {
    private val manager = InstrumentationRegistry.getInstrumentation().targetContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val handler = Handler(HandlerThread("colour").apply { start() }.looper)

    @Test fun logColours() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("cameraColour") == "true")
        InstrumentationRegistry.getInstrumentation().run { uiAutomation.grantRuntimePermission(targetContext.packageName, Manifest.permission.CAMERA) }
        val shown = manager.cameraIdList.toList()
        val all = (shown + shown.flatMap { manager.getCameraCharacteristics(it).physicalCameraIds }).distinct()
        for (id in all) runCatching {
            val c = manager.getCameraCharacteristics(id)
            log("$id lens=${c.get(CameraCharacteristics.LENS_FACING)} f=${c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.toList()} " +
                "size=${c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)} cfa=${c.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)} " +
                "light=${c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1)},${c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)}")
            log("$id CM1 ${c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)}")
            log("$id CM2 ${c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2)}")
            log("$id FM1 ${c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1)}")
            log("$id CC1 ${c.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1)}")
            c.keys.map { it.name }.filter { !it.startsWith("android.") }.forEach { log("$id maker key $it") }
        }.onFailure { log("$id $it") }
        for (id in shown) {
            // The lens behind each stream sends its own matrix; a phone may not give every lens alone.
            val lenses = listOf<String?>(null) + if (android.os.Build.VERSION.SDK_INT >= 29) manager.getCameraCharacteristics(id).physicalCameraIds else emptySet()
            for (lens in lenses) runCatching { frame(id, lens) }.onFailure { log("$id/$lens frame $it") }
        }
    }

    /** The camera's own matrix under its lamp light (2), daylight (5) and cloudy (6) presets, and left to itself (1). */
    @SuppressLint("MissingPermission")
    private fun frame(id: String, lens: String?) {
        val c = manager.getCameraCharacteristics(lens ?: id)
        if (c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(ImageFormat.YUV_420_888)?.any { it.width == 640 && it.height == 480 } != true) {
            log("$id/$lens has no small picture"); return
        }
        val lights = listOf(1, 2, 5, 6).filter { it in (manager.getCameraCharacteristics(id).get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES) ?: intArrayOf()) }
        val done = CountDownLatch(1)
        val closed = CountDownLatch(1)
        val reader = ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 3)
        reader.setOnImageAvailableListener({ r -> r.acquireLatestImage()?.close() }, handler)
        var device: CameraDevice? = null
        manager.openCamera(id, object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) {
                device = camera
                val output = OutputConfiguration(reader.surface).apply { if (lens != null) setPhysicalCameraId(lens) }
                camera.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, listOf(output), { handler.post(it) },
                    object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(session: CameraCaptureSession) = light(session, 0)
                        override fun onConfigureFailed(session: CameraCaptureSession) { log("$id/$lens refused"); done.countDown() }

                        private fun light(session: CameraCaptureSession, index: Int) {
                            if (index == lights.size) { done.countDown(); return }
                            var count = 0
                            val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                addTarget(reader.surface); set(CaptureRequest.CONTROL_AWB_MODE, lights[index])
                            }.build()
                            session.setRepeatingRequest(request, object : CameraCaptureSession.CaptureCallback() {
                                override fun onCaptureCompleted(s: CameraCaptureSession, q: CaptureRequest, total: TotalCaptureResult) {
                                    if (++count != 20) return
                                    @Suppress("DEPRECATION")
                                    val r: CaptureResult = lens?.let { total.physicalCameraResults[it] } ?: total
                                    log("LIGHT $id/$lens own=${r !== total} f=${r.get(CaptureResult.LENS_FOCAL_LENGTH)} awb=${lights[index]} " +
                                        "CCM ${r.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)} neutral ${r.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.toList()}")
                                    light(s, index + 1)
                                }
                            }, handler)
                        }
                    }))
            }
            override fun onDisconnected(camera: CameraDevice) { done.countDown() }
            override fun onError(camera: CameraDevice, error: Int) { log("$id/$lens error $error"); done.countDown() }
            override fun onClosed(camera: CameraDevice) { closed.countDown() }
        }, handler)
        if (!done.await(8, TimeUnit.SECONDS)) log("$id/$lens no frame")
        device?.close()
        closed.await(3, TimeUnit.SECONDS)
        reader.close()
    }

    private fun log(text: String) { Log.i("CameraColour", text) }
}
