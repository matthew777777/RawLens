// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.annotation.SuppressLint
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** Opens a lens with RAW alone, takes a few frames and closes it. */
internal class RawAloneClose(private val manager: CameraManager) {
    /** How long closing took, or null when it hung. -1: no frames came, which says nothing about closing. */
    @SuppressLint("MissingPermission")
    fun visit(id: String): Long? {
        val thread = HandlerThread("close-check").apply { start() }
        val handler = Handler(thread.looper)
        val size = manager.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            .getOutputSizes(ImageFormat.RAW_SENSOR).maxBy { it.width.toLong() * it.height }
        val enough = CountDownLatch(5); val closed = CountDownLatch(1)
        val raw = ImageReader.newInstance(size.width, size.height, ImageFormat.RAW_SENSOR, 8)
        raw.setOnImageAvailableListener({ r -> r.acquireLatestImage()?.close(); enough.countDown() }, handler)
        var device: CameraDevice? = null
        manager.openCamera(id, object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) {
                device = camera
                camera.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR,
                    listOf(OutputConfiguration(raw.surface)), { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(session: CameraCaptureSession) {
                            session.setRepeatingRequest(camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(raw.surface) }.build(), null, handler)
                        }
                        override fun onConfigureFailed(session: CameraCaptureSession) = Unit
                    }))
            }
            override fun onDisconnected(camera: CameraDevice) = Unit
            override fun onError(camera: CameraDevice, error: Int) = Unit
            override fun onClosed(camera: CameraDevice) { closed.countDown() }
        }, handler)
        val streamed = enough.await(4, TimeUnit.SECONDS)
        val from = System.nanoTime()
        // A driver that hangs does so inside close().
        Thread { device?.close() }.start()
        if (device != null && !closed.await(5, TimeUnit.SECONDS)) return null
        raw.close(); thread.quitSafely()
        return if (streamed) (System.nanoTime() - from) / 1_000_000 else -1
    }
}
