// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import java.io.IOException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Photos of a camera whose sensor mode [ForcedMode] holds (Motorola Signature 48 MP, sensor mode 0). RAW alone in an
 * ordinary session, as in the RawLens Probe run of 2026-12-24. Blocking; the caller has closed its own camera.
 */
internal object RootedPhoto {
    private const val TAG = "RootedPhoto"
    private const val MODE = "com.qti.sensorbps.mode_index"
    /** White balance starts from nothing in a new session; the exposure and focus are already fixed. */
    private const val SETTLE_MIN_MS = 500L
    private const val SETTLE_MAX_MS = 1500L

    data class Shot(val iso: Int, val exposureNs: Long, /** Diopters. */ val focus: Float?, val ois: Int?)

    /** Pure: does the frame come from the forced mode? A phone that does not name its mode is judged by the picture. */
    fun rightMode(reported: String?, forced: Int): Boolean = reported == null || reported.trim() == "$forced"

    /** [count] photos, one after another; [keep] gets each while it is open and must copy it. */
    @SuppressLint("MissingPermission")
    fun take(context: Context, cameraId: String, photo: LensPhoto, shot: Shot, count: Int = 1, keep: (Image, TotalCaptureResult) -> Unit) {
        val forced = requireNotNull(photo.rootMode)
        val thread = HandlerThread("rooted-photo").apply { start() }
        val handler = Handler(thread.looper)
        val lost = AtomicReference<String>()
        var device: CameraDevice? = null; var session: CameraCaptureSession? = null; var reader: ImageReader? = null
        try {
            val manager = context.getSystemService(CameraManager::class.java)
            val opened = CountDownLatch(1)
            manager.openCamera(cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { device = d; opened.countDown() }
                override fun onDisconnected(d: CameraDevice) { lost.set("camera disconnected"); d.close(); opened.countDown() }
                override fun onError(d: CameraDevice, code: Int) { lost.set("camera error $code"); d.close(); opened.countDown() }
            }, handler)
            if (!opened.await(5, TimeUnit.SECONDS)) throw IOException("camera did not open")
            val cam = device ?: throw IOException(lost.get() ?: "camera did not open")
            val images = ImageReader.newInstance(photo.width, photo.height, ImageFormat.RAW_SENSOR, photo.buffers,
                RawSizePreferenceStore.VENDOR_READER_USAGE).also { reader = it }
            val ready = CountDownLatch(1)
            cam.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, listOf(OutputConfiguration(images.surface)),
                { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) { session = s; ready.countDown() }
                    override fun onConfigureFailed(s: CameraCaptureSession) { ready.countDown() }
                }))
            if (!ready.await(5, TimeUnit.SECONDS)) throw IOException(lost.get() ?: "session timed out")
            val s = session ?: throw IOException(lost.get() ?: "session refused")
            val advertised = manager.getCameraCharacteristics(cameraId).get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)

            fun request(template: Int, tag: String) = cam.createCaptureRequest(template).apply {
                addTarget(images.surface); setTag(tag)
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, shot.exposureNs); set(CaptureRequest.SENSOR_SENSITIVITY, shot.iso)
                set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(33_333_333L, shot.exposureNs))
                if (shot.focus != null && advertised?.contains(CaptureRequest.CONTROL_AF_MODE_OFF) == true) {
                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF); set(CaptureRequest.LENS_FOCUS_DISTANCE, shot.focus)
                }
                shot.ois?.let { set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, it) }
            }.build()
            val results = ConcurrentHashMap<Long, TotalCaptureResult>()
            val whiteBalance = AtomicReference<Int>(); val failed = AtomicReference<String>()
            val callback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(c: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    whiteBalance.set(result.get(CaptureResult.CONTROL_AWB_STATE))
                    if (r.tag == STILL) result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { results[it] = result }
                }
                override fun onCaptureFailed(c: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) {
                    if (r.tag == STILL) failed.set("the photo failed (${f.reason})")
                }
            }
            s.setRepeatingRequest(request(CameraDevice.TEMPLATE_PREVIEW, "settle"), callback, handler)
            val from = SystemClock.elapsedRealtime(); var frames = 0
            val patience = shot.exposureNs / 1_000_000 * 4 + 5000
            while (lost.get() == null) {
                images.acquireNextImage()?.let { it.close(); frames++ } ?: Thread.sleep(3)
                val time = SystemClock.elapsedRealtime() - from
                val balanced = whiteBalance.get() == CaptureResult.CONTROL_AWB_STATE_CONVERGED
                if (frames >= 3 && time >= SETTLE_MIN_MS && (balanced || time >= SETTLE_MAX_MS)) break
                if (frames < 3 && time > patience) throw IOException("no frame arrived")
            }
            s.stopRepeating()
            val still = request(CameraDevice.TEMPLATE_STILL_CAPTURE, STILL)
            fun one() {
                results.clear()
                s.capture(still, callback, handler)
                val end = SystemClock.elapsedRealtime() + patience + shot.exposureNs / 1_000_000 * photo.buffers
                // Settling frames still arrive first; only the photo's own result has its timestamp.
                var held: Image? = null
                try {
                    while (SystemClock.elapsedRealtime() < end && lost.get() == null && failed.get() == null) {
                        if (held == null) held = images.acquireNextImage()
                        val img = held
                        if (img == null) { Thread.sleep(3); continue }
                        val result = results[img.timestamp]
                        if (result != null) {
                            val mode = runCatching { result.keys.firstOrNull { it.name == MODE }?.let(result::get)?.toString() }.getOrNull()
                            Log.i(TAG, "photo of camera $cameraId ${img.width}x${img.height}, sensor mode ${mode ?: "?"}, white balance ${whiteBalance.get()}")
                            if (!rightMode(mode, forced)) throw IOException("the sensor stayed in mode $mode")
                            keep(img, result)
                            return
                        }
                        // Older than the photo, or its result is still on the way.
                        if (results.isNotEmpty()) { img.close(); held = null } else {
                            images.acquireNextImageOrNull()?.let { newer -> img.close(); held = newer } ?: Thread.sleep(3)
                        }
                    }
                } finally { runCatching { held?.close() } }
                throw IOException(lost.get() ?: failed.get() ?: "no photo arrived")
            }
            repeat(count) { one() }
        } finally {
            runCatching { session?.close() }
            runCatching { device?.close() }
            runCatching { reader?.close() }
            thread.quitSafely()
        }
    }

    private const val STILL = "still"
    private fun ImageReader.acquireNextImageOrNull(): Image? = try { acquireNextImage() } catch (_: IllegalStateException) { null }
}
