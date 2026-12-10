// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.media.ImageReader

/**
 * The viewfinder's running RAW session, handed to a recorder instead of being
 * closed. Closing and reopening costs ~0.7 s per take (the sensor has to
 * restart), in which nothing is recorded. The receiver owns all three parts:
 * it either records from them or calls [close].
 */
internal class LiveVideoSession(
    val device: CameraDevice,
    val session: CameraCaptureSession,
    val reader: ImageReader,
    val readerImages: Int,
    /** Opened logical camera and the physical stream it carries (null = the camera itself). */
    val openCameraId: String,
    val physicalCameraId: String?,
) {
    /** True when a take on [route] at this RAW size can record from the session as it is. */
    fun fits(route: VideoCameraRoute, width: Int, height: Int, minReaderImages: Int): Boolean =
        readerImages >= minReaderImages && openCameraId == route.openCameraId && physicalCameraId == route.physicalCameraId &&
            reader.width == width && reader.height == height &&
            reader.imageFormat == android.graphics.ImageFormat.RAW_SENSOR

    fun close() {
        try { reader.setOnImageAvailableListener(null, null) } catch (_: Exception) {}
        try { session.close() } catch (_: Exception) {}
        try { device.close() } catch (_: Exception) {}
        try { reader.close() } catch (_: Exception) {}
    }

    companion object {
        /** A camera whose handed-over session delivered no frames: later takes reopen it. */
        private val rejected = java.util.Collections.synchronizedSet(HashSet<String>())
        fun reject(openCameraId: String) { rejected += openCameraId }
        fun allowed(openCameraId: String): Boolean = openCameraId !in rejected
    }
}
