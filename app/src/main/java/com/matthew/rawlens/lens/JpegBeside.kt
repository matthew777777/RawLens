// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.media.ImageReader
import android.os.Handler
import android.view.Surface

/**
 * [LensPhoto.jpegBeside]: a full-size JPEG and a normal RAW that nobody reads. On a vivo X300 Pro the rear 50 MP RAW holds a picture only
 * in this company, asked for the way vivo's own camera does (RawLens Probe 2.00, 2026-12-26). The outputs keep vivo's order: preview,
 * full RAW, full JPEG, normal RAW, because streamsUsage names them by place.
 */
internal class JpegBeside(photo: LensPhoto, rawWidth: Int, rawHeight: Int, handler: Handler) : AutoCloseable {
    private val readers = ArrayList<ImageReader>()
    /** After the preview and the photo in the session, beside the photo in its request. */
    val surfaces: List<Surface>

    init {
        fun reader(width: Int, height: Int, format: Int) = ImageReader.newInstance(width, height, format, 2).also { r ->
            readers += r
            r.setOnImageAvailableListener({ while (true) (runCatching { it.acquireNextImage() }.getOrNull() ?: break).close() }, handler)
        }.surface
        try {
            surfaces = listOf(reader(photo.width, photo.height, ImageFormat.JPEG), reader(rawWidth, rawHeight, ImageFormat.RAW_SENSOR))
        } catch (e: Exception) { close(); throw e }
    }

    override fun close() {
        readers.forEach { r -> r.setOnImageAvailableListener(null, null); runCatching { r.close() } }
        readers.clear()
    }

    companion object {
        /**
         * The preview of the photo session at the lowest ISO; the photo names its own exposure. vivo decides by the ISO of this preview:
         * above 500 only a quarter of the photo is filled, while a photo at ISO 640 after a preview at ISO 100 is full (test notes of
         * PredatorWoah/rawr-x300Pro, docs/vivo-x300-pro.md, V2514, 2026-12-26).
         */
        fun lowIsoPreview(b: CaptureRequest.Builder, c: CameraCharacteristics?) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, PREVIEW_NS)
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, FRAME_NS)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, previewIso(c?.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.lower))
        }

        /**
         * Autofocus stays on from this preview through the photo. A focus distance asked for by number lands a fixed step too near on the
         * X300 Pro (+0.432 on the main camera, +0.042 on the tele, the same in both checks of 2026-12-26) and gives a soft photo, while
         * the lens search left autofocus on and got sharp ones.
         */
        fun keepFocusing(b: CaptureRequest.Builder) {
            b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
            b.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
        }

        /** The photo may be taken after [READY_FRAMES] of these in a row: low ISO arrived, in focus, lens at rest where the phone says so. */
        fun ready(r: CaptureResult, c: CameraCharacteristics?): Boolean = previewSettled(r, c) &&
            focused(r.get(CaptureResult.CONTROL_AF_STATE), r.get(CaptureResult.LENS_STATE))

        /** Pure. */
        fun focused(af: Int?, lens: Int?): Boolean = lens != CaptureResult.LENS_STATE_MOVING &&
            (af == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED || af == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED)

        /** The first "focused" can be left over from before the session: a third of a second of them. */
        const val READY_FRAMES = 10

        /** The first results still report the old ISO: no photo before the low one has arrived. */
        fun previewSettled(r: CaptureResult, c: CameraCharacteristics?): Boolean =
            settled(r.get(CaptureResult.SENSOR_SENSITIVITY), c?.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.lower)

        /** Pure. */
        fun settled(iso: Int?, lowest: Int?): Boolean = iso != null && iso <= previewIso(lowest)

        /** Pure: ISO 100 was seen working; higher only where the camera starts higher. */
        fun previewIso(lowest: Int?): Int = maxOf(100, lowest ?: 100)

        private const val PREVIEW_NS = 30_000_000L
        private const val FRAME_NS = 33_333_333L
    }
}
