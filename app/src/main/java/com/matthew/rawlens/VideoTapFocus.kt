// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.Rect
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.MeteringRectangle
import android.os.Build
import android.os.Handler

/**
 * Tap-to-focus while a video take is rolling (the recorders own the session then, the photo
 * controller is stopped). Shared by [EncodedVideoRecorder] and [RawVideoRecorder].
 *
 * A tap keeps continuous AF running and moves its region (one CANCEL restarts the passive
 * scan there); AUTO-only lenses get CANCEL + START. AUTO-only lenses also get one START when
 * the take starts or AUTO comes back after manual focus: AUTO without a trigger never moves
 * the lens, so those lenses recorded out of focus. Triggers ride one-shot captures only;
 * a trigger in the repeating request would fire again on every frame.
 */
internal class VideoTapFocus(private val tag: String) {
    /** Tap point in normalized RAW-frame coordinates; null = full-frame AF/AE. */
    @Volatile var point: Pair<Float, Float>? = null
        private set
    private var lastMode: Int? = null

    /**
     * [viewX]/[viewY]: tap in the preview box, 0..1. [gate]: the part of the RAW frame the
     * preview shows, normalized (left, top, right, bottom); null = the whole frame.
     */
    fun setTap(viewX: Float, viewY: Float, chars: CameraCharacteristics, gate: FloatArray? = null) {
        val (su, sv) = RawPreviewGeometry.sensorPoint(viewX.coerceIn(0f, 1f), viewY.coerceIn(0f, 1f),
            chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0,
            chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT)
        point = if (gate == null) su to sv
        else (gate[0] + su * (gate[2] - gate[0])) to (gate[1] + sv * (gate[3] - gate[1]))
    }

    fun clear() { point = null }

    fun reset() {
        point = null
        lastMode = null
    }

    /** AF/AE regions at the tap, for the logical device and (where it takes them) the bound sensor. */
    fun applyRegions(builder: CaptureRequest.Builder, route: VideoCameraRoute, opened: CameraCharacteristics?) {
        val (u, v) = point ?: return
        val distortionOff = builder.get(CaptureRequest.DISTORTION_CORRECTION_MODE) ==
            CameraMetadata.DISTORTION_CORRECTION_MODE_OFF
        val logical = opened ?: route.characteristics
        region(logical, u, v, distortionOff)?.let { r ->
            if (maxAf(logical) > 0) builder.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(r))
            if (maxAe(logical) > 0) builder.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(r))
        }
        val physicalId = route.physicalCameraId ?: return
        if (Build.VERSION.SDK_INT < 28 || opened == null) return
        val keys = opened.availablePhysicalCameraRequestKeys ?: return
        val physical = route.characteristics
        val r = region(physical, u, v, distortionOff) ?: return
        runCatching {
            if (CaptureRequest.CONTROL_AF_REGIONS in keys && maxAf(physical) > 0)
                builder.setPhysicalCameraKey(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(r), physicalId)
            if (CaptureRequest.CONTROL_AE_REGIONS in keys && maxAe(physical) > 0)
                builder.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(r), physicalId)
        }.onFailure { Log.w(tag, "Video tap physical regions refused: ${it.message}") }
    }

    /**
     * Triggers to send after a repeating request with AF mode [mode] went out. [tapped]: a new
     * tap region. Updates the remembered mode, so call once per repeating update.
     */
    fun triggersFor(mode: Int?, tapped: Boolean): List<Int> {
        val previous = lastMode
        lastMode = mode
        return triggers(mode, previous, tapped)
    }

    /** Sends [triggers] in order, each on a fresh request from [oneShot] (same settings as the repeating one). */
    fun send(
        session: CameraCaptureSession,
        triggers: List<Int>,
        route: VideoCameraRoute,
        opened: CameraCharacteristics?,
        callback: CameraCaptureSession.CaptureCallback?,
        handler: Handler,
        oneShot: () -> CaptureRequest.Builder,
    ) {
        for (trigger in triggers) {
            val builder = oneShot()
            builder.set(CaptureRequest.CONTROL_AF_TRIGGER, trigger)
            val physicalId = route.physicalCameraId
            if (physicalId != null && Build.VERSION.SDK_INT >= 28 &&
                opened?.availablePhysicalCameraRequestKeys?.contains(CaptureRequest.CONTROL_AF_TRIGGER) == true) {
                runCatching { builder.setPhysicalCameraKey(CaptureRequest.CONTROL_AF_TRIGGER, trigger, physicalId) }
            }
            session.capture(builder.build(), callback, handler)
        }
        if (triggers.isNotEmpty()) Log.i(tag, "Video AF triggers=${triggers.joinToString { triggerName(it) }} point=$point")
    }

    companion object {
        private fun maxAf(c: CameraCharacteristics) = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        private fun maxAe(c: CameraCharacteristics) = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0

        private fun triggerName(t: Int) = when (t) {
            CameraMetadata.CONTROL_AF_TRIGGER_START -> "START"
            CameraMetadata.CONTROL_AF_TRIGGER_CANCEL -> "CANCEL"
            else -> "IDLE"
        }

        private fun isAuto(mode: Int?) =
            mode == CameraMetadata.CONTROL_AF_MODE_AUTO || mode == CameraMetadata.CONTROL_AF_MODE_MACRO

        private fun isContinuous(mode: Int?) = mode == CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO ||
            mode == CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE

        /** Pure trigger plan; see [triggersFor]. */
        internal fun triggers(mode: Int?, previous: Int?, tapped: Boolean): List<Int> = when {
            tapped && isContinuous(mode) -> listOf(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL)
            tapped && isAuto(mode) -> listOf(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL, CameraMetadata.CONTROL_AF_TRIGGER_START)
            !tapped && isAuto(mode) && previous != mode -> listOf(CameraMetadata.CONTROL_AF_TRIGGER_START)
            else -> emptyList()
        }

        /**
         * Metering box for RAW-frame point ([u], [v]) in [c]'s region coordinates. RAW covers the
         * pre-correction array; with distortion correction on, regions live in the active array.
         */
        internal fun regionBox(u: Float, v: Float, active: SensorActiveArray, pre: SensorActiveArray?,
                               distortionOff: Boolean, supportsDistortion: Boolean): FaceRegion {
            val raw = pre ?: active
            val x = raw.left + u * raw.width
            val y = raw.top + v * raw.height
            val space = if (supportsDistortion && distortionOff && pre != null) pre else active
            return MeteringGeometry.box((x - space.left) / space.width, (y - space.top) / space.height,
                SensorActiveArray(0, 0, space.width, space.height))
        }

        private fun region(c: CameraCharacteristics, u: Float, v: Float, distortionOff: Boolean): MeteringRectangle? {
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return null
            val pre = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
            val supports = c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)?.isNotEmpty() == true
            val b = regionBox(u, v, SensorActiveArray(active.left, active.top, active.right, active.bottom),
                pre?.let { SensorActiveArray(it.left, it.top, it.right, it.bottom) }, distortionOff, supports)
            if (b.right - b.left < 2 || b.bottom - b.top < 2) return null
            return MeteringRectangle(Rect(b.left, b.top, b.right, b.bottom), MeteringRectangle.METERING_WEIGHT_MAX)
        }
    }
}
