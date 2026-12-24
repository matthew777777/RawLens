// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.media.Image

/**
 * Viewfinder engine seam: everything the camera controller, recorders, and
 * activity need from a RAW viewfinder, implemented by the legacy
 * [RawViewfinder] and the from-scratch BGU [BguViewfinder]. Engine selection
 * ([VfEngineMode]) lives in the controller; engines only render.
 *
 * Threading mirrors the legacy contract: [offer] runs inline on the camera
 * handler (no [Image] retention — all plane access ends before return);
 * setters are safe from any thread; [snapshot] is safe from any thread.
 */
interface VfEngine {
    /** Called inline on the camera handler. All plane access ends before return. */
    fun offer(image: Image, c: CameraCharacteristics, result: CaptureResult?)

    /** Sensor-level calibration shared with saved DNGs; null tags preserve HAL levels. */
    fun setSensorLevels(overrides: DngMetadataOverrides)

    /** Profile lens calibration of the shown lens ([ProfileLensDistortion]); null = none. Any thread. */
    fun setLensDistortion(cal: ProfileLensDistortion.Rational?) {}

    /** Drop all session state (queued frames, caches, stickiness). Any thread. */
    fun invalidateSession()

    /** Fired when the engine starves (no presentable frames). */
    var onStarvation: (() -> Unit)?

    /** Encoded Video record throttle. Any thread. */
    fun setRecordMode(active: Boolean)

    /**
     * RAW Video take in progress: keep this engine's render threads on the
     * fast cores (their work must hold the take's frame rate alongside the
     * encoders). Unlike [setRecordMode] this does not throttle resolution
     * or rate. Default no-op for engines whose threads already run boosted.
     * Any thread.
     */
    fun setRecordingPriorityBoost(active: Boolean) {}

    /** Sensor cadence hint for the starvation watchdog. Any thread. */
    fun expectFrameInterval(nanos: Long)

    /** Guide long edge (see [VfResolution]). Applies to the next frame. Any thread. */
    fun setTargetLongEdge(longEdge: Int)

    /**
     * Legacy-tier override. The BGU engine accepts but ignores this (single
     * render path); the controller maps the global mode before calling.
     * Any thread.
     */
    fun setEngineMode(mode: VfEngineMode)

    /** Live-link AgX sliders. Only volatile writes; applies to the next frame. Any thread. */
    fun setAgx(settings: JpegOutputSettings)

    /**
     * Manual white balance: camera-space neutral and RGGB gains to use instead of the HAL's
     * reported white. Null restores the HAL's values. Volatile write; next frame. Any thread.
     */
    fun setWbOverride(neutral: DoubleArray?, gains: FloatArray?) {}

    /**
     * Adaptive preview-EV strength (same rule as saves) and the user's
     * compensation added on top of the meter (same as saves). Any thread.
     */
    fun setPreviewExposureStrength(strength: Float, biasEv: Double = 0.0, maxLiftEv: Double = SceneExposureModel.EV_MAX)

    /**
     * Tap-to-meter point in view-normalized coordinates (null = frame
     * center). Mirrors the installed AE region; the meter vote follows it.
     * Only volatile writes; applies to the next estimate. Any thread.
     */
    fun setMeteringFocus(x: Float?, y: Float?)

    /** Switch the tonemap without touching the stream. Any thread. */
    fun setRenderJpeg(jpeg: Boolean)

    /** Intentional monitor sleep must not trigger starvation recovery. */
    fun setMonitoringSuspended(active: Boolean) {}


    /** System battery-saver throttle. Any thread. */
    fun setPowerSave(active: Boolean)

    /** Local tone mapping of the JPEG picture being shown, for the scopes; null = none. Any thread. */
    fun ltmLive(): LtmLive? = null

    /** Latest stats for the debug overlay. Any thread. */
    fun snapshot(): RawVfStats

    /** Tear down workers and GL state. Must survive repeated calls. */
    fun dispose()
}

/** The camera's usual pace, for [hintCameraFrameRate]. */
internal const val VF_CAMERA_FPS = 30f

/** Lets a 90/120 Hz panel slow down: this surface gets 30 pictures a second. */
internal fun android.view.Surface.hintCameraFrameRate() {
    if (android.os.Build.VERSION.SDK_INT >= 30) runCatching {
        setFrameRate(VF_CAMERA_FPS, android.view.Surface.FRAME_RATE_COMPATIBILITY_DEFAULT)
    }
}
