// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Which hardware makes the viewfinder pixels (docs/audits/viewfinder-low-power-plan.md). */
enum class LowPowerVf(val label: String) {
    /** RawLens develops every RAW frame itself. */
    OFF("RAW"),
    /** The ISP makes the picture, a few RAW samples a second steer it to the RawLens look, one GPU pass. */
    FITTED("ISP + RAW look"),
    /** The ISP makes the picture with our tone curve; its buffer goes straight to the screen. */
    DIRECT("ISP direct");

    companion object {
        const val KEY = "low_power_vf"
        const val KEY_REST = "low_power_vf_rest"
        fun fromPreference(value: String?): LowPowerVf = entries.firstOrNull { it.name == value } ?: OFF
    }
}

/** The viewfinder that can show the ISP's preview stream with the RawLens look ([BguViewfinder]). */
internal interface IspVfHost {
    /** Camera thread. Preview target for the coming session; replaces an earlier one. */
    fun beginIspLook(width: Int, height: Int, c: android.hardware.camera2.CameraCharacteristics): android.view.Surface
    /** The ISP picture is shown by itself: only its tone curve, as (in, out) pairs, is made here, off the camera thread. */
    fun beginIspDirect(maxCurvePoints: Int, onCurve: (FloatArray) -> Unit)
    /** Back to the RAW viewfinder; the window is free when this returns. */
    fun endIsp()
    /** Sensor exposure and ISP gain of every frame, RAW or not. */
    fun ispExposure(timestampNs: Long, exposureNs: Long, iso: Int, boostPercent: Int)
}

/**
 * When the camera may rest: nothing needs every RAW frame, and neither the user nor the phone moved
 * for [HOLD_MS]. With an ISP picture on screen RAW drops to one frame in [REST_PERIOD]; when the RAW
 * frames are the picture the whole camera slows to [SLOW_FPS]. Camera thread only.
 */
internal class RawDutyCycle {
    var resting = false
        private set
    private var activeAtMs = 0L

    /** Touch, focus, shutter, new session: full rate from now on. True when the request must change. */
    fun wake(nowMs: Long): Boolean {
        activeAtMs = nowMs
        val changed = resting
        resting = false
        return changed
    }

    /** Once per result. [motion] in rad/s. True when the request must change. */
    fun tick(nowMs: Long, allowed: Boolean, motion: Float, maxMotion: Float = MOTION_RAD_S): Boolean {
        if (!allowed || motion > maxMotion) return wake(nowMs)
        if (resting || nowMs - activeAtMs < HOLD_MS) return false
        resting = true
        return true
    }

    val period: Int get() = if (resting) REST_PERIOD else 1

    companion object {
        /** One RAW frame in this many: 3 a second at 30 fps, enough for exposure, scopes and the fit. */
        const val REST_PERIOD = 10
        const val HOLD_MS = 5_000L
        /** Raising or panning the phone; hand tremor while framing stays below. */
        const val MOTION_RAD_S = 0.3f
        /** Stricter where the picture itself slows down: a gentle pan must stay smooth. */
        const val SLOW_MOTION_RAD_S = 0.1f
        const val SLOW_FPS = 15
        const val SLOW_FRAME_NS = 66_666_667L
        /** Automatic exposure above this could answer the slower pace with a longer shutter. */
        const val SLOW_AUTO_EXPOSURE_NS = 20_000_000L
    }
}
