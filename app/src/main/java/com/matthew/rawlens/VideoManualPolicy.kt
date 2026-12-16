// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Shared video manual-exposure policy for RAW (.craw) and Encoded Video takes.
 *
 * Photo modes drive ISO/shutter/WB/focus/EV through [RawCameraController]'s
 * live preview; video mode reuses the same tiles. This helper keeps the
 * recorder-side decisions pure and unit-tested: clamping, lock resolution,
 * and WB-gain mapping. Recorders own the Camera2 request; MainActivity owns
 * the prefs keys.
 */
data class VideoManualSnapshot(
    val iso: Int? = null,
    val shutterNanos: Long? = null,
    val wbKelvin: Int? = null,
    val wbPreset: Int = 1,
    val focusDiopters: Float? = null,
    /** Null = auto (AE compensation only applies with AE ON). */
    val evIndex: Int? = null,
    /** Continuous torch (video light); ignored on lenses without a flash unit. */
    val torch: Boolean = false,
)

/** Lock-on-record switches (all default off: continuous AE/AWB/AF). */
data class VideoRecordLocks(
    val lockExposure: Boolean = false,
    val lockWb: Boolean = false,
    val lockFocus: Boolean = false,
) {
    companion object {
        const val KEY_LOCK_EXPOSURE = "video_lock_exposure_on_record"
        const val KEY_LOCK_WB = "video_lock_wb_on_record"
        const val KEY_LOCK_FOCUS = "video_lock_focus_on_record"

        fun defaults() = VideoRecordLocks()

        /** Pure loader so JVM tests cover the default-off contract. */
        fun load(getBoolean: (String) -> Boolean) = VideoRecordLocks(
            lockExposure = getBoolean(KEY_LOCK_EXPOSURE),
            lockWb = getBoolean(KEY_LOCK_WB),
            lockFocus = getBoolean(KEY_LOCK_FOCUS),
        )
    }

    fun save(putBoolean: (String, Boolean) -> Unit) {
        putBoolean(KEY_LOCK_EXPOSURE, lockExposure)
        putBoolean(KEY_LOCK_WB, lockWb)
        putBoolean(KEY_LOCK_FOCUS, lockFocus)
    }
}

object VideoManualPolicy {
    const val MIN_WB_KELVIN = 2000
    const val MAX_WB_KELVIN = 10000

    /** A slower configured stream wins over the requested rate; never truncate exposure. */
    fun frameDuration(fps: Int, exposureNanos: Long, streamMinNanos: Long,
                      sensorMaxNanos: Long?): Long {
        require(fps > 0)
        val duration = maxOf(1_000_000_000L / fps, exposureNanos, streamMinNanos)
        require(sensorMaxNanos == null || sensorMaxNanos <= 0 || duration <= sensorMaxNanos) {
            "Video frame duration $duration exceeds sensor maximum $sensorMaxNanos"
        }
        return duration
    }

    /** True when the take must drive the sensor manually (AE OFF). */
    fun wantsManualExposure(snapshot: VideoManualSnapshot): Boolean =
        snapshot.iso != null || snapshot.shutterNanos != null

    /**
     * Resolve the ISO to drive: explicit manual wins, else a locked take
     * freezes the metered preview value, else null (continuous AE).
     */
    fun resolveIso(
        manualIso: Int?,
        meteredIso: Int,
        lockExposure: Boolean,
    ): Int? = when {
        manualIso != null -> manualIso
        lockExposure -> meteredIso
        else -> null
    }

    /** Same as [resolveIso] for exposure time. */
    fun resolveShutter(
        manualShutterNanos: Long?,
        meteredShutterNanos: Long,
        lockExposure: Boolean,
    ): Long? = when {
        manualShutterNanos != null -> manualShutterNanos
        lockExposure -> meteredShutterNanos
        else -> null
    }

    /** AWB lock only matters when WB is auto; manual Kelvin drives OFF. */
    fun resolveAwbLock(manualWbKelvin: Int?, lockWb: Boolean): Boolean =
        manualWbKelvin == null && lockWb

    /** Focus lock only matters when focus is auto; manual diopters drive OFF. */
    fun resolveFocusLock(manualFocusDiopters: Float?, lockFocus: Boolean): Boolean =
        manualFocusDiopters == null && lockFocus

    fun clampIso(iso: Int, min: Int, max: Int): Int {
        if (min >= max) return iso.coerceAtLeast(1)
        return iso.coerceIn(min, max)
    }

    /**
     * Sensor blanking margin under the frame period. A shutter as long as
     * the frame makes the sensor stretch the frame by its blanking: 1/60 s
     * at 60 fps ran 16.78 ms frames (59.6 fps, one frame lost every 2.5 s;
     * utalpt/rawr e190542b). 300 us is -0.03 EV at 60 fps.
     */
    const val FRAME_BLANKING_MARGIN_NS = 300_000L

    /**
     * Clamp shutter to the sensor range and the frame budget (1/fps minus
     * [FRAME_BLANKING_MARGIN_NS]). Video exposure can never exceed one
     * frame; longer photo shutters clamp to the frame budget instead of
     * failing the request.
     */
    fun clampShutter(shutterNanos: Long, min: Long, max: Long, fps: Int): Long {
        val frameBudget = if (fps > 0) 1_000_000_000L / fps - FRAME_BLANKING_MARGIN_NS else max
        val cappedMax = minOf(max, frameBudget).coerceAtLeast(min)
        return shutterNanos.coerceIn(min, cappedMax)
    }

}
