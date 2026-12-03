// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.TextView

/**
 * Night mode UI glue: the NIGHT quick-panel tile (PROGRAM only), the moon shutter, and the
 * HOLD STILL overlay timed from the controller's night capture plan.
 */
private const val KEY_NIGHT_MODE = "night_mode"
/** Per-frame readout/ISP gap added to the countdown estimate. */
private const val NIGHT_FRAME_OVERHEAD_MS = 40L

internal fun MainActivity.initNightUi(shutter: View) {
    val chip = findViewById<TextView>(R.id.nightQuick) ?: return
    val overlay = findViewById<NightCaptureOverlay>(R.id.nightOverlay)
    overlay?.shakeSource = { controller.currentShakeRadPerSec() }
    controller.setNightMode(lensPreferences().getBoolean(KEY_NIGHT_MODE, false))
    chip.setOnClickListener {
        val enabled = !lensPreferences().getBoolean(KEY_NIGHT_MODE, false)
        lensPreferences().edit().putBoolean(KEY_NIGHT_MODE, enabled).apply()
        controller.setNightMode(enabled)
        chip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        // Little pop so the switch reads as a mode change, not a setting.
        shutter.animate().cancel()
        shutter.scaleX = 0.8f; shutter.scaleY = 0.8f
        shutter.animate().scaleX(1f).scaleY(1f).setDuration(220L).start()
        setStatus(if (enabled) "NIGHT • HOLD STILL WHILE CAPTURING" else "PROGRAM")
        refreshNightUi()
    }
    refreshNightUi()
}

/** Tile visibility/state and shutter look; call after mode, video or lens changes. */
internal fun MainActivity.refreshNightUi() {
    val chip = findViewById<TextView>(R.id.nightQuick) ?: return
    val shutter = findViewById<View>(R.id.shutter) ?: return
    val available = !isVideoMode && captureExposureMode == CaptureExposureMode.PROGRAM
    val enabled = lensPreferences().getBoolean(KEY_NIGHT_MODE, false)
    val night = available && enabled
    chip.visibility = if (available) View.VISIBLE else View.GONE
    chip.text = if (night) "NIGHT\nON" else "NIGHT\nOFF"
    setQuickTileState(chip, night)
    chip.contentDescription = if (night) "Night mode on. Tap to turn off." else "Night mode off. Tap to turn on."
    if (!isVideoMode) {
        shutter.setBackgroundResource(if (night) R.drawable.shutter_core_night else R.drawable.shutter_core)
        shutter.contentDescription = if (night) "Capture night photo" else "Capture RAW photo"
    }
    if (!night) findViewById<NightCaptureOverlay>(R.id.nightOverlay)?.stop()
}

/**
 * Starts the HOLD STILL countdown when the coming press is a night capture
 * (single frame or merge burst). Returns the planned duration, 0 when off.
 */
internal fun MainActivity.startNightCountdown(shutter: View, burstFrames: Int? = null): Long {
    if (isVideoMode || captureExposureMode != CaptureExposureMode.PROGRAM) return 0L
    val (planned, shutterNanos) = controller.nightCapturePlan() ?: return 0L
    val frames = burstFrames ?: planned
    val totalMs = frames * (shutterNanos / 1_000_000L + NIGHT_FRAME_OVERHEAD_MS)
    // Very short night shots need no hold prompt.
    if (totalMs < 500L) return 0L
    findViewById<NightCaptureOverlay>(R.id.nightOverlay)?.start(totalMs, shutter)
    setStatus("NIGHT ×$frames • ${formatNightShutter(shutterNanos)}" +
        if (controller.nightTripodDetected()) " • TRIPOD" else "")
    return totalMs
}

private fun formatNightShutter(nanos: Long): String =
    if (nanos >= 1_000_000_000L) String.format(java.util.Locale.US, "%.1fs", nanos / 1e9)
    else "1/${Math.round(1e9 / nanos)}s"
