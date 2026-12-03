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
/** Exposure mode (ordinal) active before the NIGHT tile forced PROGRAM; -1 = none. */
private const val KEY_NIGHT_PREV_MODE = "night_prev_mode"
/** Per-frame readout/ISP gap added to the countdown estimate. */
private const val NIGHT_FRAME_OVERHEAD_MS = 40L

internal fun MainActivity.initNightUi(shutter: View) {
    val chip = findViewById<TextView>(R.id.nightQuick) ?: return
    val overlay = findViewById<NightCaptureOverlay>(R.id.nightOverlay)
    overlay?.shakeSource = { controller.currentShakeRadPerSec() }
    controller.setNightMode(lensPreferences().getBoolean(KEY_NIGHT_MODE, false))
    chip.setOnClickListener {
        if (isVideoMode) return@setOnClickListener
        val prefs = lensPreferences()
        val enabled = !(prefs.getBoolean(KEY_NIGHT_MODE, false) &&
            captureExposureMode == CaptureExposureMode.PROGRAM)
        if (enabled) {
            // Night lives on PROGRAM: remember where the user came from, then switch.
            val prev = captureExposureMode
            prefs.edit()
                .putInt(KEY_NIGHT_PREV_MODE,
                    if (prev == CaptureExposureMode.PROGRAM) -1 else prev.ordinal)
                .putBoolean(KEY_NIGHT_MODE, true)
                .apply()
            if (prev != CaptureExposureMode.PROGRAM) applyCaptureExposureMode(CaptureExposureMode.PROGRAM)
            controller.setNightMode(true)
        } else {
            val prevOrdinal = prefs.getInt(KEY_NIGHT_PREV_MODE, -1)
            prefs.edit().putBoolean(KEY_NIGHT_MODE, false).putInt(KEY_NIGHT_PREV_MODE, -1).apply()
            controller.setNightMode(false)
            CaptureExposureMode.entries.getOrNull(prevOrdinal)
                ?.takeIf { it != CaptureExposureMode.PROGRAM }
                ?.let { applyCaptureExposureMode(it) }
        }
        chip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        // Little pop so the switch reads as a mode change, not a setting.
        shutter.animate().cancel()
        shutter.scaleX = 0.8f; shutter.scaleY = 0.8f
        shutter.animate().scaleX(1f).scaleY(1f).setDuration(220L).start()
        if (enabled) setStatus("NIGHT • HOLD STILL WHILE CAPTURING")
        else if (captureExposureMode == CaptureExposureMode.PROGRAM) setStatus("PROGRAM")
        refreshNightUi()
    }
    refreshNightUi()
}

/** Tile visibility/state and shutter look; call after mode, video or lens changes. */
internal fun MainActivity.refreshNightUi() {
    val chip = findViewById<TextView>(R.id.nightQuick) ?: return
    val shutter = findViewById<View>(R.id.shutter) ?: return
    // The tile shows in every photo mode; turning it on switches to PROGRAM.
    val available = !isVideoMode
    val inProgram = captureExposureMode == CaptureExposureMode.PROGRAM
    val enabled = lensPreferences().getBoolean(KEY_NIGHT_MODE, false)
    val night = available && inProgram && enabled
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
 * Called when the user picks an exposure mode by hand: leaving PROGRAM turns night off and
 * forgets the mode to return to (the user's own choice wins).
 */
internal fun MainActivity.onExposureModeChosenForNight(mode: CaptureExposureMode) {
    if (mode == CaptureExposureMode.PROGRAM) return
    val prefs = lensPreferences()
    if (!prefs.getBoolean(KEY_NIGHT_MODE, false)) return
    prefs.edit().putBoolean(KEY_NIGHT_MODE, false).putInt(KEY_NIGHT_PREV_MODE, -1).apply()
    controller.setNightMode(false)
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
