// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.TextView

/**
 * Night mode UI glue: NIGHT is its own exposure mode ([CaptureExposureMode.NIGHT]),
 * entered from the PHOTO / VIDEO / NIGHT switcher (through the hidden NIGHT tile),
 * never from the A/P/S/Z/M wheel. While night is on the wheel shows NIGHT and works
 * as its exit (back to the wheel mode used before), like video's "return to photo". Also the moon
 * shutter and the HOLD STILL overlay timed from the controller's night capture plan.
 */
/** Legacy (night = flag on PROGRAM); migrated once to the NIGHT mode. */
private const val KEY_NIGHT_MODE = "night_mode"
/** Wheel mode (ordinal) to return to when night turns off; -1 = none. */
private const val KEY_NIGHT_PREV_MODE = "night_prev_mode"
/** Per-frame readout/ISP gap added to the countdown estimate. */
private const val NIGHT_FRAME_OVERHEAD_MS = 40L

/** Old builds stored night as a PROGRAM flag: carry it into the NIGHT mode. */
internal fun MainActivity.migrateLegacyNightFlag(mode: CaptureExposureMode): CaptureExposureMode {
    val prefs = lensPreferences()
    if (!prefs.getBoolean(KEY_NIGHT_MODE, false)) return mode
    prefs.edit().putBoolean(KEY_NIGHT_MODE, false).apply()
    return if (mode == CaptureExposureMode.PROGRAM) CaptureExposureMode.NIGHT else mode
}

internal fun MainActivity.initNightUi(shutter: View) {
    val chip = findViewById<TextView>(R.id.nightQuick) ?: return
    val overlay = findViewById<NightCaptureOverlay>(R.id.nightOverlay)
    overlay?.shakeSource = { controller.currentShakeRadPerSec() }
    chip.setOnClickListener {
        if (isVideoMode) return@setOnClickListener
        val prefs = lensPreferences()
        val enabled = captureExposureMode != CaptureExposureMode.NIGHT
        if (enabled) {
            prefs.edit().putInt(KEY_NIGHT_PREV_MODE, captureExposureMode.ordinal).apply()
            applyCaptureExposureMode(CaptureExposureMode.NIGHT)
        } else {
            exitNightMode()
        }
        chip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        // Little pop so the switch reads as a mode change, not a setting.
        shutter.animate().cancel()
        shutter.scaleX = 0.8f; shutter.scaleY = 0.8f
        shutter.animate().scaleX(1f).scaleY(1f).setDuration(220L).start()
        refreshNightUi()
    }
    refreshNightUi()
}

/** Leaves NIGHT for the wheel mode used before it (AUTO when unknown). */
internal fun MainActivity.exitNightMode() {
    if (captureExposureMode != CaptureExposureMode.NIGHT) return
    val prefs = lensPreferences()
    val prev = CaptureExposureMode.entries.getOrNull(prefs.getInt(KEY_NIGHT_PREV_MODE, -1))
        ?.takeIf { it != CaptureExposureMode.NIGHT } ?: CaptureExposureMode.AUTO
    prefs.edit().putInt(KEY_NIGHT_PREV_MODE, -1).apply()
    applyCaptureExposureMode(prev)
    // e.g. S unavailable on this lens: never stay stuck in night.
    if (captureExposureMode == CaptureExposureMode.NIGHT) applyCaptureExposureMode(CaptureExposureMode.AUTO)
    refreshNightUi()
}

/** Tile state, wheel visibility and shutter look; call after mode, video or lens changes. */
internal fun MainActivity.refreshNightUi() {
    val chip = findViewById<TextView>(R.id.nightQuick) ?: return
    val shutter = findViewById<View>(R.id.shutter) ?: return
    val night = !isVideoMode && captureExposureMode == CaptureExposureMode.NIGHT
    // The PHOTO / VIDEO / NIGHT switcher owns night; the tile only keeps its state.
    chip.visibility = View.GONE
    chip.text = if (night) "NIGHT\nON" else "NIGHT\nOFF"
    setQuickTileState(chip, night)
    chip.contentDescription = if (night) "Night mode on. Tap to turn off." else "Night mode off. Tap to turn on."
    if (!isVideoMode) {
        shutter.setBackgroundResource(if (night) R.drawable.shutter_core_night else R.drawable.shutter_core)
        shutter.contentDescription = if (night) "Capture night photo" else "Capture RAW photo"
    }
    if (!night) findViewById<NightCaptureOverlay>(R.id.nightOverlay)?.stop()
    refreshModeSwitcher()
}

/**
 * Starts the HOLD STILL countdown when the coming press is a night capture
 * (single frame or merge burst). Returns the planned duration, 0 when off.
 */
internal fun MainActivity.startNightCountdown(shutter: View, burstFrames: Int? = null): Long {
    if (isVideoMode || captureExposureMode != CaptureExposureMode.NIGHT) return 0L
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
