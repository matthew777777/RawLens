// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.view.HapticFeedbackConstants
import android.view.View

/**
 * PHOTO / VIDEO / NIGHT / PANORAMA switcher under the shutter (icons, gold = active). Night is
 * the NIGHT quick tile's state (PROGRAM + night re-split), so both stay in step.
 */
private fun MainActivity.nightOn(): Boolean =
    !isVideoMode && findViewById<View>(R.id.nightQuick)?.isSelected == true

internal fun MainActivity.bindModeSwitcher() {
    val night = findViewById<View>(R.id.nightQuick)
    fun busy() = videoRecording || videoRecorder != null || encodedVideoRecorder != null
    fun tap(v: View, action: () -> Unit) = v.setOnClickListener {
        if (busy()) { setStatus("STOP RECORDING FIRST"); return@setOnClickListener }
        it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        action()
        it.post { refreshModeSwitcher() }
    }
    tap(findViewById(R.id.modePhoto)) {
        exitPanoramaMode()
        if (isVideoMode) exitVideoMode()
        if (nightOn()) night?.performClick()
    }
    tap(findViewById(R.id.modeVideo)) { exitPanoramaMode(); if (!isVideoMode) enterVideoMode() }
    tap(findViewById(R.id.modePanorama)) {
        if (isVideoMode) exitVideoMode()
        findViewById<View>(R.id.modePanorama).post { enterPanoramaMode() }
    }
    tap(findViewById(R.id.modeNight)) {
        exitPanoramaMode()
        if (isVideoMode) exitVideoMode()
        // Video exit may finish async; the tile ignores taps while still in video.
        findViewById<View>(R.id.modeNight).post { if (!isVideoMode && !nightOn()) night?.performClick() }
    }
    refreshModeSwitcher()
}

internal fun MainActivity.refreshModeSwitcher() {
    val photo = findViewById<View>(R.id.modePhoto) ?: return
    val nightMode = nightOn()
    photo.isSelected = !isVideoMode && !nightMode && !panoramaMode
    findViewById<View>(R.id.modePanorama).isSelected = panoramaMode && !isVideoMode
    findViewById<View>(R.id.modeVideo).isSelected = isVideoMode
    findViewById<View>(R.id.modeNight).isSelected = nightMode
    val locked = videoRecording
    for (id in intArrayOf(R.id.modePhoto, R.id.modeVideo, R.id.modeNight, R.id.modePanorama)) {
        findViewById<View>(id).alpha = if (locked && !findViewById<View>(id).isSelected) 0.35f else 1f
    }
}
