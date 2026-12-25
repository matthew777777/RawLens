// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.TextView

internal fun MainActivity.redmiRootMode(): LapisRootProfile.Mode =
    if (controllerIfReady?.activeCameraId() == "0" && (!isVideoMode || LapisRootProfile.mode(this) in setOf(LapisRootProfile.Mode.DCG14,LapisRootProfile.Mode.CROP_2X_DSG,LapisRootProfile.Mode.VIDEO60,
        LapisRootProfile.Mode.VIDEO120,LapisRootProfile.Mode.CROP_4X_DSG,LapisRootProfile.Mode.DCG169))) LapisRootProfile.mode(this)
    else LapisRootProfile.Mode.NORMAL

/**
 * LK-R zoom chip (viewfinder bottom-right corner, opposite the scope;
 * independent of the lens count) and matching preview zoom. The chip shows only
 * while LK-R is the active sharp merge in photo mode; tapping cycles
 * 1x -> 1.5x -> 2x -> 1x. The RAW viewfinder samples only the shown part of each
 * frame, with more detail; the others are scaled around their centre. The capture
 * does not change (every frame is still full sensor), and what you frame is the
 * crop the merge solves at x2.
 *
 * Between the shutter and the exposure mode dial, the round resolution button toggles, independently of zoom,
 * the sensor-size output and the kept x2 solve, labelled in MP like the lens switcher.
 */
internal fun MainActivity.wireLkrZoomChip() {
    findViewById<TextView>(R.id.lkrZoomChip).setOnClickListener { chip ->
        val next = mfsrSettings.lkrZoom.nextZoom()
        if (applyMfsrSettings(mfsrSettings.copy(lkrZoom = next))) {
            chip.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            setStatus("LK-R v2 ZOOM ${next.label}")
            updateLkrZoomChip()
        }
    }
    findViewById<TextView>(R.id.lkrResChip).setOnClickListener { button ->
        // Same round button for both sharp-merge engines: LK-R keeps its x2
        // solve, MFSR v2 merges at 2x.
        // One flag for both engines (Settings -> Merge -> 2× super-resolution shows the same).
        val next = !mfsrSettings.superResolution2x
        if (mfsrSettings.isOn(MfsrEngine.MFSR)) {
            if (applyMfsrSettings(mfsrSettings.withSuperResolution2x(next))) {
                button.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                setStatus("${MfsrSettings.SHORT_NAME} ${lkrMegapixelLabel(next, LkrZoom.X1)}")
                updateLkrZoomChip()
            }
            return@setOnClickListener
        }
        if (applyMfsrSettings(mfsrSettings.withSuperResolution2x(next))) {
            button.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            setStatus("LK-R v2 ${lkrMegapixelLabel(next, mfsrSettings.lkrZoom)}")
            updateLkrZoomChip()
        }
    }
}

/**
 * Output size in MP from the live RAW size: sensor MP, or the x2 solve of the
 * framed crop (1x: 4x pixels, 1.5x: ~2.25x, 2x: sensor size). Falls back to "1×" / "2×".
 */
internal fun MainActivity.lkrMegapixelLabel(fullRes: Boolean, zoom: LkrZoom): String {
    val base = captureRawPixels
    if (base <= 0) return if (fullRes) "2×" else "1×"
    val mp = (if (fullRes) base * 4 / (zoom.factor * zoom.factor) else base.toFloat()) / 1e6
    val rounded = Math.round(mp * 10) / 10.0
    return if (rounded >= 20 || rounded % 1.0 == 0.0) "${Math.round(mp)} MP"
    else String.format(java.util.Locale.US, "%.1f MP", rounded)
}

internal fun MainActivity.updateLkrZoomChip() {
    val chip = findViewById<TextView>(R.id.lkrZoomChip) ?: return
    val res = findViewById<TextView>(R.id.lkrResChip)
    val shown = !isVideoMode && mfsrSettings.isOn(MfsrEngine.LKR)
    val kbShown = !isVideoMode && mfsrSettings.isOn(MfsrEngine.MFSR)
    chip.visibility = if (shown) View.VISIBLE else View.GONE
    // Already full-resolution RAW (50 MP Quad Res, PhotonCamera, Full resolution): 2× would be ~200 MP,
    // which cannot run, so the button is hidden and the merge stays at 1×.
    val showResolution = (shown || kbShown) && MfsrSettings.superResolutionAllowed(captureRawPixels)
    res?.visibility = if (showResolution) View.VISIBLE else View.GONE
    modeButton.compact = showResolution
    fitBottomChromeWidth()
    // The chip sits centred between shutter and dial (equal gaps both sides).
    val gap = if (showResolution) View.VISIBLE else View.GONE
    findViewById<View>(R.id.lkrResGapStart)?.visibility = gap
    findViewById<View>(R.id.lkrResGapEnd)?.visibility = gap
    refreshNightUi()
    (chip as? RotatingContent)?.contentRotation = controlRotationDegrees
    (res as? RotatingContent)?.contentRotation = controlRotationDegrees
    val zoom = if (shown) mfsrSettings.lkrZoom else LkrZoom.X1
    chip.text = "SR ${zoom.label}"
    chip.contentDescription = "LK-R v2 zoom ${zoom.label}. Tap to cycle 1×, 1.5×, 2×."
    val zoomed = zoom != LkrZoom.X1
    chip.setBackgroundResource(if (zoomed) R.drawable.control_chip_active else R.drawable.control_chip)
    chip.setTextColor(getColor(if (zoomed) R.color.accent_dark else R.color.text_primary))
    if (res != null) {
        val fullRes = if (kbShown) mfsrSettings.mfsrFullRes else shown && mfsrSettings.lkrFullRes
        val label = lkrMegapixelLabel(fullRes, if (kbShown) LkrZoom.X1 else zoom)
        res.text = label.replace(" MP", "\nMP")
        res.contentDescription = "${if (kbShown) MfsrSettings.SHORT_NAME else "LK-R v2"} output resolution $label. Tap to switch sensor / 2× super-resolution."
        res.setBackgroundResource(if (fullRes) R.drawable.control_chip_round_active else R.drawable.control_chip_round)
        res.setTextColor(getColor(if (fullRes) R.color.accent_dark else R.color.text_primary))
    }
    if (shown || kbShown) seatScopeSlot()
    // Crop mode (per lens) scales the view on top of the LK-R zoom, as the saved photo is cropped on top of it.
    val crop = if (isVideoMode) 1f else controllerIfReady?.outputCropFactor() ?: 1f
    // Frame lines keep the whole view (the crop is drawn over it); Fill zooms the view to the photo.
    // A crop from 200 MP is a lens of its own (48 / 96 mm), so its view is zoomed in either style.
    val lensZoom = if (isVideoMode) 1f else controllerIfReady?.previewOnlyZoom() ?: 1f
    applyLkrPreviewZoom(lensZoom * zoom.factor * if (OutputCrop.frameLines(this)) 1f else crop)
    updateCropChip(crop)
}

/** The RAW viewfinder zooms into the sensor data; the other surfaces are centre-scaled (the parent frame clips to the screen). */
private fun MainActivity.applyLkrPreviewZoom(factor: Float) {
    findViewById<RawViewfinder>(R.id.rawViewfinder)?.let {
        it.zoom = factor
        it.steady = !isVideoMode && !panoramaMode && lensPreferences().getBoolean(SteadyView.PREF, false)
    }
    controllerIfReady?.digitalZoom = factor
    for (id in intArrayOf(R.id.viewfinder, R.id.bguViewfinder)) {
        findViewById<View>(id)?.let { v ->
            if (v.scaleX != factor || v.scaleY != factor) {
                v.scaleX = factor
                v.scaleY = factor
            }
        }
    }
    findViewById<View>(R.id.viewfinder)?.let(::syncOverlaysToBox)
}
