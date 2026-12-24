// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.roundToInt

/**
 * Crop mode controls, kept off the picture:
 *  - the lens row: tapping the lens already in use steps its crop (24 -> 28 -> 35 ... -> 24), and its disc shows
 *    the crop ("35mm", or "1.5x" for x-style labels; [applyLensCropLabel]); long-press opens a strip of presets
 *    (native + [OutputCrop.choices]) with the Fill / Lines viewfinder style, just above the bottom panel;
 *  - pinch on the viewfinder: any whole mm from the native lens to [OutputCrop.maxMm] (4x the lens), with a tick and a short
 *    snap at each preset.
 * Saved per lens, like the CROP quick tile (which stays; its long-press opens the strip too).
 * The strip is built in code (no layout XML) and found again by tag.
 */
private const val STRIP_TAG = "cropModeStrip"
/** Lens the open strip was built for: another lens closes it (its choices differ). */
private var stripLensKey: String? = null
/** Pinch state: the focal length followed continuously (mm), null when no pinch runs. */
private var pinchMm: Float? = null

private fun MainActivity.cropRoot(): FrameLayout? = findViewById<View>(R.id.topBar)?.parent as? FrameLayout

private fun MainActivity.chipView(text: String, active: Boolean, minWidthDp: Int = 52): RotatingTextView =
    RotatingTextView(this).apply {
        this.text = text
        gravity = Gravity.CENTER
        minWidth = dp(minWidthDp)
        setPadding(dp(10), 0, dp(10), 0)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        styleChip(this, active)
    }

private fun MainActivity.styleChip(chip: TextView, active: Boolean) {
    chip.setBackgroundResource(if (active) R.drawable.control_chip_active else R.drawable.control_chip)
    chip.setTextColor(getColor(if (active) R.color.accent_dark else R.color.text_primary))
}

/** Applies a crop choice from any control (strip, chip long-press). */
internal fun MainActivity.selectOutputCrop(mm: Int) {
    val c = controllerIfReady ?: return
    c.setOutputCropMm(mm)
    setStatus(if (mm > 0) "CROP ${mm}mm" else "CROP OFF • ${c.outputCropNativeMm() ?: ""}mm")
    updateQuickControls()
}

/** The preset strip, from the CROP quick tile's long-press. */
internal fun MainActivity.openCropPicker() {
    if (controllerIfReady?.outputCropNativeMm() == null) { setStatus("CROP • NOT ON THIS LENS"); return }
    showCropStrip()
}

private fun MainActivity.closeCropStrip(): Boolean {
    val root = cropRoot() ?: return false
    val open = root.findViewWithTag<View>(STRIP_TAG) ?: return false
    root.removeView(open)
    return true
}

private fun MainActivity.showCropStrip() {
    val root = cropRoot() ?: return
    val c = controllerIfReady ?: return
    val native = c.outputCropNativeMm() ?: return
    closeCropStrip()
    val current = c.outputCropMm()
    stripLensKey = c.activeSettingsKey()
    val strip = LinearLayout(this).apply {
        tag = STRIP_TAG
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER
    }
    fun add(view: View) = strip.addView(view, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, dp(36))
        .apply { marginStart = dp(3); marginEnd = dp(3) })
    for (mm in listOf(0) + c.outputCropChoices()) {
        add(chipView(if (mm == 0) "$native" else "$mm", mm == current, minWidthDp = 42).apply {
            contentDescription = if (mm == 0) "No crop, native $native millimetre" else "Crop to $mm millimetre"
            setOnClickListener {
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                closeCropStrip()
                selectOutputCrop(mm)
            }
        })
    }
    val lines = OutputCrop.frameLines(this)
    add(chipView(if (lines) "LINES" else "FILL", false, minWidthDp = 48).apply {
        contentDescription = "Viewfinder: ${if (lines) "frame lines" else "fill"}. Tap to switch."
        setOnClickListener {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            val next = !OutputCrop.frameLines(this@showCropStrip)
            OutputCrop.setFrameLines(this@showCropStrip, next)
            setStatus(if (next) "CROP VIEW • FRAME LINES" else "CROP VIEW • FILL")
            updateQuickControls()
            showCropStrip()
        }
    })
    root.addView(strip, FrameLayout.LayoutParams(FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
        Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL))
    updateCropChip()
}

/** Pinch on the viewfinder (photo mode, lenses with crop mode). */
internal fun MainActivity.wireCropPinch(overlay: FocusMeteringOverlay) {
    overlay.onPinchBegin = {
        val c = controllerIfReady
        val native = if (isVideoMode) null else c?.outputCropNativeMm()
        pinchMm = native?.let { (c?.outputCropMm()?.takeIf { it > 0 } ?: it).toFloat() }
        if (pinchMm != null) closeCropStrip()
    }
    overlay.onPinch = onPinch@{ scale ->
        val c = controllerIfReady ?: return@onPinch
        val native = c.outputCropNativeMm() ?: return@onPinch
        val mm = ((pinchMm ?: return@onPinch) * scale).coerceIn(native.toFloat(), OutputCrop.maxMm(native.toFloat()).toFloat())
        pinchMm = mm
        val presets = c.outputCropChoices()
        // A short snap at each preset, so the usual focal lengths are easy to hit.
        val rounded = presets.firstOrNull { kotlin.math.abs(it - mm) < 1.2f } ?: mm.roundToInt()
        val target = if (OutputCrop.valid(rounded, native.toFloat())) rounded else 0
        val current = c.outputCropMm()
        if (target == current) return@onPinch
        if (target in presets || (target == 0) != (current == 0))
            overlay.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        c.setOutputCropMm(target)
        updateLkrZoomChip()   // viewfinder scale / frame lines + chip label
    }
    overlay.onPinchEnd = {
        if (pinchMm != null) {
            pinchMm = null
            val mm = controllerIfReady?.outputCropMm() ?: 0
            setStatus(if (mm > 0) "CROP ${mm}mm" else "CROP OFF")
            updateQuickControls()
        }
    }
}

/**
 * Seats and labels the chip, closes the strip where crop mode is not offered, and draws frame lines.
 * [factor] is the open lens's crop (1 = none); called from [updateLkrZoomChip] on every controls refresh.
 */
internal fun MainActivity.updateCropChip(factor: Float) {
    val c = controllerIfReady
    val native = if (isVideoMode) null else c?.outputCropNativeMm()
    val mm = c?.outputCropMm() ?: 0
    val lines = OutputCrop.frameLines(this)
    findViewById<CameraGuideOverlay>(R.id.guideOverlay)?.apply {
        cropFrame = if (lines && !isVideoMode) factor else 1f
        cropLabel = if (mm > 0) "${mm}mm" else null
    }
    applyLensCropLabel()
    val root = cropRoot() ?: return
    val strip = root.findViewWithTag<View>(STRIP_TAG) ?: return
    if (native == null || c?.activeSettingsKey() != stripLensKey) { root.removeView(strip); return }
    if (root.height == 0) { root.post { if (!isFinishing) updateCropChip(factor) }; return }
    // Just above the bottom panel (the lens row), over the picture's lower edge only while open.
    val rootAt = IntArray(2).also(root::getLocationInWindow)
    val panel = findViewById<View>(R.id.controlPanel) ?: return
    val panelTop = if (squareRailPx > 0) root.height else IntArray(2).also(panel::getLocationInWindow)[1] - rootAt[1]
    val stripBottom = (root.height - panelTop + dp(8)).coerceAtLeast(0)
    (strip.layoutParams as? FrameLayout.LayoutParams)?.let { p ->
        if (p.bottomMargin != stripBottom || p.rightMargin != squareRailPx) {
            p.bottomMargin = stripBottom
            p.rightMargin = squareRailPx
            strip.layoutParams = p
        }
    }
    for (i in 0 until (strip as LinearLayout).childCount)
        (strip.getChildAt(i) as? RotatingContent)?.contentRotation = controlRotationDegrees
}

private fun MainActivity.updateCropChip() = updateCropChip(
    if (isVideoMode) 1f else controllerIfReady?.outputCropFactor() ?: 1f)
