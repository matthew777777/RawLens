// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import com.matthew.rawlens.MainActivity.Companion.MANUAL_PANEL_TIMEOUT_MS

import com.matthew.rawlens.MainActivity.Companion.KEY_LAST_CAMERA_ID

import com.matthew.rawlens.MainActivity.Companion.HISTOGRAM_INTERVAL_MS

import com.matthew.rawlens.MainActivity.Companion.HISTOGRAM_RAW_HOLD_MS

import com.matthew.rawlens.MainActivity.Companion.KEY_SCOPE_MODE

import com.matthew.rawlens.MainActivity.Companion.KEY_HISTOGRAM

import com.matthew.rawlens.MainActivity.Companion.KEY_LEVEL

import com.matthew.rawlens.MainActivity.Companion.KEY_AE_METERING_MODE

import com.matthew.rawlens.MainActivity.Companion.SLIDER_STEPS

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.Context
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.PowerManager
import android.net.Uri
import android.hardware.SensorManager
import android.os.Bundle
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.KeyEvent
import android.view.OrientationEventListener
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.TextView
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.Button
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.CheckBox
import android.widget.ImageButton
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.ScrollView
import android.graphics.Typeface
import android.graphics.Color
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.drawable.ColorDrawable
import android.text.InputType
import android.text.SpannableString
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import java.io.File
import java.util.Locale
import android.os.Build
import android.os.SystemClock

// Quick panel tiles, scopes, level, lens switcher and the manual control ruler. Moved verbatim from MainActivity.

/**
 * Dual-function AE metering button: in PROGRAM it cycles the RAW exposure
 * metering (center → average → spot); in every other mode it cycles the
 * hardware AE metering exactly as before.
 */
internal fun MainActivity.cycleAeMeteringMode() {
    if (captureExposureMode == CaptureExposureMode.NIGHT) {
        setStatus("NIGHT • CENTRE-WEIGHTED METERING")
        return
    }
    if (captureExposureMode.usesProgramAe) {
        if (!controller.hasManualSensorControl()) {
            setStatus("ANDROID AE • NO MANUAL SENSOR")
            return
        }
        val next = nextProgramMetering(programProfile().metering)
        saveProgramProfile(programProfile().copy(metering = next))
        setStatus("RAW METER ${next.name}")
        updateQuickControls()
        return
    }
    val modes = AeMeteringMode.entries
    val next = modes[(modes.indexOf(aeMeteringMode) + 1) % modes.size]
    if (!controller.setAeMeteringMode(next)) return
    aeMeteringMode = next
    lensPreferences().edit().putInt(KEY_AE_METERING_MODE, next.preferenceValue).apply()
    updateQuickControls()
}

internal fun MainActivity.closeFloatingPanels() {
    closePhotoStrip()
    hideManualControl()
    hideQuickControls()
}


internal fun MainActivity.setQuickTileState(tile: TextView, active: Boolean) {
    tile.isSelected = active
}

/** Top-bar gold tags: only photo features that are on right now. */
internal fun MainActivity.refreshFeatureTags(ettrEnabled: Boolean) {
    val tags = if (isVideoMode) emptyList() else listOfNotNull(
        "HDR+".takeIf { hdrPlusSettings.enabled },
        mfsrSettings.label.takeIf { mfsrSettings.enabled },
        "ETTR".takeIf { ettrEnabled },
        "BRACKETS".takeIf { hdrEnabled },
        "BURST".takeIf { releaseMode == 1 },
        "${timerSeconds}S".takeIf { timerSeconds > 0 },
    )
    featureTags.setTextIfChanged(tags.joinToString(" · "))
    // Shown in the viewfinder info pill (TopInfoStack), not in the top bar.
    featureTags.visibility = View.GONE
}

internal fun MainActivity.refreshExposureAutoIndicators() {
    isoControl.exposureAutomatic = manualRangeFor(ManualControl.ISO)?.automatic == true
    shutterControl.exposureAutomatic = manualRangeFor(ManualControl.SHUTTER)?.automatic == true
    wbControl.exposureAutomatic = manualRangeFor(ManualControl.WHITE_BALANCE)?.automatic == true
}

/** Both scope views share one bottom slot; only the active mode is visible. */
internal fun MainActivity.scopeViews(): List<View> = listOf(histogramView, waveformView)

internal fun MainActivity.activeScopeView(): View =
    if (scopeMode == ScopeMode.WAVEFORM) waveformView else histogramView

internal fun MainActivity.syncScopeVisibility() {
    histogramView.visibility =
        if (!recordingTools.isPreviewSleeping && histogramEnabled && scopeMode == ScopeMode.HISTOGRAM) View.VISIBLE else View.GONE
    waveformView.visibility =
        if (!recordingTools.isPreviewSleeping && histogramEnabled && scopeMode == ScopeMode.WAVEFORM) View.VISIBLE else View.GONE
    // A GONE -> VISIBLE scope has no measured size yet: seat it now from
    // the fixed slot (plus a deferred measured correction) so showing it
    // in landscape never parks it behind the panel until next rotation.
    if (activeScopeView().visibility == View.VISIBLE) seatScopeSlot()
}

internal fun MainActivity.toggleLevel() {
    levelEnabled = !levelEnabled
    lensPreferences().edit().putBoolean(KEY_LEVEL, levelEnabled).apply()
    syncLevelVisibility()
    updateQuickControls()
    setStatus(if (levelEnabled) "LEVEL ON" else "LEVEL OFF")
}



internal fun MainActivity.scopeTileLabel(): String = when {
    !histogramEnabled -> "OFF"
    scopeMode == ScopeMode.WAVEFORM -> "WAVE"
    else -> "HISTO"
}

internal fun MainActivity.persistScopeSelection() {
    lensPreferences().edit()
        .putBoolean(KEY_HISTOGRAM, histogramEnabled)
        .putString(KEY_SCOPE_MODE, scopeMode.name)
        .apply()
}



internal fun MainActivity.scopeStatusLabel(): String {
    val mode = if (scopeMode == ScopeMode.WAVEFORM) "WAVE" else "HISTO"
    val source = if (scopeAgxApplied()) "JPEG" else "RAW"
    return "$mode $source"
}


/** Freshness changes the accessibility status, never the selected mode or source. */
internal fun MainActivity.rawScopeStalled(): Boolean =
    RawHistogramThrottle.isStalled(SystemClock.elapsedRealtime(), lastRawScopeMs, HISTOGRAM_RAW_HOLD_MS)


internal fun MainActivity.controlText(label: String, rawValue: String): String {
    val value = rawValue.removePrefix(label).trim().ifEmpty { "--" }
    return "$label\n$value"
}

internal fun TextView.setTextIfChanged(value: String) {
    if (!android.text.TextUtils.equals(text, value)) text = value
}

internal fun MainActivity.refreshLensSwitcher() {
    val options = controller.lensOptions()
    if (options.isEmpty()) return
    // Rebuilding the switcher view hierarchy on every controls publication is
    // wasted layout work; only rebuild when the lens set or selection changed.
    val signature = options.joinToString("|") { "${it.cameraId}:${it.readout}:${it.label}:${it.description}:${it.selected}:${it.experimental}" }
    if (signature == lastLensSwitcherSignature && lensSwitcher.childCount > 0) return
    lastLensSwitcherSignature = signature
    lensSwitcher.removeAllViews()
    // Round discs share the panel row (screen width minus the panel's 16dp
    // sides): 44dp each when they fit, shrinking to a 36dp floor; past
    // that the row scrolls (lensScroll). Idle discs sit slightly smaller
    // so the selected lens reads as the one in front.
    val gap = dp(6)
    // Reserve the fixed AF-ON/AE-L buttons, their margins and track padding.
    // The remaining viewport scrolls independently of those controls.
    val rowWidth = resources.displayMetrics.widthPixels - dp(32 + 108 + 12 + 8)
    val discSize = ((rowWidth - gap * (options.size - 1)) / options.size)
        .coerceIn(dp(36), dp(44))
    var selectedButton: View? = null
    options.forEachIndexed { index, option ->
        val button = RotatingTextView(this).apply {
            // Tied zoom labels carry " · <camera id>": stack the id under the zoom so
            // it stays readable inside the disc instead of being clipped off.
            val zoom = option.label.substringBefore(" · ")
            val routeId = option.label.substringAfter(" · ", "")
            text = lensDiscText(zoom, routeId)
            // Crop mode relabels the selected disc in place (applyLensCropLabel) from these.
            tag = LensDiscLabel(zoom, routeId, option.selected)
            setLineSpacing(0f, 0.85f)
            setTextColor(getColor(if (option.selected) R.color.accent else R.color.text_secondary))
            typeface = android.graphics.Typeface.create("sans-serif-condensed", android.graphics.Typeface.BOLD)
            fitLensDiscText(this, zoom, option.selected, discSize)
            gravity = Gravity.CENTER
            includeFontPadding = false
            background = lensDisc(option.selected, discSize, option.experimental)
            minWidth = 0
            minHeight = 0
            minimumWidth = discSize
            minimumHeight = discSize
            setPadding(0, 0, 0, 0)
            maxLines = if (routeId.isEmpty()) 1 else 2
            if (!option.selected) {
                scaleX = 0.88f
                scaleY = 0.88f
            }
            contentDescription = if (routeId.isEmpty()) "Switch to $zoom lens" else "Switch to $zoom lens, camera $routeId"
            option.description?.let { contentDescription=it }
            if (option.experimental) contentDescription = "${contentDescription}. Experimental: not proven on this phone yet"
            setOnClickListener {
                // The recorder owns the camera mid-take: lens is fixed until stop.
                if (videoRecording) {
                    setStatus("STOP TO SWITCH LENS")
                    return@setOnClickListener
                }
                // Tapping the lens already in use steps its crop mode (24 -> 28 -> 35 ... -> 24).
                if (option.selected && !isVideoMode && controllerIfReady?.outputCropNativeMm() != null) {
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    cycleOutputCrop()
                    return@setOnClickListener
                }
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                hideManualControl()
                lensPreferences().edit().putString(KEY_LAST_CAMERA_ID, option.cameraId).apply()
                controller.selectLens(option.cameraId,option.readout)
                if (option.experimental && !option.selected) setStatus("$zoom • EXPERIMENTAL LENS")
            }
        }
        if (option.selected) button.setOnLongClickListener {
            if (isVideoMode || controllerIfReady?.outputCropNativeMm() == null) return@setOnLongClickListener false
            it.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            openCropPicker()
            true
        }
        lensSwitcher.addView(button, LinearLayout.LayoutParams(discSize, discSize).apply {
            if (index > 0) marginStart = gap
        })
        button.contentRotation = controlRotationDegrees
        if (option.selected) {
            selectedButton = button
            // Settle-in: the newly selected disc grows from idle size.
            button.scaleX = 0.88f
            button.scaleY = 0.88f
            button.animate().scaleX(1f).scaleY(1f).setDuration(180L)
                .setInterpolator(android.view.animation.OvershootInterpolator(2f)).start()
        }
    }
    applyLensCropLabel()
    // Keep the selected lens centered when the row scrolls.
    val scroll = findViewById<android.widget.HorizontalScrollView>(R.id.lensScroll)
    selectedButton?.let { selected ->
        scroll.post {
            scroll.smoothScrollTo(selected.left + selected.width / 2 - scroll.width / 2, 0)
        }
    }
}

internal data class LensDiscLabel(val zoom: String, val routeId: String, val selected: Boolean)

/** Keeps the focal length clear of the disc's rim: at most 80 % of its width. */
private fun fitLensDiscText(disc: TextView, zoom: String, selected: Boolean, discSize: Int) {
    disc.setTextSize(android.util.TypedValue.COMPLEX_UNIT_SP, if (selected) 13f else 12f)
    val width = disc.paint.measureText(zoom)
    if (width > discSize * 0.8f)
        disc.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, disc.textSize * discSize * 0.8f / width)
}

private fun lensDiscText(zoom: String, routeId: String): CharSequence =
    if (routeId.isEmpty()) zoom else android.text.SpannableString("$zoom\n$routeId").apply {
        setSpan(android.text.style.RelativeSizeSpan(0.62f), zoom.length + 1, length,
            android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
    }

/**
 * The selected disc's zoom label under crop mode: "24mm" -> "35mm", or for "1x" style labels the zoom times the
 * crop ("1.5x"). [mm] 0 = no crop (the disc's own label).
 */
internal fun croppedLensLabel(zoom: String, mm: Int, nativeMm: Int): String {
    if (mm <= 0 || nativeMm <= 0) return zoom
    val m = Regex("""^([0-9]+(?:\.[0-9]+)?)\s*(mm|x|×)$""").find(zoom.trim()) ?: return "${mm}mm"
    if (m.groupValues[2] == "mm") return "${mm}mm"
    val value = m.groupValues[1].toFloat() * mm / nativeMm
    val text = if (kotlin.math.abs(value - Math.round(value)) < 0.05f) "${Math.round(value)}"
        else String.format(java.util.Locale.US, "%.1f", value)
    return text + m.groupValues[2]
}

/** Relabels the selected lens disc for crop mode (in place: no rebuild, so pinching never re-animates it). */
internal fun MainActivity.applyLensCropLabel() {
    val lensSwitcher = runCatching { lensSwitcher }.getOrNull() ?: return
    val c = controllerIfReady
    val native = if (isVideoMode) null else c?.outputCropNativeMm()
    val mm = if (native == null) 0 else c?.outputCropMm() ?: 0
    for (i in 0 until lensSwitcher.childCount) {
        val disc = lensSwitcher.getChildAt(i) as? TextView ?: continue
        val label = disc.tag as? LensDiscLabel ?: continue
        if (!label.selected) continue
        val zoom = croppedLensLabel(label.zoom, mm, native ?: 0)
        val text = lensDiscText(zoom, label.routeId)
        if (text.toString() != disc.text.toString()) {
            disc.text = text
            fitLensDiscText(disc, zoom, label.selected, disc.layoutParams.width)
        }
        disc.contentDescription = if (mm > 0) "$zoom crop of the ${label.zoom} lens. Tap for the next crop, " +
            "long-press for all, pinch the viewfinder to zoom." else if (native != null)
            "${label.zoom} lens in use. Tap to crop to a longer focal length, long-press for all." else disc.contentDescription
    }
}

/**
 * Lens disc drawn as a true circle: a rounded rectangle whose radius is half
 * the exact square [size], so it can never stretch into an ellipse. The
 * selected disc is top-lit accent glass with an accent rim; idle discs are
 * faint top-lit glass with a hairline rim. A lens not proven on this phone yet has a dashed rim.
 */
private fun MainActivity.lensDisc(selected: Boolean, size: Int, experimental: Boolean): android.graphics.drawable.Drawable =
    android.graphics.drawable.GradientDrawable(
        android.graphics.drawable.GradientDrawable.Orientation.TOP_BOTTOM,
        if (selected) intArrayOf(0x47DDC08D, 0x1FDDC08D) else intArrayOf(0x1FFFFFFF, 0x0AFFFFFF),
    ).apply {
        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
        cornerRadius = size / 2f
        setSize(size, size)
        val dash = if (experimental) dp(3).toFloat() else 0f
        if (selected) setStroke(dp(1) * 3 / 2, getColor(R.color.accent), dash, dash)
        else setStroke(dp(1), if (experimental) 0x80FFFFFF.toInt() else 0x24FFFFFF, dash, dash)
    }

/** Video lock-on-record switches (default off: continuous AE/AWB/AF). */
internal fun MainActivity.videoRecordLocks(): VideoRecordLocks =
    VideoRecordLocks.load { key -> lensPreferences().getBoolean(key, false) }

/** Range source follows the camera owner: recorder while rolling, controller otherwise. */
internal fun MainActivity.manualRangeFor(control: ManualControl): ManualControlRange? {
    if (control == ManualControl.WHITE_BALANCE && controller.wbPresetsEnabled) {
        val options = controller.whiteBalancePresets()
        if (options.isEmpty()) return null
        val selected = controller.snapshotVideoManual().wbPreset
        val index = options.indexOfFirst { it.first == selected }.coerceAtLeast(0)
        return ManualControlRange(0, options.lastIndex.toLong(), index.toLong(),
            selected == android.hardware.camera2.CaptureRequest.CONTROL_AWB_MODE_AUTO)
    }
    if (videoRecording) {
        runCatching { videoRecorder?.videoControlRange(control) }.getOrNull()?.let { return it }
        runCatching { encodedVideoRecorder?.videoControlRange(control) }.getOrNull()?.let { return it }
        return null
    }
    return runCatching { controller.manualControlRange(control) }.getOrNull()
}

internal fun MainActivity.setManualValueFor(control: ManualControl, value: Long?, fromFocusPull: Boolean = false) {
    if (control == ManualControl.WHITE_BALANCE && controller.wbPresetsEnabled) {
        val options = controller.whiteBalancePresets()
        val mode = if (value == null) android.hardware.camera2.CaptureRequest.CONTROL_AWB_MODE_AUTO
            else options.getOrNull(value.toInt())?.first ?: return
        controller.setWhiteBalancePreset(mode) { runOnUiThread {
            syncRecordingWhiteBalance()
            if (activeManualControl == ManualControl.WHITE_BALANCE) {
                manualAuto.isEnabled = mode != android.hardware.camera2.CaptureRequest.CONTROL_AWB_MODE_AUTO
                if (value == null) showManualControl(ManualControl.WHITE_BALANCE, allowToggle = false)
            }
        } }
        return
    }
    if (control == ManualControl.FOCUS_DISTANCE && !fromFocusPull) recordingTools.cancelFocusPull()
    if (videoRecording) {
        if (control == ManualControl.WHITE_BALANCE) controller.setManualControl(control, value)
        if (videoRecorder != null) {
            videoRecorder?.setVideoManualControl(control, value)
            refreshVideoChip(control)
            return
        }
        if (encodedVideoRecorder != null) {
            encodedVideoRecorder?.setVideoManualControl(control, value)
            refreshVideoChip(control)
            return
        }
    }
    controller.setManualControl(control, value)
}

/** Optimistic chip refresh while rolling (the stills controller is stopped). */
internal fun MainActivity.refreshVideoChip(control: ManualControl) {
    val range = manualRangeFor(control) ?: return
    when (control) {
        ManualControl.ISO -> isoControl.text = controlText("ISO", range.current.toString())
        ManualControl.SHUTTER -> shutterControl.text =
            controlText(shutterLabel(range.current), formatShutter(range.current))
        ManualControl.WHITE_BALANCE -> wbControl.text =
            controlText("WB", if (range.automatic) "Auto" else "${range.current} K")
        ManualControl.FOCUS_DISTANCE -> refreshFocusReadout()
        ManualControl.EXPOSURE_COMPENSATION -> {
            val isManualExposure = runCatching {
                (videoRecorder?.videoManual ?: encodedVideoRecorder?.videoManual)?.let {
                    VideoManualPolicy.wantsManualExposure(it)
                } ?: false
            }.getOrDefault(false)
            evControl.text = if (isManualExposure) {
                controlText("EV", "EV --")
            } else {
                controlText("EV", formatVideoEvStops(range.current))
            }
        }
    }
    refreshExposureAutoIndicators()
}

private fun MainActivity.videoEvStops(index: Long): Float? {
    val step = runCatching {
        videoRecorder?.exposureCompensationStep() ?: encodedVideoRecorder?.exposureCompensationStep()
    }.getOrNull()?.takeIf { it > 0f } ?: return null
    return index * step
}

internal fun MainActivity.formatVideoEvStops(index: Long): String =
    videoEvStops(index)?.let { String.format(Locale.US, "EV %+.1f", it) } ?: "EV $index"

internal fun MainActivity.showManualControl(control: ManualControl, allowToggle: Boolean = true) {
    recordingTools.wakePreview()
    hideQuickControls()
    if (allowToggle && activeManualControl == control && manualPanel.visibility == View.VISIBLE) {
        hideManualControl()
        return
    }
    val range = manualRangeFor(control)
    if (range == null) {
        setStatus("${shortControlName(control)} N/A")
        return
    }
    cancelPendingSliderUpdate()
    activeManualControl = control
    activeProgramAxis = null
    manualLimits.visibility = View.GONE
    manualSlider.max = sliderSteps(control, range)
    manualSlider.progress = sliderProgress(control, range)
    manualAuto.visibility = View.VISIBLE
    refreshRulerStateButton(manual = !range.automatic)
    showRulerActions(control)
    refreshRuleSliderAccessibility()
    refreshWbTintRow()
    refreshShutterAngleRow()
    manualPanel.visibility = View.VISIBLE
    recordingTools.show()
    updateOverlayStack()
    manualPanel.post { updateOverlayStack() }
    scheduleManualPanelHide()
}

/** Use the same camera-value mapping for the scale and its accessibility readout. */
internal fun MainActivity.refreshRuleSliderAccessibility() {
    val control = activeProgramAxis ?: activeManualControl ?: return
    val range = manualRangeFor(control) ?: return
    fun labelAt(progress: Int) = formatManualValue(control, sliderValue(control, range, progress))
    val valueText = labelAt(manualSlider.progress)
    manualSlider.valueLabel = valueText
    manualSlider.referenceLabels = if (control == ManualControl.WHITE_BALANCE && controller.wbPresetsEnabled) {
        null
    } else {
        fun referenceAt(position: Int) = labelAt(position).removePrefix("ISO ").removeSuffix(" EV")
        referenceAt(manualSlider.max / 4) to referenceAt(manualSlider.max * 3 / 4)
    }
    manualSlider.contentDescription = "${controlName(control)}, $valueText"
    refreshWbTintRow()
}

internal fun MainActivity.scheduleManualPanelHide() {
    cancelManualPanelHide()
    manualPanelHide = Runnable { hideManualControl() }.also {
        manualPanel.postDelayed(it, MANUAL_PANEL_TIMEOUT_MS)
    }
}

internal fun MainActivity.cancelManualPanelHide() {
    manualPanelHide?.let(manualPanel::removeCallbacks)
    manualPanelHide = null
}


internal fun MainActivity.sliderSteps(control: ManualControl, range: ManualControlRange): Int =
    when {
        control == ManualControl.EXPOSURE_COMPENSATION ||
            (control == ManualControl.WHITE_BALANCE && controller.wbPresetsEnabled) ->
            (range.maximum - range.minimum).toInt().coerceAtLeast(1)
        else -> SLIDER_STEPS
    }

private fun usesLogScale(control: ManualControl, range: ManualControlRange): Boolean =
    range.minimum > 0L && (control == ManualControl.SHUTTER || control == ManualControl.ISO)

/**
 * Colour temperature is perceived on the reciprocal (mired) axis, not in Kelvin: a linear
 * Kelvin slider crawls at 9000 K and jumps at 2500 K. Same travel now means the same shift.
 */
private fun usesMiredScale(control: ManualControl, range: ManualControlRange): Boolean =
    control == ManualControl.WHITE_BALANCE && range.minimum > 0L

internal fun MainActivity.sliderProgress(control: ManualControl, range: ManualControlRange): Int {
    if (range.maximum <= range.minimum) return 0
    val fraction = when {
        usesLogScale(control, range) -> kotlin.math.ln(range.current.toDouble() / range.minimum) /
            kotlin.math.ln(range.maximum.toDouble() / range.minimum)
        usesMiredScale(control, range) -> {
            val min = ManualWhiteBalance.mired(range.minimum.toInt())
            val max = ManualWhiteBalance.mired(range.maximum.toInt())
            (ManualWhiteBalance.mired(range.current.toInt()) - min) / (max - min)
        }
        else -> (range.current - range.minimum).toDouble() / (range.maximum - range.minimum)
    }
    return kotlin.math.round(fraction.coerceIn(0.0, 1.0) * sliderSteps(control, range)).toInt()
}

internal fun MainActivity.sliderValue(
    control: ManualControl,
    range: ManualControlRange,
    progress: Int
): Long {
    val steps = sliderSteps(control, range)
    if (progress <= 0) return range.minimum
    if (progress >= steps) return range.maximum
    val fraction = progress.toDouble() / steps
    val value = when {
        usesLogScale(control, range) ->
            range.minimum * kotlin.math.exp(fraction * kotlin.math.ln(range.maximum.toDouble() / range.minimum))
        usesMiredScale(control, range) -> {
            val min = ManualWhiteBalance.mired(range.minimum.toInt())
            val max = ManualWhiteBalance.mired(range.maximum.toInt())
            ManualWhiteBalance.kelvin(min + fraction * (max - min)).toDouble()
        }
        else -> range.minimum + fraction * (range.maximum - range.minimum)
    }
    return kotlin.math.round(value).toLong().coerceIn(range.minimum, range.maximum)
}

internal fun MainActivity.updateAutomaticPanelValue(iso: Int, shutter: Long, wb: Int) {
    val control = activeManualControl ?: return
    if (manualPanel.visibility != View.VISIBLE || manualSlider.isTracking || hasPendingSliderUpdate) return
    if (control == ManualControl.WHITE_BALANCE && controller.wbPresetsEnabled) return
    val range = manualRangeFor(control) ?: return
    if (!range.automatic) return
    val value = when (control) {
        ManualControl.ISO -> iso.toLong()
        ManualControl.SHUTTER -> shutter
        ManualControl.WHITE_BALANCE -> wb.toLong()
        ManualControl.FOCUS_DISTANCE -> range.current
        ManualControl.EXPOSURE_COMPENSATION -> range.current
    }
    if (value > 0 || control == ManualControl.FOCUS_DISTANCE || control == ManualControl.EXPOSURE_COMPENSATION) {
        manualSlider.progress = sliderProgress(
            control, range.copy(current = value.coerceIn(range.minimum, range.maximum))
        )
        refreshRuleSliderAccessibility()
    }
}

internal fun MainActivity.controlName(control: ManualControl): String = when (control) {
    ManualControl.ISO -> "ISO sensitivity"
    ManualControl.SHUTTER -> "Shutter speed"
    ManualControl.WHITE_BALANCE -> "White balance"
    ManualControl.FOCUS_DISTANCE -> "Manual focus"
    ManualControl.EXPOSURE_COMPENSATION -> "Exposure compensation"
}

/** Abbreviated chip label for the top-right status line. */
internal fun MainActivity.shortControlName(control: ManualControl): String = when (control) {
    ManualControl.ISO -> "ISO"
    ManualControl.SHUTTER -> "S"
    ManualControl.WHITE_BALANCE -> "WB"
    ManualControl.FOCUS_DISTANCE -> "MF"
    ManualControl.EXPOSURE_COMPENSATION -> "EV"
}

internal fun MainActivity.formatManualValue(control: ManualControl, value: Long): String = when (control) {
    ManualControl.ISO -> "ISO $value"
    ManualControl.SHUTTER -> formatShutter(value)
    ManualControl.WHITE_BALANCE -> if (controller.wbPresetsEnabled)
        controller.whiteBalancePresets().getOrNull(value.toInt())?.second ?: "Auto"
        else "${value} K"
    ManualControl.FOCUS_DISTANCE -> formatFocusDistance(value)
    ManualControl.EXPOSURE_COMPENSATION -> {
        val stops = if (videoRecording) videoEvStops(value) else controller.exposureCompensationStops(value)
        if (stops != null) String.format(Locale.US, "%+.1f EV", stops) else "Step $value"
    }
}

/** Focus cell: "MF" with the set distance, or "AF" with the distance the lens reports now. */
internal fun MainActivity.refreshFocusReadout() {
    val c = controllerIfReady ?: return
    val range = manualRangeFor(ManualControl.FOCUS_DISTANCE)
    // During a take the recorder owns the camera and the preview's last distance is stale.
    val live = !videoRecording && c.snapshotVideoMeteredFocus() != null
    val (label, value) = focusReadout(range, c.isFixedFocus(), live) { formatFocusDistance(it) }
    focusControl.setTextIfChanged(controlText(label, value))
}

/** Label and value of the focus cell; a lens that reports no distance reads "Auto". */
internal fun focusReadout(
    range: ManualControlRange?, fixed: Boolean?, live: Boolean, format: (Long) -> String
): Pair<String, String> = when {
    fixed == true -> "AF" to "Fixed"
    range == null -> "AF" to if (fixed == null) "--" else "Auto"
    !range.automatic -> "MF" to format(range.current).replace(" ", "")
    live -> "AF" to format(range.current).replace(" ", "")
    else -> "AF" to "Auto"
}

internal fun MainActivity.formatFocusDistance(scaledDiopters: Long): String {
    if (scaledDiopters <= 1L) return "∞"
    val meters = 1_000.0 / scaledDiopters
    val format = when {
        meters >= 10.0 -> "%.0f m"
        meters >= 1.0 -> "%.1f m"
        else -> "%.2f m"
    }
    return String.format(Locale.US, format, meters)
}

/** Share the photo settings level with PROGRAM metering and ETTR protection. */
internal fun MainActivity.cycleQuickDLighting() {
    if (isVideoMode || (!captureExposureMode.usesProgramAe &&
            !(captureExposureMode == CaptureExposureMode.AUTO && controller.getEttrSettings().enabled))) return
    val current = jpegOutputSettings()
    val levels = ActiveDLighting.entries
    val next = levels[(current.activeDLighting.ordinal + 1) % levels.size]
    if (!controller.setJpegOutputSettings(current.copy(activeDLighting = next).resolvedForPlatform())) {
        setStatus("SETTINGS AFTER SAVES")
        return
    }
    lensPreferences().edit().putString(ActiveDLighting.PREFERENCE_KEY, next.name).apply()
    updateQuickControls()
    setStatus("D-LIGHTING • ${next.label.uppercase(Locale.US)}")
}

/** Off -> Detail -> Clean; frozen per shot like every output choice. */
internal fun MainActivity.cycleQuickMono() {
    if (isVideoMode) return
    val current = jpegOutputSettings()
    val next = current.mono.mode.next()
    if (!applyPhotoOutputSettings(current.copy(mono = current.mono.copy(mode = next)))) {
        setStatus("SETTINGS AFTER SAVES")
        return
    }
    updateQuickControls()
    setStatus(if (next.enabled) "B&W • ${next.label.uppercase(Locale.US)}" else "COLOR")
}

/** Cycles the saved-photo frame style (JPEG / JXL only; never the DNG). */
internal fun MainActivity.cycleQuickFrame() {
    if (isVideoMode) return
    val current = FrameBorder.prefs(this)
    val styles = FrameStyle.entries
    val next = styles[(styles.indexOf(current.style) + 1) % styles.size]
    FrameBorder.setStyle(this, next)
    updateQuickControls()
    lookPanel?.onFrameChanged()
    setStatus(if (next == FrameStyle.OFF) "FRAME • OFF" else "FRAME • ${next.label.uppercase(Locale.US)}")
}

/** Photo viewfinder previews B&W by folding luma into its colour matrix (zero GPU cost). */
internal fun MainActivity.applyMonoPreview() {
    findViewById<RawViewfinder>(R.id.rawViewfinder)?.monoPreview =
        !isVideoMode && jpegOutputSettings().mono.enabled
}

internal fun MainActivity.openWhiteBalanceControl() {
    showManualControl(ManualControl.WHITE_BALANCE)
}

internal fun MainActivity.syncRecordingWhiteBalance() {
    if (!videoRecording) return
    val selection = controller.snapshotVideoManual()
    videoRecorder?.setVideoWhiteBalance(selection.wbKelvin, selection.wbPreset)
    encodedVideoRecorder?.setVideoWhiteBalance(selection.wbKelvin, selection.wbPreset)
    wbControl.text = controlText("WB", controller.whiteBalanceLabel())
}

/** AF-ON and AE-L have no seat of their own any more: they are a hold on the ruler state button. */
internal fun MainActivity.showRulerActions(@Suppress("UNUSED_PARAMETER") control: ManualControl?) {
    findViewById<View>(R.id.afOnButton).visibility = View.GONE
    findViewById<View>(R.id.aeLockButton).visibility = View.GONE
}

/** Lock that a hold on [control]'s state button toggles, if any (photo only). */
internal fun MainActivity.rulerLockActive(control: ManualControl): Boolean = when (control) {
    ManualControl.FOCUS_DISTANCE -> focusHeld
    ManualControl.ISO, ManualControl.SHUTTER, ManualControl.EXPOSURE_COMPENSATION -> exposureHeld
    ManualControl.WHITE_BALANCE -> false
}

internal fun MainActivity.toggleRulerLock(control: ManualControl) {
    if (isVideoMode) { setStatus("LOCK IS PHOTO ONLY"); return }
    manualAuto.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
    when (control) {
        ManualControl.FOCUS_DISTANCE -> controller.focusOnSelectedPoint()
        ManualControl.ISO, ManualControl.SHUTTER, ManualControl.EXPOSURE_COMPENSATION -> controller.toggleExposureHold()
        ManualControl.WHITE_BALANCE -> setStatus(rulerHint(control))
    }
}

internal fun rulerHint(control: ManualControl): String = when (control) {
    ManualControl.WHITE_BALANCE -> "MOVE RULER = MANUAL WB"
    ManualControl.FOCUS_DISTANCE -> "MOVE RULER = MANUAL • HOLD = FOCUS + LOCK"
    else -> "MOVE RULER = MANUAL • HOLD = LOCK"
}

/**
 * The ruler's one state button: AUTO (accent) while the camera decides, MANUAL once the
 * ruler moved (tap = back to Auto), LOCKED while AF-ON/AE-L holds an auto value (tap = release).
 * [manual] overrides the stored state right after a ruler move.
 */
internal fun MainActivity.refreshRulerStateButton(manual: Boolean? = null) {
    val control = activeManualControl ?: return
    val isManual = manual ?: !(manualRangeFor(control)?.automatic ?: true)
    val ev = control == ManualControl.EXPOSURE_COMPENSATION
    val locked = !isVideoMode && rulerLockActive(control)
    manualAuto.isEnabled = true
    manualAuto.isSelected = locked
    manualAuto.text = when {
        isManual -> if (ev) "RESET" else "MANUAL"
        locked -> "LOCKED"
        else -> if (ev) "0 EV" else "AUTO"
    }
    manualAuto.setTextColor(getColor(if (isManual) R.color.text_primary else R.color.accent))
    manualAuto.contentDescription = when {
        isManual -> if (ev) "Exposure compensation set. Tap to return to 0." else "Manual value. Tap to return to Auto."
        locked -> "Automatic value locked. Tap to release."
        else -> "Automatic. Move the ruler to override; hold to lock."
    }
}

private const val WB_TINT_STEPS = 200 // -100..+100 -> tint -1..+1 (positive = magenta)

/**
 * Tint ruler beside the WB ruler. Manual WB: the per-lens manual tint (same as Settings).
 * Auto WB: the auto-WB taste tint. Viewfinder, JPEG and DNG all follow.
 */
internal fun MainActivity.setupWbTintSlider() {
    val slider = findViewById<RuleSliderView>(R.id.wbTintSlider) ?: return
    slider.max = WB_TINT_STEPS
    fun apply(save: Boolean) {
        val tint = ((slider.progress - WB_TINT_STEPS / 2) / 100f).coerceIn(-1f, 1f)
        if (wbTintTargetsAuto()) {
            AutoWbBias.tint = tint
            if (save) lensPreferences().edit().putFloat(AutoWbBias.KEY_TINT, tint).apply()
        } else {
            controller.setManualWbTint(tint)
            if (save) lensPreferences().edit().putFloat(ManualWhiteBalance.KEY_TINT, tint).apply()
        }
        refreshWbTintLabel()
    }
    slider.onProgressChanged = { apply(save = false) }
    slider.onStartTracking = { cancelManualPanelHide() }
    slider.onStopTracking = { _, changed -> if (changed) apply(save = true); scheduleManualPanelHide() }
    findViewById<View>(R.id.wbTintReset)?.setOnClickListener {
        slider.progress = WB_TINT_STEPS / 2
        apply(save = true)
        scheduleManualPanelHide()
    }
}

private fun MainActivity.wbTintTargetsAuto(): Boolean =
    manualRangeFor(ManualControl.WHITE_BALANCE)?.automatic != false

internal fun MainActivity.refreshWbTintRow() {
    // The old separate tint row only holds the reset button now; it stays hidden and the
    // AUTO button resets tint too. The tint ruler sits beside the Kelvin ruler.
    findViewById<View>(R.id.wbTintRow)?.visibility = View.GONE
    val show = activeProgramAxis == null && activeManualControl == ManualControl.WHITE_BALANCE
    findViewById<View>(R.id.wbTintSlider)?.visibility = if (show) View.VISIBLE else View.GONE
    refreshWbPresetRow(show)
    if (!show) return
    val tint =if (wbTintTargetsAuto()) {
        AutoWbBias.load(lensPreferences()); AutoWbBias.tint
    } else lensPreferences().getFloat(ManualWhiteBalance.KEY_TINT, 0f)
    val slider = findViewById<RuleSliderView>(R.id.wbTintSlider)
    if (!slider.isTracking) slider.progress = (kotlin.math.round(tint * 100f).toInt() + WB_TINT_STEPS / 2).coerceIn(0, WB_TINT_STEPS)
    refreshWbTintLabel()
}

private fun MainActivity.refreshWbTintLabel() {
    val slider = findViewById<RuleSliderView>(R.id.wbTintSlider) ?: return
    val v = slider.progress - WB_TINT_STEPS / 2
    val side = when { v > 0 -> "M +$v"; v < 0 -> "G ${-v}"; else -> "0" }
    slider.valueLabel = "Tint $side${if (wbTintTargetsAuto()) " (auto)" else ""}"
    slider.referenceLabels = "Green" to "Magenta"
    slider.contentDescription = "White balance tint, $side"
}

