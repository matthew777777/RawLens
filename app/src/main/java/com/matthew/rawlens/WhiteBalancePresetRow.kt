// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView

/**
 * WB preset icons above the Kelvin and tint rulers (rawr-style rail, laid out as a row).
 * Each preset is only a Kelvin shortcut: it moves the Kelvin ruler, so the Kelvin and tint
 * sliders are always there. This replaces the old hidden "hold WB = presets mode", whose
 * ruler had no Kelvin value and no tint and stuck because it was saved.
 */
internal data class WbPreset(val label: String, val kelvin: Int?, val icon: Int)

internal val WB_PRESETS = listOf(
    WbPreset("Auto", null, 0),
    WbPreset("Tungsten 2850 K", 2850, R.drawable.ic_wb_incandescent),
    WbPreset("Fluorescent 4000 K", 4000, R.drawable.ic_wb_fluorescent),
    WbPreset("Daylight 5500 K", 5500, R.drawable.ic_wb_daylight),
    WbPreset("Cloudy 6500 K", 6500, R.drawable.ic_wb_cloudy),
    WbPreset("Shade 7500 K", 7500, R.drawable.ic_wb_shade),
)

private fun MainActivity.wbChipBackground(selected: Boolean) = GradientDrawable().apply {
    shape = GradientDrawable.RECTANGLE
    cornerRadius = dp(12).toFloat()
    setColor(if (selected) getColor(R.color.quick_gold_surface) else 0xCC121417.toInt())
    setStroke(dp(1), if (selected) getColor(R.color.accent) else getColor(R.color.outline))
}

/** Builds the chips once; [refreshWbPresetRow] keeps the highlight in step with the ruler. */
internal fun MainActivity.bindWbPresetRow() {
    val row = findViewById<LinearLayout>(R.id.wbPresetRow) ?: return
    if (row.childCount > 0) return
    WB_PRESETS.forEachIndexed { index, preset ->
        val chip = FrameLayout(this).apply {
            contentDescription = "White balance ${preset.label}"
            isClickable = true
            isFocusable = true
            tag = preset
            setOnClickListener {
                it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                applyWbPreset(preset)
            }
        }
        if (preset.kelvin == null) {
            chip.addView(TextView(this).apply {
                text = "AWB"
                textSize = 11f
                setTextColor(getColor(R.color.text_primary))
                typeface = android.graphics.Typeface.create("sans-serif-condensed", android.graphics.Typeface.BOLD)
                gravity = Gravity.CENTER
            }, FrameLayout.LayoutParams(-1, -1))
        } else {
            chip.addView(ImageView(this).apply {
                setImageResource(preset.icon)
                scaleType = ImageView.ScaleType.FIT_CENTER
                val pad = dp(11)
                setPadding(pad, pad, pad, pad)
            }, FrameLayout.LayoutParams(-1, -1))
        }
        row.addView(chip, LinearLayout.LayoutParams(0, dp(44), 1f).apply {
            if (index > 0) marginStart = dp(6)
        })
    }
}

private fun MainActivity.applyWbPreset(preset: WbPreset) {
    // Straight to the controller: this also leaves the legacy HAL preset mode
    // (setManualControl(WB) clears wbPresetsEnabled), so Kelvin + tint rulers stay.
    if (videoRecording) setManualValueFor(ManualControl.WHITE_BALANCE, preset.kelvin?.toLong())
    else controller.setManualControl(ManualControl.WHITE_BALANCE, preset.kelvin?.toLong())
    syncRecordingWhiteBalance()
    // Re-seat the ruler on the new value once the controller has it.
    findViewById<View>(R.id.wbPresetRow)?.postDelayed({
        if (activeManualControl == ManualControl.WHITE_BALANCE) {
            showManualControl(ManualControl.WHITE_BALANCE, allowToggle = false)
        }
    }, 80L)
    setStatus(if (preset.kelvin == null) "WB AUTO" else "WB ${preset.label.uppercase()}")
    scheduleManualPanelHide()
}

internal fun MainActivity.refreshWbPresetRow(show: Boolean) {
    val row = findViewById<LinearLayout>(R.id.wbPresetRow) ?: return
    row.visibility = if (show) View.VISIBLE else View.GONE
    if (!show) return
    bindWbPresetRow()
    val range = manualRangeFor(ManualControl.WHITE_BALANCE)
    val auto = range?.automatic != false
    val kelvin = range?.current?.toInt()
    for (i in 0 until row.childCount) {
        val chip = row.getChildAt(i)
        val preset = chip.tag as? WbPreset ?: continue
        val selected = if (preset.kelvin == null) auto
            else !auto && !controller.wbPresetsEnabled && kelvin == preset.kelvin
        chip.background = wbChipBackground(selected)
        chip.isSelected = selected
    }
}
