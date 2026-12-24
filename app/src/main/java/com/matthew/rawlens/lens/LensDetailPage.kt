// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.AlertDialog
import android.graphics.Typeface
import android.text.InputFilter
import android.text.InputType
import android.util.TypedValue
import android.view.Gravity
import android.view.ViewGroup
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

/**
 * Settings → Lenses → one lens (after rawr / PhotonCamera's per-lens page):
 * every setting stored per camera ID lives here — name, RAW size and format,
 * custom RAW reader, sensor levels / DNG calibration and vendor keys.
 * Editors work on this lens's settings key even when another lens is open.
 */
internal fun MainActivity.showLensDetailPage(
    lens: DiscoveredLens,
    zoomLabel: String,
    autoName: String = zoomLabel,
    cameraId: String = lens.id,
) {
    val key = lens.id
    val names = LensListStore(this)
    val dialog = android.app.Dialog(this, R.style.Theme_RawLens)
    val selectable = TypedValue().also {
        theme.resolveAttribute(android.R.attr.selectableItemBackground, it, true)
    }.resourceId
    val column = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(20), 0, dp(20), dp(24))
    }
    fun section(title: String) = column.addView(TextView(this).apply {
        text = title
        textSize = 12f
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        isAllCaps = true
        letterSpacing = 0.12f
        setTextColor(getColor(R.color.text_secondary))
        setPadding(0, dp(20), 0, dp(8))
    })
    fun note(text: String) = column.addView(TextView(this).apply {
        this.text = text
        textSize = 11f
        setTextColor(getColor(R.color.text_muted))
        setPadding(0, 0, 0, dp(6))
    })
    fun row(title: String, detail: String, active: Boolean, action: () -> Unit) =
        column.addView(twoLineChipButton(title, detail, active, action))

    lateinit var rebuild: () -> Unit
    fun afterChange(status: String, reopen: Boolean) {
        setStatus(status)
        if (reopen && controller.activeSettingsKey() == key) controller.reopenCamera()
        rebuild()
    }

    fun rename() {
        val input = EditText(this).apply {
            setText(names.name(key).orEmpty())
            hint = autoName
            setSingleLine()
            filters = arrayOf(InputFilter.LengthFilter(LensListStore.NAME_MAX_LENGTH))
            setSelection(text.length)
        }
        RawLensDialogBuilder(this)
            .setTitle("Name for ${lens.title}")
            .setMessage("Up to ${LensListStore.NAME_MAX_LENGTH} characters, shown on the viewfinder button.")
            .setView(LinearLayout(this).apply {
                setPadding(dp(20), dp(8), dp(20), 0)
                addView(input, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, wrapContent()))
            })
            .setPositiveButton("Save") { _, _ ->
                names.setName(key, input.text.toString()); refreshLensSwitcher(); rebuild()
            }
            .setNeutralButton("Automatic") { _, _ ->
                names.setName(key, ""); refreshLensSwitcher(); rebuild()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    fun choose(title: String, items: List<String>, current: Int, onPick: (Int) -> Unit) {
        RawLensDialogBuilder(this)
            .setTitle("$title · ID $key")
            .setSingleChoiceItems(items.toTypedArray(), current) { d, which -> onPick(which); d.dismiss() }
            .setNegativeButton("Cancel", null)
            .show()
    }

    fun customReader() {
        val input = EditText(this).apply {
            hint = "Width × height, e.g. 8192x6144"
            inputType = InputType.TYPE_CLASS_TEXT
            isSingleLine = true
            setText(rawSizePreferenceStore.customReaderSize(key).orEmpty())
        }
        val d = AlertDialog.Builder(this)
            .setTitle("Custom RAW reader · ID $key")
            .setMessage("Photo RAW resolution for this lens. For full-size RAW (50 MP and more) the known keys for this phone are added by themselves. The camera HAL must accept the size.")
            .setView(input)
            .setPositiveButton("Apply", null)
            .setNeutralButton("Turn off") { _, _ ->
                controller.setCustomRawReaderSize(key, null); rebuild()
            }
            .setNegativeButton("Cancel", null)
            .show()
        d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val size = RawSizePreferenceStore.normalizeReaderSize(input.text.toString())
            if (size == null) {
                input.error = "Enter a valid RAW size as width × height"
                return@setOnClickListener
            }
            controller.setCustomRawReaderSize(key, size)
            d.dismiss()
            rebuild()
        }
    }

    rebuild = {
        column.removeAllViews()
        column.addView(TextView(this).apply {
            text = listOf(lens.details.ifEmpty { lens.label }, lens.route.ifEmpty { lens.kind.sectionTitle })
                .filter { it.isNotBlank() }.joinToString("\n")
            textSize = 12f
            setTextColor(getColor(R.color.text_secondary))
            setPadding(0, dp(4), 0, 0)
        })
        if (controller.activeSettingsKey() != key) note("\nNot the open lens: changes apply the next time you switch to it. Sensor defaults come from its camera characteristics.")

        section("Identity")
        val custom = names.name(key)
        row("Viewfinder name", custom ?: "Automatic · $autoName", custom != null) { rename() }

        section("Resolution & format")
        val size = rawSizePreferenceStore.get(key)
        if (lens.rawSizes.size > 1) {
            row("RAW size", size ?: "Auto (largest)", size != null) {
                val sizes = lens.rawSizes
                val cur = size?.let { w -> sizes.indexOfFirst { RawSizePreferenceStore.normalizeSize(it) == w } + 1 }
                    ?.takeIf { it > 0 } ?: 0
                choose("RAW size", listOf("Auto (largest)") + sizes, cur) { which ->
                    val picked = if (which == 0) null else sizes[which - 1]
                    rawSizePreferenceStore.set(key, picked)
                    afterChange(if (picked == null) "RAW SIZE AUTO" else "RAW SIZE $picked", reopen = true)
                }
            }
        }
        val reader = rawSizePreferenceStore.customReaderSize(key)
        row("Custom RAW reader", reader ?: "Off · width × height the HAL does not advertise", reader != null) { customReader() }
        if (cameraId == "0" && LapisRootProfile.mode(this).raw14) {
            // The root DCG/DSG session always streams RAW_SENSOR (effectiveRawFormat), so nothing to pick.
            column.addView(twoLineChipButton("RAW format", "RAW14 · 14-bit data in a 16-bit container", true) {}.apply {
                isClickable = false
                isFocusable = false
            })
        } else if (lens.packedFormats.isNotEmpty()) {
            val format = rawFormatPreferenceStore.get(key)
            row("RAW format", format ?: "Auto (RAW_SENSOR)", format != null) {
                val formats = lens.packedFormats
                choose("RAW format", listOf("Auto (RAW_SENSOR)") + formats,
                    format?.let { formats.indexOf(it) + 1 }?.takeIf { it > 0 } ?: 0) { which ->
                    val picked = if (which == 0) null else formats[which - 1]
                    rawFormatPreferenceStore.set(key, picked)
                    afterChange(if (picked == null) "RAW FORMAT AUTO" else "RAW FORMAT $picked", reopen = true)
                }
            }
        }

        section("Exposure & optics")
        val open = controller.activeSettingsKey() == key
        column.addView(SettingsSwitch(this).apply {
            text = "Extended shutter range (up to 30 s)"
            setTextColor(getColor(R.color.text_primary))
            minHeight = dp(48)
            isChecked = controller.extendedManualShutterEnabled(cameraId)
            setOnCheckedChangeListener { _, on ->
                controller.setExtendedManualShutter(cameraId, on)
                if (open) updateQuickControls()
            }
        })
        note("Manual shutter beyond the advertised range in Photo mode (camera $cameraId). DCG/DSG keeps automatic exposure.")
        if (open) {
            row("PROGRAM AE limits", "ISO / shutter bounds for this lens", programAeProfileStore.hasProfile(key)) {
                dialog.dismiss(); showProgramPanel()
            }
        } else note("PROGRAM AE limits: open this lens in the viewfinder to edit them (they are set on the live preview).")
        val prefs = lensPreferences()
        var shadingPct = LensShadingStrength.percentFor(prefs, key)
        fun shadingLabel(pct: Int) = if (pct == 0) "Vignetting correction: Off" else "Vignetting correction: $pct%"
        val shadingText = TextView(this).apply {
            text = shadingLabel(shadingPct)
            setTextColor(getColor(R.color.text_primary))
            textSize = 14f
            setPadding(0, dp(8), 0, 0)
        }
        column.addView(shadingText)
        column.addView(SettingsSlider(this).apply {
            max = LensShadingStrength.MAX_PCT / 5
            progress = shadingPct / 5
            setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                    shadingPct = progress * 5
                    shadingText.text = shadingLabel(shadingPct)
                }
                override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                    prefs.edit().putInt(LensShadingStrength.keyFor(key), shadingPct).apply()
                    if (open) LensShadingStrength.setPercent(shadingPct)
                    setStatus(if (shadingPct == 0) "VIGNETTING CORRECTION OFF" else "VIGNETTING CORRECTION $shadingPct%")
                }
            })
        })
        note("Strength of the camera's lens-shading map for this lens: 100% = as reported, 0% = off. Lower it if a plain wall has a dark centre and bright corners (RAW already corrected by the phone).")

        section("Sensor & DNG")
        val dng = dngMetadataOverrideStore.get(key)
        val levels = dng.blackLevels != null || dng.whiteLevel != null
        row("Black & white levels",
            if (levels) "Custom · black ${dng.blackLevels?.joinToString("/") { it.toInt().toString() } ?: "device"} · white ${dng.whiteLevel?.toInt() ?: "device"}"
            else "Device default",
            levels) { showDngLevelsEditor(key, controller.dngMetadataDefaults(key)) }
        row("DNG calibration", "Noise model, color, calibration and forward matrices",
            dng.noiseProfile != null || dng.colorMatrix1 != null || dng.colorMatrix2 != null ||
                dng.cameraCalibration1 != null || dng.cameraCalibration2 != null ||
                dng.forwardMatrix1 != null || dng.forwardMatrix2 != null) { showDngMetadataOverrideEditor(key) }

        section("Vendor keys")
        val vendor = vendorKeyStore.get(key)
        val on = vendor.activeEntries().size
        row("Vendor keys", "${vendor.entries.size} keys · $on on · session and request keys, presets, discovery", on > 0) {
            showVendorKeysEditor(key)
        }
        note("Vendor keys, levels and calibration are exported with “Export profiles ZIP” on the Lenses page.")
    }
    rebuild()
    // Sub-editors are dialogs above this page: refresh summaries when it regains focus.
    dialog.window?.decorView?.viewTreeObserver?.addOnWindowFocusChangeListener { focused -> if (focused) rebuild() }

    val header = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(12), dp(12), dp(12), dp(4))
        addView(TextView(context).apply {
            text = "←"
            textSize = 22f
            gravity = Gravity.CENTER
            contentDescription = "Back"
            setTextColor(getColor(R.color.text_primary))
            setBackgroundResource(selectable)
            setOnClickListener { dialog.dismiss() }
        }, LinearLayout.LayoutParams(dp(48), dp(48)))
        addView(TextView(context).apply {
            text = "$zoomLabel · ${lens.title}"
            textSize = 20f
            maxLines = 2
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            isAccessibilityHeading = true
            setTextColor(getColor(R.color.text_primary))
            setPadding(dp(12), 0, dp(4), 0)
        }, LinearLayout.LayoutParams(0, wrapContent(), 1f))
        addView(TextView(context).apply {
            text = "ID $key"
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(getColor(R.color.text_muted))
        })
    }
    val page = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(getColor(R.color.surface))
        addView(header)
        addView(ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            addView(column)
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
    }
    RawLensUi.showFullscreen(dialog, page)
}
