// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import com.matthew.rawlens.MainActivity.Companion.KEY_FOCUS_MAGNIFIER
import com.matthew.rawlens.MainActivity.Companion.KEY_FOCUS_PEAKING_COLOR

import com.matthew.rawlens.MainActivity.Companion.KEY_FOCUS_PEAKING

import com.matthew.rawlens.MainActivity.Companion.LOCATION_PERMISSION

import com.matthew.rawlens.MainActivity.Companion.KEY_DNG_COMPRESSION

import com.matthew.rawlens.MainActivity.Companion.KEY_DNG_WRITER_BACKEND
import com.matthew.rawlens.MainActivity.Companion.KEY_OIS_MODE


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

/** Settings → General. Moved verbatim from MainActivity.showSettings (showGeneralTab). */
internal fun MainActivity.showGeneralSettings(p: SettingsPage) {
    val content = p.content
    fun sectionTitle(text: String): TextView = p.kit.sectionTitle(text)
    fun sectionDesc(text: String): TextView = p.kit.sectionDesc(text)
    fun polish() = p.kit.polish()
    fun markActive(active: Button) = p.markActive(active)
    val generalTab = p.tabs[0]
        content.removeAllViews()
        content.addView(sectionTitle("Shutter"))
        content.addView(SettingsSwitch(this).apply {
            text = "Shutter sound"
            isChecked = lensPreferences().getBoolean(KEY_SHUTTER_SOUND, true)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(KEY_SHUTTER_SOUND, enabled).apply()
            }
        })
        content.addView(sectionDesc("Classic film SLR click. Follows Android silent/vibrate mode and system sound volume. Touch vibration follows Android's haptic feedback setting."))
        val hapticsEnabled = lensPreferences().getBoolean(KEY_SHUTTER_HAPTICS, true)
        val hapticsStrength = lensPreferences().getInt(
            KEY_SHUTTER_HAPTICS_STRENGTH, DEFAULT_SHUTTER_HAPTICS_STRENGTH
        ).coerceIn(0, 100)
        val strengthLabel = TextView(this).apply {
            text = "Vibration strength: $hapticsStrength%"
            setTextColor(getColor(R.color.text_secondary))
        }
        val strengthSlider = SettingsSlider(this).apply {
            max = 100
            progress = hapticsStrength
            contentDescription = "Photo vibration strength"
            isEnabled = hapticsEnabled
            setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                    strengthLabel.text = "Vibration strength: $progress%"
                    if (fromUser) lensPreferences().edit().putInt(KEY_SHUTTER_HAPTICS_STRENGTH, progress).apply()
                }
                override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                override fun onStopTrackingTouch(seekBar: SettingsSlider) = Unit
            })
        }
        content.addView(SettingsSwitch(this).apply {
            text = "Photo vibration"
            isChecked = hapticsEnabled
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(KEY_SHUTTER_HAPTICS, enabled).apply()
                strengthSlider.isEnabled = enabled
                strengthLabel.visibility = if (enabled) View.VISIBLE else View.GONE
                strengthSlider.visibility = strengthLabel.visibility
            }
        })
        strengthLabel.visibility = if (hapticsEnabled) View.VISIBLE else View.GONE
        strengthSlider.visibility = strengthLabel.visibility
        content.addView(strengthLabel)
        content.addView(strengthSlider)
        content.addView(sectionDesc("One vibration per photo or burst. 0% disables vibration. On phones without intensity control, strength adjusts pulse length."))
        content.addView(sectionTitle("RAW capture"))
        content.addView(Button(this).apply {
            fun refresh() { text = "OIS Mode: ${initialOisMode().label}" }
            refresh()
            setOnClickListener {
                val entries = OisMode.entries.toTypedArray()
                RawLensDialogBuilder(this@showGeneralSettings)
                    .setTitle("OIS Mode")
                    .setSingleChoiceItems(entries.map { it.label }.toTypedArray(), initialOisMode().ordinal) { dialog, which ->
                        val selected = entries[which]
                        lensPreferences().edit().putString(KEY_OIS_MODE, selected.prefValue).apply()
                        controller.setOisMode(selected)
                        refresh()
                        dialog.dismiss()
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        })
        content.addView(sectionDesc("PhotonCamera-style OIS Mode. Auto sends no OIS key and lets the HAL decide (default); On/Off send the key explicitly; Auto (tripod) disables OIS on a tripod/night stillness to prevent drift. Applies immediately; lenses without OIS ignore it."))
        content.addView(p.kit.navRow("DNG sensor calibration", "Black and white levels, noise and color") {
            showDngMetadataOverrideEditor()
        })
        content.addView(p.kit.navRow("Vendor keys", "Per-lens session and request settings") {
            showVendorKeysEditor()
        })
        content.addView(Button(this).apply {
            fun refresh() { text = "DNG writer backend: ${dngWriterBackend().label}" }
            refresh()
            setOnClickListener {
                val entries = DngWriterBackend.entries.toTypedArray()
                val current = dngWriterBackend()
                RawLensDialogBuilder(this@showGeneralSettings)
                    .setTitle("DNG writer backend")
                    .setSingleChoiceItems(entries.map { it.label }.toTypedArray(), current.ordinal) { dialog, which ->
                        val selected = entries[which]
                        lensPreferences().edit().putString(KEY_DNG_WRITER_BACKEND, selected.preferenceValue).apply()
                        setStatus("WRITER • ${selected.name}")
                        refresh()
                        dialog.dismiss()
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        })
        content.addView(TextView(this).apply {
            tag = "settings-description"
            text = "Android DngCreator is the default. AUTO falls back to TinyDNG. Compatibility applies lens shading to single-frame Bayer pixels for editors such as RapidRAW: permanent correction, larger uncompressed 32-bit files, no JXL. It requires a shading map or shading already applied by the camera. It does not straighten distortion or change merged/AI DNG saves."
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
        })
        content.addView(Button(this).apply {
            fun refresh() { text = "DNG compression: ${dngCompression().label}" }
            refresh()
            setOnClickListener {
                val entries = DngCompression.entries.toTypedArray()
                val current = dngCompression()
                RawLensDialogBuilder(this@showGeneralSettings)
                    .setTitle("DNG compression")
                    .setSingleChoiceItems(entries.map { it.label }.toTypedArray(), current.ordinal) { dialog, which ->
                        val selected = entries[which]
                        lensPreferences().edit().putString(KEY_DNG_COMPRESSION, selected.preferenceValue).apply()
                        setStatus("DNG • ${selected.name}")
                        refresh()
                        dialog.dismiss()
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        })
        content.addView(TextView(this).apply {
            tag = "settings-description"
            text = "Lossless JPEG uses standard DNG compression for Bayer DNGs, including packed captures and 16-bit HDR+ merges. " +
                "JXL stores the mosaic losslessly (DNG 1.7, like iPhone ProRAW) at roughly half the size. " +
                "Needs Lightroom / Adobe DNG Converter 16+ or Apple Photos — darktable and most LibRaw tools cannot read JXL DNGs yet. " +
                "Single-frame and HDR+ merged DNGs; packed, float, and linear DNGs do not use JXL. " +
                "Both compression formats preserve capture location."
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
        })

        content.addView(SettingsSwitch(this).apply {
            text = "Lossless compression for linear DNGs"
            isChecked = lensPreferences().getBoolean(LinearRgbDngSaver.KEY_LOSSLESS_JPEG, false)
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(LinearRgbDngSaver.KEY_LOSSLESS_JPEG, checked).apply()
            }
        })
        content.addView(sectionDesc(
            "Uses lossless JPEG for MFSR and LK-R Lite DNGs. Leave off for the widest RAW editor compatibility."
        ))
        content.addView(SettingsSwitch(this).apply {
            text = "Compress large DNGs automatically"
            isChecked = LargeDngCompression.enabled(this@showGeneralSettings)
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(LargeDngCompression.KEY, checked).apply()
            }
        })
        content.addView(sectionDesc(
            "DNGs of 40 MP and more (full-size lenses, 50 MP merges) that would be saved uncompressed get lossless JPEG " +
                "instead, about half the size, same pixels. A message says when it happens. Off keeps them uncompressed."
        ))
        content.addView(SettingsSwitch(this).apply {
            text = "Embed JPEG preview in DNGs"
            isChecked = DngPreview.enabled(this@showGeneralSettings)
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(DngPreview.KEY, checked).apply()
            }
        })
        content.addView(sectionDesc(
            "Adds a small, quickly developed JPEG that phone galleries show instead of the RAW. Off leaves it out of new " +
                "DNGs: apps then develop the RAW themselves, and some galleries show black or cannot open the file. " +
                "The RAW data is the same either way."
        ))

        content.addView(sectionTitle("Viewfinder"))
        content.addView(Button(this).apply {
            fun refresh() { text = "RAW camera streams: ${controller.rawStreamMode().label}" }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("RAW camera streams", controller.rawStreamMode(), { it.label }) { picked ->
                    controller.setRawStreamMode(picked)
                    refresh()
                }
            }
        })
        content.addView(sectionDesc(
            "Automatic uses camera detection. RAW only also disables the ISP viewfinder. " +
                "Preview + RAW requires both streams. Switch back to Automatic if the camera cannot start."
        ))
        content.addView(p.kit.settingsCheck(
            "Physical camera compatibility", controller.physicalCameraCompatibilityEnabled()
        ).apply {
            setOnCheckedChangeListener { _, checked ->
                controller.setPhysicalCameraCompatibilityEnabled(checked)
            }
        })
        content.addView(sectionDesc(
            "Uses the Xiaomi 13 Ultra workaround for eligible lenses by opening them through " +
                "their logical camera. Try it if focus or exposure misbehaves on an auxiliary lens. " +
                "Turn it off if lens switching or stabilization gets worse."
        ))
        content.addView(p.kit.settingsCheck("Always use ISP preview", ispPreviewAlways()).apply {
            setOnCheckedChangeListener { _, checked ->
                setIspPreviewAlways(checked)
                setStatus(if (checked) "ISP PREVIEW • ON" else "ISP PREVIEW • OFF")
            }
        })
        content.addView(p.kit.sectionDesc(
            "Shows the camera's own ISP preview (no noise reduction, no sharpening) instead of " +
                "the RAW viewfinder, including full-resolution capture: less GPU, battery and heat while framing, but not the RAW " +
                "look. Some phones cannot run a preview stream together with RAW; they stay on " +
                "the RAW viewfinder."
        ))
        // GPU VF: selectable superpixel resolution (480/640 full-rate / 960 balanced / 1080 detail).
        content.addView(Button(this).apply {
            text = "Preview resolution: ${vfResolution}px"
            setOnClickListener {
                p.kit.choose("Preview resolution", VfResolution.OPTIONS.toList(), vfResolution, { "${it}px" }) { picked ->
                    selectVfResolution(picked)
                    text = "Preview resolution: ${vfResolution}px"
                }
            }
        })
        content.addView(Button(this).apply {
            text = "Preview: " + vfPreviewModeChoice().let { (mode, label) -> label(mode) }
            setOnClickListener {
                val (mode, modeLabel) = vfPreviewModeChoice()
                p.kit.chooseEnum("Preview", mode, modeLabel) { picked ->
                    selectVfPreviewMode(picked)
                    text = "Preview: " + vfPreviewModeChoice().let { (mode, label) -> label(mode) }
                }
            }
        })
        content.addView(Button(this).apply {
            fun refresh() { text = "Exposure overlay: ${rawExposureSettings.overlay.label}" }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("Exposure overlay", rawExposureSettings.overlay, { it.label }) { picked ->
                    saveRawExposureAssist(rawExposureSettings.copy(overlay = picked))
                    refresh()
                }
            }
        })
        content.addView(SettingsSwitch(this).apply {
            text = "RAW exposure meter"
            isChecked = rawExposureSettings.spotMeter
            setOnCheckedChangeListener { _, enabled -> saveRawExposureAssist(rawExposureSettings.copy(spotMeter = enabled)) }
        })
        content.addView(Button(this).apply {
            fun refresh() { text = "RAW meter: ${rawExposureSettings.meterMode.label}" }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("RAW meter", rawExposureSettings.meterMode, { it.label }) { picked ->
                    saveRawExposureAssist(rawExposureSettings.copy(meterMode = picked))
                    refresh()
                }
            }
        })
        content.addView(sectionDesc("RAW values before white balance, tone mapping or LOG gain. Spot follows the photo AE target; recording uses centre. Average shows the whole frame's mean EV and estimated clipped area (any RAW channel); recording measures its crop. Sparse sampling can miss tiny clipped highlights. This readout does not change exposure. Zebras mark clipping and the measured noise floor with diagonal stripes, using a learned model when available; without a reliable estimate they mark the black floor. False colour maps −10 to 0 RAW EV. Waiting means no fresh RAW data."))
        content.addView(sectionTitle("Gestures"))
        content.addView(SettingsSwitch(this).apply {
            text = "Swipe on the viewfinder opens panels"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(MainActivity.KEY_PREVIEW_PANEL_SWIPE, true)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(MainActivity.KEY_PREVIEW_PANEL_SWIPE, enabled).apply()
            }
        })
        content.addView(sectionDesc("A quick, long swipe down opens Settings, up opens quick controls. Swipes that start next to a ruler or the histogram, while the focus loupe is up, or within a second of tapping to focus are ignored. In Settings, swipe right from anywhere to go back. Double-tap a settings slider to reset it; hold ISO, SS, AF or EV to set it back to Auto; ALL AUTO in quick controls resets them all. On a ruler, moving it means manual; the button beside it shows AUTO, MANUAL (tap = back to Auto) or LOCKED; hold it to lock (focus ruler = AF-ON, exposure rulers = AE-L)."))
        content.addView(sectionTitle("Focus assist"))
        content.addView(SettingsSwitch(this).apply {
            text = "Focus peaking"
            setTextColor(getColor(R.color.text_primary))
            isChecked = focusPeakingEnabled
            setOnCheckedChangeListener { _, enabled ->
                focusPeakingEnabled = enabled
                lensPreferences().edit().putBoolean(KEY_FOCUS_PEAKING, enabled).apply()
                controller.setFocusPeakingEnabled(enabled)
                videoRecorder?.focusPeakingEnabled = enabled
                encodedVideoRecorder?.focusPeakingEnabled = enabled
                if (!enabled) setFocusPeakingVisible(false)
                setStatus(if (enabled) "PEAKING ON" else "PEAKING OFF")
            }
        })
        content.addView(sectionDesc("Draws thin colored contours along sharp edges during manual focus and tap-to-focus. The highlights appear only in the viewfinder."))
        content.addView(SettingsSwitch(this).apply {
            text = "Focus magnifier"
            setTextColor(getColor(R.color.text_primary))
            isChecked = focusPeakingOverlay.magnifierEnabled
            setOnCheckedChangeListener { _, enabled ->
                focusPeakingOverlay.magnifierEnabled = enabled
                lensPreferences().edit().putBoolean(KEY_FOCUS_MAGNIFIER, enabled).apply()
            }
        })
        content.addView(sectionDesc("Shows a 4× inset around the focus point while peaking is active."))
        content.addView(Button(this).apply {
            fun refresh() {
                text = "Peaking color: ${focusPeakingColor.label}"
            }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("Peaking color", focusPeakingColor, { it.label }) { picked ->
                    focusPeakingColor = picked
                    lensPreferences().edit()
                        .putString(KEY_FOCUS_PEAKING_COLOR, focusPeakingColor.preferenceValue).apply()
                    focusPeakingOverlay.peakingColor = focusPeakingColor
                    refresh()
                    setStatus("PEAKING • ${focusPeakingColor.label}")
                }
            }
        })
        content.addView(sectionDesc("Overlays, logs, and capture debug output live under the Debug tab."))
        content.addView(sectionTitle("Location"))
        var suppressGpsToggle = false
        content.addView(SettingsSwitch(this).apply {
            text = "Save GPS location (photos + MP4 video)"
            setTextColor(getColor(R.color.text_primary))
            isChecked = gpsEnabled()
            setOnCheckedChangeListener { button, enabled ->
                if (suppressGpsToggle) return@setOnCheckedChangeListener
                if (enabled == gpsEnabled()) return@setOnCheckedChangeListener
                if (enabled) {
                    if (gpsProvider?.hasPermission() == true) {
                        setGpsEnabled(true)
                    } else {
                        suppressGpsToggle = true
                        button.isChecked = false
                        suppressGpsToggle = false
                        requestPermissions(
                            GpsLocationProvider.permissions(), LOCATION_PERMISSION
                        )
                    }
                } else {
                    setGpsEnabled(false)
                }
            }
        })

        content.addView(sectionTitle("Battery"))
        content.addView(p.kit.settingsCheck("Pause camera while in Settings", pauseCameraInSettings()).apply {
            setOnCheckedChangeListener { _, on ->
                lensPreferences().edit().putBoolean(KEY_PAUSE_CAMERA_IN_SETTINGS, on).apply()
                if (on) pauseCameraForSettings() else startCameraWhenReady()
            }
        })
        content.addView(sectionDesc("Saves battery by closing the camera while Settings is open. Active recordings continue."))

        content.addView(sectionTitle("Settings backup"))
        content.addView(sectionDesc("One JSON file with every setting: camera, JPEG, video, exposure, burst, denoise, lenses, DNG calibration, and PROGRAM profiles. Importing replaces all settings and asks for a restart."))
        content.addView(Button(this).apply {
            text = "Export settings to JSON"
            setOnClickListener { settingsTransfer.export() }
        })
        content.addView(Button(this).apply {
            text = "Import settings from JSON"
            setOnClickListener {
                RawLensDialogBuilder(this@showGeneralSettings)
                    .setTitle("Import settings?")
                    .setMessage("This replaces ALL current settings with the file contents. Export first to keep a backup.")
                    .setPositiveButton("Choose file") { _, _ -> settingsTransfer.import() }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        })
        markActive(generalTab)
        polish()
        p.kit.collapseSection("RAW capture", "RAW capture", "DNG calibration, compression and vendor keys")
        p.kit.collapseSection("Viewfinder", "Viewfinder", "Camera streams, preview, exposure overlay and RAW meter")
        p.kit.collapseSection("Settings backup", "Backup & restore", "Export or import your preferences")
}
