// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.app.AlertDialog
import android.content.SharedPreferences
import android.os.Build
import android.text.InputType
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import java.util.Locale

/**
 * Settings → Photo: developed format (JPEG / JPEG XL), JPEG XL container
 * options (bit depth, pixel type, quality, effort, decoding speed, HDR
 * transfer, Display P3), and the shared JPEG/AgX develop look. Moved
 * verbatim from MainActivity.showSettings; JPEG XL options mirror
 * darktable's export panel (see in-line notes).
 */
internal class PhotoSettingsTab(
    private val kit: SettingsKit,
    private val host: Host,
) {
    /** MainActivity state the Photo tab reads and writes. */
    interface Host : JpegLookHost {
        val controller: RawCameraController
        var developedFormat: DevelopedFormat
        fun jxlOutputSettings(): JxlOutputSettings
        fun refreshCaptureFormatControl()
        /** Forget other tabs' live status views before this page replaces them. */
        fun clearTabStatusViews()
        override val developedIsJpeg: Boolean get() = developedFormat == DevelopedFormat.JPEG
        override fun previewLive(settings: JpegOutputSettings) = controller.previewAgxLive(settings)
    }

    private val activity get() = kit.activity

    fun show() {
        host.clearTabStatusViews()
        kit.content.removeAllViews()
        if (XiaomiUltraRaw50.supported()) {
            kit.content.addView(kit.sectionTitle("RAW capture"))
            kit.content.addView(kit.settingsCheck("50 MP RAW", XiaomiUltraRaw50.enabled(activity)).apply {
                setOnCheckedChangeListener { _, checked ->
                    host.controller.setXiaomiRaw50Enabled(checked)
                }
            })
            kit.content.addView(kit.sectionDesc("Experimental. Uses the full-resolution RAW mode for single photos on supported rear lenses."))
        }
        if (OppoNativeFullRes.supported()) {
            kit.content.addView(kit.sectionTitle("OPPO / OnePlus / realme"))
            kit.content.addView(kit.settingsCheck("Quad Resolution RAW (PhotonCamera)", QualcommQuadRes.enabled(activity)).apply {
                setOnCheckedChangeListener { _, checked ->
                    // Saved here too so the re-shown rows read the new state; the routes exclude each other.
                    QualcommQuadRes.setEnabled(activity, checked)
                    if (checked) OppoNativeFullRes.setEnabled(activity, false)
                    host.controller.setQualcommQuadResEnabled(checked)
                    if (checked) host.reshow()
                }
            })
            kit.content.addView(kit.sectionDesc("Experimental. PhotonCamera's Quad Res route (50 MP on the OnePlus 13): session type 32777 with the Qualcomm IdealRAW / XCFA keys and the largest RAW size, single photos only. The camera remosaics to a normal Bayer frame."))
            kit.content.addView(kit.settingsCheck("Full-resolution RAW (no remosaic)", OppoNativeFullRes.enabled(activity)).apply {
                setOnCheckedChangeListener { _, checked ->
                    OppoNativeFullRes.setEnabled(activity, checked)
                    if (checked) QualcommQuadRes.setEnabled(activity, false)
                    host.controller.setOppoFullResEnabled(checked)
                    if (checked) host.reshow()
                }
            })
            kit.content.addView(kit.sectionDesc("Experimental. Captures the sensor's own full-size mosaic for single photos via the engineer-camera mode, and spoofs the camera package so hidden telephotos appear. Tuned/measured on the Find X7 Ultra; other models try the largest sensor mode. Turns off package spoofing when disabled."))
        }
        if (VivoCameraGate.supported()) {
            kit.content.addView(kit.sectionTitle("vivo"))
            kit.content.addView(kit.settingsButton("High-res access: ${VivoCameraGate.mode(activity).label}").apply {
                setOnClickListener {
                    val modes = VivoCameraGate.Mode.entries
                    AlertDialog.Builder(activity).setTitle("vivo high-res access")
                        .setSingleChoiceItems(modes.map { it.label }.toTypedArray(),
                            VivoCameraGate.mode(activity).ordinal) { dialog, which ->
                            VivoCameraGate.setMode(activity, modes[which])
                            host.controller.setVivoGateMode(modes[which])
                            dialog.dismiss()
                            host.reshow()
                        }
                        .setNegativeButton("Cancel", null).show()
                }
            })
            kit.content.addView(kit.sectionDesc("Experimental. Opens the camera with vivo's own-camera permission for full-size RAW. Used only by the H and F lenses, or by a Custom RAW reader of about 50 MP or more."))
        }
        kit.content.addView(kit.sectionTitle("Package spoofing"))
        kit.content.addView(kit.settingsButton("Open camera as: ${PackageSpoof.label(activity)}").apply {
            setOnClickListener {
                val presets = PackageSpoof.presets
                val current = PackageSpoof.packageName(activity)
                val labels = presets.map { it.second } + "Custom..."
                val checked = presets.indexOfFirst { it.first == current }.let { if (it < 0) presets.size else it }
                AlertDialog.Builder(activity).setTitle("Open camera as")
                    .setSingleChoiceItems(labels.toTypedArray(), checked) { dialog, which ->
                        dialog.dismiss()
                        if (which < presets.size) {
                            host.controller.setPackageSpoof(presets[which].first)
                            host.reshow()
                        } else {
                            val input = android.widget.EditText(activity).apply { setText(current); hint = "com.example.camera" }
                            AlertDialog.Builder(activity).setTitle("Package name").setView(input)
                                .setPositiveButton("OK") { _, _ ->
                                    host.controller.setPackageSpoof(input.text.toString())
                                    host.reshow()
                                }
                                .setNegativeButton("Cancel", null).show()
                        }
                    }
                    .setNegativeButton("Cancel", null).show()
            }
        })
        kit.content.addView(kit.sectionDesc("Experimental. Sends another app's package name when opening the camera, so OEM HALs that unlock modes for their own apps (Xiaomi 64 MP unbinned: com.android.camera, com.xiaomi.scanner) may allow them. If the camera fails to open, set it back to Off."))
        kit.content.addView(kit.settingsButton("RAW ImageReader usage: ${RawReaderUsage.mode(activity).label}").apply {
            setOnClickListener {
                val modes = RawReaderUsage.Mode.entries
                AlertDialog.Builder(activity).setTitle("RAW ImageReader usage")
                    .setSingleChoiceItems(modes.map { it.label }.toTypedArray(),
                        RawReaderUsage.mode(activity).ordinal) { dialog, which ->
                        host.controller.setRawReaderUsage(modes[which])
                        dialog.dismiss()
                        host.reshow()
                    }
                    .setNegativeButton("Cancel", null).show()
            }
        })
        kit.content.addView(kit.sectionDesc("How the RAW stream buffer is requested. Auto uses PhotonCamera's flag only on phones that hide RAW from apps (Samsung Galaxy M35), which lets the camera accept RAW anyway. Try another option if the viewfinder stays black or the camera fails to start."))
        kit.content.addView(kit.sectionTitle("RAW & DNG tools"))
        kit.content.addView(kit.navRow("Develop DNGs", "Import photos and export developed images") {
            activity.startActivity(android.content.Intent(activity, DevelopQueueActivity::class.java))
        })
        host.controller.activeSettingsKey()?.let { key ->
            val size = host.controller.customRawReaderSizeSetting()
            kit.content.addView(kit.settingsButton("Custom RAW reader: ${size ?: "Off"}").apply {
                setOnClickListener { showCustomRawReader(key, size) }
            })
        }
        if (LapisRootProfile.supported()) {
            val profile = LapisRootProfile.preferences(activity)
            kit.content.addView(kit.sectionTitle("Redmi Note 15 Pro 5G"))
            kit.content.addView(kit.settingsCheck("Redmi sensor modes", LapisRootProfile.enabled(activity)).apply {
                setOnCheckedChangeListener { _, checked ->
                    profile.edit().putBoolean(LapisRootProfile.ENABLED, checked).apply()
                    (activity as? MainActivity)?.let { it.updateQuickControls(); it.refreshCaptureFormatControl() }
                    host.controller.reopenCamera()
                    host.setStatus(if (checked) "REDMI SENSOR MODES ON" else "REDMI SENSOR MODES OFF")
                    host.reshow()
                }
            })
            if (LapisRootProfile.enabled(activity)) {
                kit.content.addView(kit.navRow("Lenses shown in switcher", null) {
                    val lenses = host.controller.lensOptions(includeHidden = true)
                    val checked = lenses.map { LapisRootProfile.lensVisible(activity, it) }.toBooleanArray()
                    android.app.AlertDialog.Builder(activity)
                        .setTitle("Lenses shown in switcher")
                        .setMultiChoiceItems(lenses.map { it.label }.toTypedArray(), checked) { dialog, index, visible ->
                            checked[index] = visible
                            if (checked.none { it }) {
                                checked[index] = true
                                (dialog as android.app.AlertDialog).listView.setItemChecked(index, true)
                            }
                        }
                        .setPositiveButton("Save") { _, _ ->
                            lenses.forEachIndexed { index, lens ->
                                LapisRootProfile.setLensVisible(activity, lens, checked[index])
                            }
                            (activity as? MainActivity)?.updateQuickControls()
                        }
                        .setNegativeButton("Cancel", null)
                        .show()
                })
                kit.content.addView(kit.settingsCheck("200→50 MP phase correction",
                    profile.getBoolean("hexa_phase_fit", false)).apply {
                    setOnCheckedChangeListener { _, checked ->
                        profile.edit().putBoolean("hexa_phase_fit", checked).apply()
                    }
                })
                kit.content.addView(kit.settingsButton("200 MP original DNG: " +
                    profile.getInt(LapisRootCapture.ORIGINAL_FRAMES_KEY, 0).let { if (it == 0) "Off" else "$it frame${if (it > 1) "s" else ""}" }).apply {
                    setOnClickListener { button ->
                        val choices = intArrayOf(0, 1, 4, 8)
                        AlertDialog.Builder(activity).setTitle("200 MP original DNG")
                            .setSingleChoiceItems(arrayOf("Off (200→50 MP DNG/JPEG)", "1 frame", "4 frames", "8 frames"),
                                choices.indexOf(profile.getInt(LapisRootCapture.ORIGINAL_FRAMES_KEY, 0)).coerceAtLeast(0)) { dialog, which ->
                                profile.edit().putInt(LapisRootCapture.ORIGINAL_FRAMES_KEY, choices[which]).apply()
                                (button as android.widget.TextView).text = "200 MP original DNG: " +
                                    if (choices[which] == 0) "Off" else "${choices[which]} frame${if (choices[which] > 1) "s" else ""}"
                                dialog.dismiss()
                            }.show()
                    }
                })
                run {
                    val labels = arrayOf("Original DNGs", "LK-R merge (50 MP)", "Both")
                    fun label() = "200 MP burst output: " + labels[profile.getInt(LapisRootCapture.ORIGINAL_OUTPUT_KEY, 0).coerceIn(0, 2)]
                    kit.content.addView(kit.settingsButton(label()).apply {
                        setOnClickListener { button ->
                            AlertDialog.Builder(activity).setTitle("200 MP burst output")
                                .setSingleChoiceItems(labels, profile.getInt(LapisRootCapture.ORIGINAL_OUTPUT_KEY, 0).coerceIn(0, 2)) { dialog, which ->
                                    profile.edit().putInt(LapisRootCapture.ORIGINAL_OUTPUT_KEY, which).apply()
                                    (button as android.widget.TextView).text = label()
                                    dialog.dismiss()
                                }.show()
                        }
                    })
                    kit.content.addView(kit.sectionDesc("With 4 or 8 frames: LK-R merges the burst on the phone into one 50 MP photo (JPEG and/or linear DNG, from the capture format). Each frame's same-colour 2×2 sums make a 50 MP Quad mosaic and LK-R fits those samples directly (Settings → Merge → \"Quad sensor: merge original samples\"). Takes a few minutes; frames are dropped if memory is short. 1 frame always saves the original DNG."))
                }
                kit.content.addView(kit.sectionDesc("200 MP original DNG: the 200→50 MP shutter instead saves the sensor's own 16320×12240 samples (4×4 colour blocks, no conversion), one DNG per frame, ~400 MB each, about 3 frames per second. For merging on a computer; Adobe readers open them, LibRaw-based apps may not. No JPEG in this setting."))
                kit.content.addView(kit.sectionDesc("Choose 12.5 MP, 50 MP, 200→50 MP, 2× / 4× sensor RAW or DCG14 in the lens switcher. Root must be active and granted to RawLens. Sensor setup is automatic; camera settings are restored when the session closes."))
                kit.content.addView(kit.sectionDesc("Phase correction accounts for differences in pixel response during 200→50 MP RAW development."))
                kit.content.addView(kit.sectionDesc("DCG14: 12.5 MP DCG/DSG RAW14 output at 30 fps; automatic exposure is required. Manual ISO/shutter and flash are unavailable in this mode. 50 MP: verified RAW10. 2× / 4×: RAW14 sensor interface, delivered as 10-bit RAW; extra precision is unverified. 200→50 MP: one-shot DNG; the shutter reads the 200 MP sensor mode (about 20 s with camera restarts) and uses rawr same-colour sums + Quad Detail remosaic, saving a 50 MP Bayer CFA DNG. Preview stays at 12.5 MP; burst, HDR and ZSL are unavailable. Camera libraries are hash-checked before every root session; an OTA that changes them disables these modes safely."))
            }
        }
        // JPEG XL container options, mirroring darktable's export panel:
        // bit depth, 16-bit pixel type, quality, encoding effort, and
        // decoding-speed tier. The develop look (AgX) is shared with JPEG.
        kit.content.addView(SettingsSwitch(activity).apply {
            text = "Binning (half resolution)"
            setTextColor(activity.getColor(R.color.text_primary))
            isChecked = host.lensPreferences().getBoolean(PhotoBinning.PREFERENCE_KEY, PhotoBinning.DEFAULT)
            setOnCheckedChangeListener { _, enabled ->
                host.lensPreferences().edit().putBoolean(PhotoBinning.PREFERENCE_KEY, enabled).apply()
                host.controller.photoBinning = enabled
                host.setStatus(if (enabled) "PHOTO BINNING ON" else "PHOTO BINNING OFF")
            }
        })
        kit.content.addView(kit.sectionDesc("2x binning on every photo path (single, ZSL, HDR+, MFSR, LK-R, vivo 200 MP open gate): the RAW video kernel demosaics each 2x2 block edge-aware and remosaics to a half-resolution Bayer RAW, so 200 MP → 50 MP, 50 MP → 12.5 MP, with about half the noise per pixel and none of a plain bin's fringes. DNGs and JPEGs are both binned. Not applied when saving source-burst DNGs or HDR bracket DNGs."))
        run {
            fun shadingLabel(pct: Int) = if (pct == 0) "Vignetting correction: Off"
                else "Vignetting correction: $pct%"
            var shadingPct = host.lensPreferences()
                .getInt(LensShadingStrength.PREFERENCE_KEY, LensShadingStrength.DEFAULT_PCT)
                .coerceIn(0, LensShadingStrength.MAX_PCT)
            val label = android.widget.TextView(activity).apply {
                text = shadingLabel(shadingPct)
                setTextColor(activity.getColor(R.color.text_primary))
                textSize = 14f
                setPadding(kit.dp(12), kit.dp(8), kit.dp(12), 0)
            }
            kit.content.addView(label)
            kit.content.addView(SettingsSlider(activity).apply {
                max = LensShadingStrength.MAX_PCT / 5
                progress = shadingPct / 5
                setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                    override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                        shadingPct = progress * 5
                        label.text = shadingLabel(shadingPct)
                    }
                    override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                    override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                        host.lensPreferences().edit()
                            .putInt(LensShadingStrength.PREFERENCE_KEY, shadingPct).apply()
                        LensShadingStrength.setPercent(shadingPct)
                        host.setStatus(if (shadingPct == 0) "VIGNETTING CORRECTION OFF"
                            else "VIGNETTING CORRECTION $shadingPct%")
                    }
                })
            })
            kit.content.addView(kit.sectionDesc("Strength of the camera's lens-shading (vignetting) map for photos, DNGs, the viewfinder and video. 100% = as the phone reports it, 0% = off. Lower it if the centre of a plain wall looks darker than the corners: some phones already correct the RAW and still report a full map. Below or above 100%, DNGs are written by RawLens' own DNG writer with the adjusted GainMap."))
        }
        kit.content.addView(kit.sectionTitle("Hot pixels"))
        kit.content.addView(SettingsSwitch(activity).apply {
            text = "Remove hot pixels in merges"
            setTextColor(activity.getColor(R.color.text_primary))
            isChecked = host.lensPreferences().getBoolean(HotPixelMap.MERGE_PREFERENCE_KEY, HotPixelMap.MERGE_DEFAULT)
            setOnCheckedChangeListener { _, enabled ->
                host.lensPreferences().edit().putBoolean(HotPixelMap.MERGE_PREFERENCE_KEY, enabled).apply()
                HotPixelMap.mergeFix = enabled
                host.setStatus(if (enabled) "MERGE HOT PIXEL FIX ON" else "MERGE HOT PIXEL FIX OFF")
            }
        })
        kit.content.addView(kit.sectionDesc("Bright single-colour dots that sit at the same spot in every photo. Merges (HDR+, MFSR, LK-R) find them in each burst and remove them, merged DNGs included. Single-frame photos and the viewfinder are cleaned with the saved map below; single-frame DNGs always keep the sensor's original pixels."))
        val calibrate = Button(activity)
        fun refreshCalibrate() {
            val n = HotPixelMap.savedCount()
            calibrate.text = if (n == 0) "Calibrate hot pixels" else "Redo hot-pixel calibration ($n saved)"
        }
        refreshCalibrate()
        calibrate.setOnClickListener {
            android.app.AlertDialog.Builder(activity)
                .setTitle("Calibrate hot pixels")
                .setMessage("Cover this lens completely (finger, then a dark cloth) and keep it covered for about 20 seconds. Repeat on each lens and RAW mode you use.")
                .setPositiveButton("Start") { _, _ ->
                    calibrate.isEnabled = false
                    host.controller.calibrateHotPixels { message ->
                        activity.runOnUiThread {
                            calibrate.isEnabled = true
                            refreshCalibrate()
                            host.setStatus(message)
                        }
                    }
                }
                .setNegativeButton("Cancel", null)
                .show()
        }
        kit.content.addView(calibrate)
        kit.content.addView(Button(activity).apply {
            text = "Clear hot-pixel maps"
            setOnClickListener {
                val removed = HotPixelMap.clearAll()
                refreshCalibrate()
                host.setStatus("HOT PIXEL MAPS CLEARED ($removed)")
            }
        })
        kit.content.addView(kit.sectionDesc("Calibration takes dark RAW bursts at two exposures and saves a map for the current lens and RAW mode; merges also add pixels they find in two handheld bursts. Clear removes every saved map."))
        kit.content.addView(kit.sectionTitle("File format"))
        kit.content.addView(Button(activity).apply {
            fun refresh() {
                text = "Format: ${host.developedFormat.label}"
            }
            refresh()
            setOnClickListener { kit.chooseEnum("Format", host.developedFormat, { it.label }) { next ->
                if (!host.controller.setDevelopedFormat(next)) {
                    host.setStatus("SETTINGS AFTER SAVES")
                    return@chooseEnum
                }
                host.developedFormat = next
                host.lensPreferences().edit().putString(MainActivity.KEY_DEVELOPED_FORMAT, next.name).apply()
                refresh()
                host.refreshCaptureFormatControl()
                host.setStatus("DEVELOPED • ${next.label}")
                host.reshow()
            } }
        })
        val jpegQualityIndex = kit.content.childCount
        if (host.developedFormat == DevelopedFormat.JXL) {
            kit.showJxlSettings(host.jxlOutputSettings(), host::setStatus) { settings ->
                if (!host.controller.setJxlOutputSettings(settings)) {
                    host.setStatus("SETTINGS AFTER SAVES")
                    false
                } else {
                    MergeScreenSettings.saveJxl(host.lensPreferences(), settings)
                    true
                }
            }
        }
        JpegLookSettingsSection(kit, host, cameraOnly = true).show(jpegQualityIndex)
        kit.collapseSection("RAW & DNG tools", "RAW & DNG tools", "Develop DNGs and custom RAW reader")

    }

    private fun showCustomRawReader(cameraKey: String, currentSize: String?) {
        val input = EditText(activity).apply {
            hint = "Width × height, e.g. 8192x6144"
            inputType = InputType.TYPE_CLASS_TEXT
            isSingleLine = true
            setText(currentSize.orEmpty())
        }
        val dialog = AlertDialog.Builder(activity)
            .setTitle("Custom RAW reader")
            .setMessage("Enter a photo RAW resolution for this lens. For full-size RAW (50 MP and more) the known keys for this phone are added by themselves. The camera HAL must accept the size.")
            .setView(input)
            .setPositiveButton("Apply", null)
            .setNeutralButton("Turn off") { _, _ ->
                host.controller.setCustomRawReaderSize(cameraKey, null)
                host.reshow()
            }
            .setNegativeButton("Cancel", null)
            .show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val size = RawSizePreferenceStore.normalizeReaderSize(input.text.toString())
            if (size == null) {
                input.error = "Enter a valid RAW size as width × height"
                return@setOnClickListener
            }
            host.controller.setCustomRawReaderSize(cameraKey, size)
            dialog.dismiss()
            host.reshow()
        }
    }
}
