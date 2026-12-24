// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.app.AlertDialog

/**
 * Settings → Remosaic: everything about Quad Bayer (2x2), 4x4 and full-size RAW in one place, one tap from the
 * settings list. JPEG route, DNG type, size, then the phone's own full-size and 200 MP modes.
 */
internal class RemosaicSettingsTab(private val kit: SettingsKit, private val host: PhotoSettingsTab.Host) {
    private val activity get() = kit.activity

    fun show() {
        host.clearTabStatusViews()
        kit.content.removeAllViews()
        kit.content.addView(kit.sectionTitle("Quad Bayer and 200 MP photos"))
        kit.content.addView(SettingsSwitch(activity).apply {
            text = "HGF-U in one step"
            setTextColor(activity.getColor(R.color.text_primary))
            isChecked = host.jpegOutputSettings().quadDirect
            setOnCheckedChangeListener { _, checked ->
                if (host.jpegOutputSettings().quadDirect == checked) return@setOnCheckedChangeListener
                if (host.applyPhotoOutputSettings(host.jpegOutputSettings().copy(quadDirect = checked).resolvedForPlatform())) {
                    host.lensPreferences().edit().putBoolean(MainActivity.KEY_JPEG_QUAD_DIRECT, checked).apply()
                    host.setStatus("QUAD ONE STEP • ${if (checked) "ON" else "OFF"}")
                } else {
                    host.setStatus("SETTINGS AFTER SAVES")
                    isChecked = !checked
                }
            }
        })
        kit.content.addView(kit.sectionDesc("Test version, JPEG and JPEG XL. On: single photos go straight from the sensor to the colour picture with our own network. Off: the network first makes a normal Bayer RAW, then the demosaic chosen in Photo → Processing develops it. DNGs and merged photos do not use the one-step picture, nor do photos with RAW denoise or B&W on."))
        kit.content.addView(kit.settingsButton("Noise removal: ${HgfNoise.level.label}").apply {
            setOnClickListener {
                kit.chooseEnum("Noise removal", HgfNoise.level, { it.label }) { next ->
                    HgfNoise.level = next
                    host.lensPreferences().edit().putString(HgfNoise.PREFERENCE_KEY, next.name).apply()
                    text = "Noise removal: ${next.label}"
                    host.setStatus("NOISE REMOVAL • ${next.label.uppercase(java.util.Locale.ROOT)}")
                }
            }
        })
        kit.content.addView(kit.sectionDesc("How strongly our own network cleans single photos: Quad Bayer and 200 MP ones, and normal ones when the demosaic is HGF-U. Low keeps the most fine detail and grain, High is the smoothest. It also changes DNGs of Quad Bayer and 200 MP photos, because the network makes them. Frames of a burst always use Low, because merging removes noise itself."))
        kit.content.addView(SettingsSwitch(activity).apply {
            text = "Quad Bayer DNG"
            setTextColor(activity.getColor(R.color.text_primary))
            isChecked = host.lensPreferences().getBoolean(QuadCrop.QUAD_DNG_KEY, false)
            setOnCheckedChangeListener { _, enabled ->
                host.lensPreferences().edit().putBoolean(QuadCrop.QUAD_DNG_KEY, enabled).apply()
                QuadCrop.saveQuad = enabled
                host.setStatus(if (enabled) "QUAD BAYER DNG ON" else "QUAD BAYER DNG OFF")
            }
        })
        kit.content.addView(kit.sectionDesc("Lenses that deliver the sensor's own 2x2 Quad Bayer data (OPPO Find X9 Ultra H lenses and 2x/6x/20x crops) save it as is: a 4x4-CFA DNG and a JPEG from the Quad demosaic, no remosaic. vivo X200 Ultra H85 / Q35 always do. Off = remosaiced to a normal Bayer DNG."))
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
        kit.content.addView(kit.sectionDesc("2x binning on every photo path (single, ZSL, HDR+, MFSR v2, LK-R v2, vivo 200 MP open gate): the RAW video kernel demosaics each 2x2 block edge-aware and remosaics to a half-resolution Bayer RAW, so 200 MP → 50 MP, 50 MP → 12.5 MP, with about half the noise per pixel and none of a plain bin's fringes. DNGs and JPEGs are both binned. Not applied when saving source-burst DNGs or HDR bracket DNGs."))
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
        if (LapisRootProfile.supported()) {
            kit.content.addView(kit.sectionTitle("200 MP sensor"))
            if (LapisRootProfile.enabled(activity)) {
                val profile = LapisRootProfile.preferences(activity)
                kit.content.addView(kit.settingsCheck("200→50 MP phase correction",
                    profile.getBoolean("hexa_phase_fit", false)).apply {
                    setOnCheckedChangeListener { _, checked ->
                        profile.edit().putBoolean("hexa_phase_fit", checked).apply()
                    }
                })
                kit.content.addView(kit.sectionDesc("Phase correction accounts for differences in pixel response during 200→50 MP RAW development."))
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
                    val labels = arrayOf("Original DNGs", "LK-R v2 merge (50 MP)", "Both")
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
                    kit.content.addView(kit.sectionDesc("With 4 or 8 frames: LK-R v2 merges the burst on the phone into one 50 MP photo (JPEG and/or linear DNG, from the capture format). Each frame's same-colour 2×2 sums make a 50 MP Quad mosaic and LK-R v2 fits those samples directly (Settings → Merge → \"Quad sensor: merge original samples\"). Takes a few minutes; frames are dropped if memory is short. 1 frame always saves the original DNG."))
                }
                kit.content.addView(kit.sectionDesc("200 MP original DNG: the 200→50 MP shutter instead saves the sensor's own 16320×12240 samples (4×4 colour blocks, no conversion), one DNG per frame, ~400 MB each, about 3 frames per second. For merging on a computer; Adobe readers open them, LibRaw-based apps may not. No JPEG in this setting."))
            } else {
                kit.content.addView(kit.navRow("200 MP modes are off", "Turn on Redmi sensor modes in Photo → Device-specific RAW") {
                    (activity as? MainActivity)?.showSettings(1)
                })
            }
        }
        kit.polish()
    }
}
